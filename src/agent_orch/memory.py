"""Local, evidence-bound memory. All layers remain private to their checkout."""

import re
import sqlite3
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Literal
from uuid import uuid4

from agent_orch.indexing.discovery import DiscoveredFile, discover_repository_files
from agent_orch.models import ConfidenceKind, ProjectRecord, StrictModel, utc_now_iso
from agent_orch.registry.service import compute_repo_and_worktree_identity, detect_git_state
from agent_orch.security.filters import ProjectMismatchError, sanitize_external_text
from agent_orch.storage.db import Database

_NEGATION_MARKERS = frozenset(
    {
        "never",
        "not",
        "no",
        "forbid",
        "forbidden",
        "avoid",
        "disable",
        "disabled",
        "skip",
        "refuse",
        "reject",
        "prohibit",
        "prohibited",
    }
)
_STOP_TERMS = frozenset(
    {
        "this",
        "that",
        "with",
        "from",
        "into",
        "only",
        "when",
        "after",
        "before",
        "must",
        "should",
        "always",
        "allow",
        "enable",
        "enabled",
        "store",
        "keep",
        "using",
        "check",
    }
) | _NEGATION_MARKERS


class Layer(StrEnum):
    WORKING = "working"
    SESSION = "session"
    PROJECT = "project"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    GLOBAL = "global"


class Memory(StrictModel):
    memory_id: str
    project_id: str
    worktree_id: str
    layer: Layer
    topic: str
    statement: str
    rel_path: str
    line: int
    sha256: str
    git_head: str | None
    created_at: str
    expires_at: str | None = None
    provenance: Literal["user-reported"] = "user-reported"
    confidence_kind: Literal[ConfidenceKind.HEURISTIC] = ConfidenceKind.HEURISTIC
    status: Literal["current", "stale", "conflict", "expired"] = "current"


def _clean(value: str, limit: int) -> str:
    value = " ".join(sanitize_external_text(value).split())
    if not value or len(value) > limit:
        raise ValueError(f"Expected 1 to {limit} characters")
    return value


def _parse_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _statement_signature(statement: str) -> tuple[set[str], bool, set[str]]:
    """Extract normalized domain terms, negation polarity, and numbers for conflict checks."""
    low = statement.lower()
    words = re.findall(r"[a-z0-9_]+", low)
    has_neg = any(w in _NEGATION_MARKERS for w in words) or "don't" in low or "do not" in low
    terms = {w for w in words if len(w) >= 4 and w not in _STOP_TERMS and not w.isdigit()}
    nums = {w for w in words if w.isdigit()}
    return terms, has_neg, nums


def _evidence(project: ProjectRecord) -> tuple[str | None, dict[str, DiscoveredFile]]:
    root = Path(project.root_path).resolve(strict=True)
    state = detect_git_state(root)
    _, live = compute_repo_and_worktree_identity(root, state)
    if project.worktree_id.startswith("wt:") and live != project.worktree_id:
        raise ProjectMismatchError("Memory checkout mismatch")
    return state.head_commit, {f.rel_path: f for f in discover_repository_files(root).files}


class Procedure(StrEnum):
    RECHECK = "Repeat verification after editing a cited file."
    REPRODUCE = "Reproduce the failure before changing the implementation."
    REGRESSION = "Add a regression test for the original failure."


class MemoryStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    def remember(
        self,
        project: ProjectRecord,
        layer: Layer,
        topic: str,
        statement: str,
        rel_path: str,
        line: int,
        *,
        ttl_seconds: int | None = None,
    ) -> Memory:
        """Persist one checkout-scoped claim bound to file hash and optional TTL."""
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        head, files = _evidence(project)
        source = files.get(rel_path)
        if not source or not 1 <= line <= source.line_count:
            raise ValueError("Expected a visible repository file and valid line")
        now_iso = utc_now_iso()
        exp_iso = (
            (_parse_utc(now_iso) + timedelta(seconds=ttl_seconds)).isoformat()
            if ttl_seconds is not None
            else None
        )
        key = (
            project.project_id,
            project.worktree_id,
            layer,
            _clean(topic, 96).casefold(),
            _clean(statement, 512),
            rel_path,
            line,
            source.sha256,
        )
        with self.db.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO memories(project_id,worktree_id,layer,topic,statement,rel_path,
                                     line,sha256,memory_id,git_head,created_at,expires_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING
            """,
                (*key, str(uuid4()), head, now_iso, exp_iso),
            )
            if exp_iso is not None:
                conn.execute(
                    """
                    UPDATE memories SET expires_at=?
                    WHERE project_id=? AND worktree_id=? AND layer=? AND topic=?
                      AND statement=? AND rel_path=? AND line=? AND sha256=?
                """,
                    (exp_iso, *key),
                )
            row = conn.execute(
                """
                SELECT memory_id FROM memories WHERE project_id=? AND worktree_id=? AND
                layer=? AND topic=? AND statement=? AND rel_path=? AND line=? AND sha256=?
            """,
                key,
            ).fetchone()
            records = self._read(conn, project, files)
            return next(m for m in records if m.memory_id == row["memory_id"])

    def share(
        self,
        source: ProjectRecord,
        target: ProjectRecord,
        memory_id: str,
        procedure: Procedure,
        rel_path: str,
        line: int,
    ) -> Memory:
        """Approve a catalog procedure explicitly and cite independent destination evidence."""
        if source.project_id == target.project_id:
            raise ValueError("Select a different destination")
        item = next((m for m in self.recall(source) if m.memory_id == memory_id), None)
        if not item or item.layer != Layer.PROCEDURAL or item.statement != procedure.value:
            raise ValueError("Expected a current procedural memory matching the approved text")
        return self.remember(
            target, Layer.PROCEDURAL, procedure.name.lower(), procedure.value, rel_path, line
        )

    def recall(self, project: ProjectRecord, *, history: bool = False) -> list[Memory]:
        _, files = _evidence(project)
        return self.recall_with_inventory(project, files, history=history)

    def recall_with_inventory(
        self,
        project: ProjectRecord,
        files: dict[str, DiscoveredFile],
        *,
        history: bool = False,
    ) -> list[Memory]:
        """Evaluate drift, session expiry, and contradictions using caller-supplied files."""
        with self.db.transaction() as conn:
            records = self._read(conn, project, files)
        return [m for m in records if history or m.status == "current"]

    @staticmethod
    def _read(
        conn: sqlite3.Connection, project: ProjectRecord, files: dict[str, DiscoveredFile]
    ) -> list[Memory]:
        rows = conn.execute(
            """
            SELECT * FROM memories WHERE project_id=? AND worktree_id=?
            ORDER BY created_at DESC, memory_id
        """,
            (project.project_id, project.worktree_id),
        )
        records = [Memory.model_validate(dict(row)) for row in rows]
        now_dt = _parse_utc(utc_now_iso())
        values: dict[tuple[Layer, str], set[str]] = defaultdict(set)
        active: list[Memory] = []

        for item in records:
            source = files.get(item.rel_path)
            if not source or source.sha256 != item.sha256:
                item.status = "stale"
            elif item.expires_at and _parse_utc(item.expires_at) <= now_dt:
                item.status = "expired"
            else:
                values[item.layer, item.topic].add(item.statement)
                active.append(item)

        # Single-topic inequality conflict + semantic polarity/value contradiction checks
        sigs = [(_item, *_statement_signature(_item.statement)) for _item in active]
        semantic_conflicts: set[str] = set()
        for idx, (left, l_terms, l_neg, l_nums) in enumerate(sigs):
            if len(values[left.layer, left.topic]) > 1:
                semantic_conflicts.add(left.memory_id)
            for right, r_terms, r_neg, r_nums in sigs[idx + 1 :]:
                if left.statement == right.statement:
                    continue
                shared = l_terms & r_terms
                same_file = left.rel_path == right.rel_path
                if not ((same_file and len(shared) >= 1) or len(shared) >= 2):
                    continue
                polarity_flip = l_neg != r_neg
                value_conflict = (
                    same_file
                    and len(shared) >= 2
                    and bool(l_nums)
                    and bool(r_nums)
                    and l_nums != r_nums
                )
                if polarity_flip or value_conflict:
                    semantic_conflicts.add(left.memory_id)
                    semantic_conflicts.add(right.memory_id)

        for item in active:
            if item.memory_id in semantic_conflicts:
                item.status = "conflict"
        return records
