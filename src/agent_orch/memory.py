"""Local, evidence-bound memory. All layers remain private to their checkout."""

import sqlite3
from collections import defaultdict
from enum import StrEnum
from pathlib import Path
from typing import Literal
from uuid import uuid4

from agent_orch.indexing.discovery import DiscoveredFile, discover_repository_files
from agent_orch.models import ConfidenceKind, ProjectRecord, StrictModel, utc_now_iso
from agent_orch.registry.service import compute_repo_and_worktree_identity, detect_git_state
from agent_orch.security.filters import ProjectMismatchError, sanitize_external_text
from agent_orch.storage.db import Database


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
    provenance: Literal["user-reported"] = "user-reported"
    confidence_kind: Literal[ConfidenceKind.HEURISTIC] = ConfidenceKind.HEURISTIC
    status: Literal["current", "stale", "conflict"] = "current"


def _clean(value: str, limit: int) -> str:
    value = " ".join(sanitize_external_text(value).split())
    if not value or len(value) > limit:
        raise ValueError(f"Expected 1 to {limit} characters")
    return value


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
    ) -> Memory:
        head, files = _evidence(project)
        source = files.get(rel_path)
        if not source or not 1 <= line <= source.line_count:
            raise ValueError("Expected a visible repository file and valid line")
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
                                     line,sha256,memory_id,git_head,created_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING
            """,
                (*key, str(uuid4()), head, utc_now_iso()),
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
        values: dict[tuple[Layer, str], set[str]] = defaultdict(set)
        for item in records:
            source = files.get(item.rel_path)
            if not source or source.sha256 != item.sha256:
                item.status = "stale"
            else:
                values[item.layer, item.topic].add(item.statement)
        for item in records:
            if item.status == "current" and len(values[item.layer, item.topic]) > 1:
                item.status = "conflict"
        return records
