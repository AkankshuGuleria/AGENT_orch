"""Project-scoped repository data access over SQLite with per-project FTS5 isolation."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, cast

from agent_orch.models import (
    ConfidenceKind,
    ContextPackage,
    DiagnosticRecord,
    EdgeRecord,
    FileRecord,
    IndexerTier,
    OwnershipConflictError,
    ProjectRecord,
    SearchHit,
    StaleVersionError,
    SymbolRecord,
    TaskConflictError,
    TaskEventKind,
    TaskEventRecord,
    TaskRecord,
    TaskRole,
    TaskStatus,
    VerificationRecord,
    VerificationResultStatus,
    utc_now_iso,
)
from agent_orch.security.filters import ProjectMismatchError
from agent_orch.storage.db import Database, ensure_project_fts_table, fts_table_name

_STOP_WORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "when",
        "where",
        "what",
        "how",
        "fix",
        "add",
        "update",
        "check",
        "make",
        "implement",
        "inspect",
        "workflow",
        "issue",
        "bug",
        "using",
        "verify",
        "does",
        "why",
        "fail",
    }
)


def extract_query_terms(raw_query: str) -> list[str]:
    """Extract normalized search terms while filtering noisy English stop words."""
    tokens = re.findall(r"[A-Za-z0-9_./:-]{2,}", raw_query)
    terms: list[str] = []
    for tok in tokens:
        low = tok.lower().strip("./:")
        if len(low) >= 2 and low not in _STOP_WORDS and low not in terms:
            terms.append(low)
    return terms


def _fts_safe_query(raw_query: str) -> str:
    """Convert arbitrary user text into safe FTS5 OR-joined term tokens."""
    terms = [re.sub(r"[^A-Za-z0-9_]", "", t) for t in extract_query_terms(raw_query)]
    clean = [t for t in terms if len(t) >= 2][:12]
    if not clean:
        return ""
    return " OR ".join(f'"{tok}"' for tok in clean)


def _row_to_project(row: sqlite3.Row) -> ProjectRecord:
    return ProjectRecord(
        project_id=str(row["project_id"]),
        slug=str(row["slug"]),
        name=str(row["name"]),
        root_path=str(row["root_path"]),
        repo_identity=str(row["repo_identity"]),
        worktree_id=str(row["worktree_id"]),
        stack=list(json.loads(str(row["stack_json"]))),
        git_branch=row["git_branch"],
        git_head=row["git_head"],
        git_dirty=bool(row["git_dirty"]),
        state_fingerprint=str(row["state_fingerprint"]),
        index_generation=int(row["index_generation"]),
        last_index_status=str(row["last_index_status"]),
        last_index_error=row["last_index_error"],
        last_indexed_at=row["last_indexed_at"],
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


@dataclass(frozen=True)
class FileBundleMutation:
    """Prepared per-file update for atomic index generation commits."""

    file_rec: FileRecord
    content: str
    symbols: list[SymbolRecord]
    local_edges: list[EdgeRecord]


class WorkspaceRepository:
    """Persistent multi-project workspace repository ensuring strict project isolation."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Projects & Active Selection
    # ------------------------------------------------------------------
    def upsert_project(
        self, project: ProjectRecord, cache_meta: dict[str, Any] | None = None
    ) -> ProjectRecord:
        with self.db.transaction() as conn:
            self._upsert_project_conn(conn, project, cache_meta=cache_meta)
            ensure_project_fts_table(conn, project.project_id)
        return project

    def _upsert_project_conn(
        self,
        conn: sqlite3.Connection,
        project: ProjectRecord,
        cache_meta: dict[str, Any] | None = None,
    ) -> None:
        if cache_meta is None:
            existing_row = conn.execute(
                "SELECT cache_meta_json FROM projects WHERE project_id = ?",
                (project.project_id,),
            ).fetchone()
            cache_meta_json = str(existing_row["cache_meta_json"]) if existing_row else "{}"
        else:
            cache_meta_json = json.dumps(cache_meta, sort_keys=True)

        conn.execute(
            """
            INSERT INTO projects (
                project_id, slug, name, root_path, repo_identity, worktree_id, stack_json,
                git_branch, git_head, git_dirty, state_fingerprint, index_generation,
                last_index_status, last_index_error, last_indexed_at, cache_meta_json,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(project_id) DO UPDATE SET
                slug = excluded.slug,
                name = excluded.name,
                root_path = excluded.root_path,
                repo_identity = excluded.repo_identity,
                worktree_id = excluded.worktree_id,
                stack_json = excluded.stack_json,
                git_branch = excluded.git_branch,
                git_head = excluded.git_head,
                git_dirty = excluded.git_dirty,
                state_fingerprint = excluded.state_fingerprint,
                index_generation = excluded.index_generation,
                last_index_status = excluded.last_index_status,
                last_index_error = excluded.last_index_error,
                last_indexed_at = excluded.last_indexed_at,
                cache_meta_json = excluded.cache_meta_json,
                updated_at = excluded.updated_at
            """,
            (
                project.project_id,
                project.slug,
                project.name,
                project.root_path,
                project.repo_identity or project.project_id,
                project.worktree_id or project.project_id,
                json.dumps(project.stack),
                project.git_branch,
                project.git_head,
                int(project.git_dirty),
                project.state_fingerprint,
                project.index_generation,
                project.last_index_status,
                project.last_index_error,
                project.last_indexed_at,
                cache_meta_json,
                project.created_at,
                project.updated_at,
            ),
        )

    def get_cache_meta(self, project_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT cache_meta_json FROM projects WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            if not row:
                return {}
            data = json.loads(str(row["cache_meta_json"]))
            return dict(data) if isinstance(data, dict) else {}

    def get_project(self, identifier: str) -> ProjectRecord | None:
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM projects
                WHERE project_id = ? OR slug = ? OR root_path = ? OR worktree_id = ?
                LIMIT 1
                """,
                (identifier, identifier, identifier, identifier),
            ).fetchone()
            return _row_to_project(row) if row else None

    def list_projects(self) -> list[ProjectRecord]:
        with self.db.transaction() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY created_at ASC").fetchall()
            return [_row_to_project(row) for row in rows]

    def set_active_project(self, project_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO project_state (key, value, updated_at)
                VALUES ('active_project_id', ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (project_id, utc_now_iso()),
            )

    def get_active_project_id(self) -> str | None:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT value FROM project_state WHERE key = 'active_project_id'"
            ).fetchone()
            return str(row["value"]) if row else None

    def get_active_project(self) -> ProjectRecord | None:
        active_id = self.get_active_project_id()
        if not active_id:
            return None
        return self.get_project(active_id)

    def delete_project(self, project_id: str) -> None:
        with self.db.transaction() as conn:
            table_name = fts_table_name(project_id)
            conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
            conn.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))
            conn.execute(
                "DELETE FROM project_state WHERE key = 'active_project_id' AND value = ?",
                (project_id,),
            )

    # ------------------------------------------------------------------
    # Incremental Files, Symbols & Atomic Generation Commits
    # ------------------------------------------------------------------
    def get_file_hashes(self, project_id: str) -> dict[str, str]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT rel_path, sha256 FROM files WHERE project_id = ?",
                (project_id,),
            ).fetchall()
            return {str(r["rel_path"]): str(r["sha256"]) for r in rows}

    def list_files(self, project_id: str) -> list[FileRecord]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM files WHERE project_id = ? ORDER BY rel_path ASC",
                (project_id,),
            ).fetchall()
            return [
                FileRecord(
                    project_id=str(r["project_id"]),
                    rel_path=str(r["rel_path"]),
                    sha256=str(r["sha256"]),
                    size_bytes=int(r["size_bytes"]),
                    mtime_ns=int(r["mtime_ns"]),
                    language=str(r["language"]),
                    indexer_tier=IndexerTier(str(r["indexer_tier"])),
                    line_count=int(r["line_count"]),
                    indexed_at=str(r["indexed_at"]),
                )
                for r in rows
            ]

    def commit_index_generation(
        self,
        *,
        project: ProjectRecord,
        deleted_paths: list[str],
        mutations: list[FileBundleMutation],
        replace_local_diagnostics: list[DiagnosticRecord],
        replace_cartograph: tuple[list[EdgeRecord], list[DiagnosticRecord]] | None,
        cache_meta: dict[str, Any],
        before_commit_hook: Any = None,
    ) -> None:
        """Apply an entire index generation atomically inside one SQLite transaction."""
        with self.db.transaction() as conn:
            table_name = ensure_project_fts_table(conn, project.project_id)

            for rel_path in deleted_paths:
                self._delete_file_conn(conn, table_name, project.project_id, rel_path)

            for item in mutations:
                self._upsert_file_bundle_conn(
                    conn,
                    table_name,
                    item.file_rec,
                    item.content,
                    item.symbols,
                    item.local_edges,
                )

            if before_commit_hook is not None:
                before_commit_hook()

            self._replace_provider_diagnostics_conn(
                conn, project.project_id, "local-parsers", replace_local_diagnostics
            )

            if replace_cartograph is not None:
                cg_edges, cg_diags = replace_cartograph
                self._replace_provider_edges_conn(conn, project.project_id, "cartograph", cg_edges)
                self._replace_provider_diagnostics_conn(
                    conn, project.project_id, "cartograph", cg_diags
                )

            self._upsert_project_conn(conn, project, cache_meta=cache_meta)

    def record_index_failure(self, project_id: str, error_message: str) -> None:
        """Record failure status on `projects` without mutating the last complete generation."""
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE projects
                SET last_index_status = 'failed',
                    last_index_error = ?,
                    updated_at = ?
                WHERE project_id = ?
                """,
                (error_message[:500], utc_now_iso(), project_id),
            )

    def _upsert_file_bundle_conn(
        self,
        conn: sqlite3.Connection,
        fts_table: str,
        file_rec: FileRecord,
        content: str,
        symbols: list[SymbolRecord],
        local_edges: list[EdgeRecord],
    ) -> None:
        conn.execute(
            """
            INSERT INTO files (
                project_id, rel_path, sha256, size_bytes, mtime_ns,
                language, indexer_tier, line_count, indexed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(project_id, rel_path) DO UPDATE SET
                sha256 = excluded.sha256,
                size_bytes = excluded.size_bytes,
                mtime_ns = excluded.mtime_ns,
                language = excluded.language,
                indexer_tier = excluded.indexer_tier,
                line_count = excluded.line_count,
                indexed_at = excluded.indexed_at
            """,
            (
                file_rec.project_id,
                file_rec.rel_path,
                file_rec.sha256,
                file_rec.size_bytes,
                file_rec.mtime_ns,
                file_rec.language,
                file_rec.indexer_tier.value,
                file_rec.line_count,
                file_rec.indexed_at,
            ),
        )
        conn.execute(f'DELETE FROM "{fts_table}" WHERE rel_path = ?', (file_rec.rel_path,))
        conn.execute(
            f'INSERT INTO "{fts_table}" (rel_path, language, content) VALUES (?, ?, ?)',
            (file_rec.rel_path, file_rec.language, content),
        )
        conn.execute(
            "DELETE FROM symbols WHERE project_id = ? AND rel_path = ?",
            (file_rec.project_id, file_rec.rel_path),
        )
        if symbols:
            conn.executemany(
                """
                INSERT INTO symbols (
                    project_id, rel_path, name, qualified_name, kind,
                    line_start, line_end, signature, confidence_kind, provenance
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        s.project_id,
                        s.rel_path,
                        s.name,
                        s.qualified_name,
                        s.kind,
                        s.line_start,
                        s.line_end,
                        s.signature,
                        s.confidence_kind.value,
                        s.provenance,
                    )
                    for s in symbols
                ],
            )
        conn.execute(
            "DELETE FROM edges WHERE project_id = ? AND source_file = ? "
            "AND provenance NOT LIKE 'cartograph%'",
            (file_rec.project_id, file_rec.rel_path),
        )
        if local_edges:
            self._insert_edges(conn, local_edges)

    def _delete_file_conn(
        self,
        conn: sqlite3.Connection,
        fts_table: str,
        project_id: str,
        rel_path: str,
    ) -> None:
        conn.execute(f'DELETE FROM "{fts_table}" WHERE rel_path = ?', (rel_path,))
        conn.execute(
            "DELETE FROM edges WHERE project_id = ? AND source_file = ?",
            (project_id, rel_path),
        )
        conn.execute(
            "DELETE FROM files WHERE project_id = ? AND rel_path = ?",
            (project_id, rel_path),
        )

    def _replace_provider_diagnostics_conn(
        self,
        conn: sqlite3.Connection,
        project_id: str,
        provider: str,
        diagnostics: list[DiagnosticRecord],
    ) -> None:
        conn.execute(
            "DELETE FROM diagnostics WHERE project_id = ? AND provider = ?",
            (project_id, provider),
        )
        if diagnostics:
            conn.executemany(
                """
                INSERT INTO diagnostics (
                    project_id, provider, rel_path, severity, kind, message, line
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        d.project_id,
                        d.provider,
                        d.rel_path,
                        d.severity,
                        d.kind,
                        d.message,
                        d.line,
                    )
                    for d in diagnostics
                ],
            )

    def _replace_provider_edges_conn(
        self,
        conn: sqlite3.Connection,
        project_id: str,
        provider_prefix: str,
        edges: list[EdgeRecord],
    ) -> None:
        conn.execute(
            "DELETE FROM edges WHERE project_id = ? AND provenance LIKE ?",
            (project_id, f"{provider_prefix}%"),
        )
        if edges:
            self._insert_edges(conn, edges)

    def _insert_edges(self, conn: sqlite3.Connection, edges: list[EdgeRecord]) -> None:
        conn.executemany(
            """
            INSERT INTO edges (
                project_id, source_symbol, source_file, target_symbol, target_file,
                kind, confidence_kind, confidence_score, provenance, evidence, line, calibrated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    e.project_id,
                    e.source_symbol,
                    e.source_file,
                    e.target_symbol,
                    e.target_file,
                    e.kind,
                    e.confidence_kind.value,
                    e.confidence_score,
                    e.provenance,
                    e.evidence,
                    e.line,
                    int(e.calibrated),
                )
                for e in edges
            ],
        )

    # ------------------------------------------------------------------
    # Search, Inspection & Graph Queries
    # ------------------------------------------------------------------
    def list_symbols(
        self, project_id: str, rel_path: str | None = None, limit: int = 200
    ) -> list[SymbolRecord]:
        with self.db.transaction() as conn:
            if rel_path is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM symbols
                    WHERE project_id = ? AND rel_path = ?
                    ORDER BY line_start ASC
                    LIMIT ?
                    """,
                    (project_id, rel_path, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM symbols
                    WHERE project_id = ?
                    ORDER BY rel_path ASC, line_start ASC
                    LIMIT ?
                    """,
                    (project_id, limit),
                ).fetchall()
            return [
                SymbolRecord(
                    project_id=str(r["project_id"]),
                    rel_path=str(r["rel_path"]),
                    name=str(r["name"]),
                    qualified_name=str(r["qualified_name"]),
                    kind=str(r["kind"]),
                    line_start=int(r["line_start"]),
                    line_end=int(r["line_end"]),
                    signature=str(r["signature"]),
                    confidence_kind=ConfidenceKind(str(r["confidence_kind"])),
                    provenance=str(r["provenance"]),
                )
                for r in rows
            ]

    def search_symbols(self, project_id: str, query: str, limit: int = 20) -> list[SearchHit]:
        terms = extract_query_terms(query)
        if not terms:
            stripped = query.strip().lower()
            terms = [stripped] if stripped else []
        if not terms:
            return []

        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM symbols WHERE project_id = ?",
                (project_id,),
            ).fetchall()

        hits: list[SearchHit] = []
        for r in rows:
            name = str(r["name"])
            qname = str(r["qualified_name"])
            rel_path = str(r["rel_path"])
            sig = str(r["signature"])
            haystack = f"{name} {qname} {sig}".lower()
            score = 0.0
            for term in terms:
                if name.lower() == term or qname.lower() == term:
                    score += 5.0
                elif term in name.lower():
                    score += 3.0
                elif term in qname.lower():
                    score += 1.5
                elif term in haystack:
                    score += 0.75
            if score > 0.0:
                hits.append(
                    SearchHit(
                        hit_type="symbol",
                        rel_path=rel_path,
                        symbol_name=name,
                        qualified_name=qname,
                        kind=str(r["kind"]),
                        line_start=int(r["line_start"]),
                        line_end=int(r["line_end"]),
                        score=score,
                        snippet=sig or qname,
                        confidence_kind=ConfidenceKind(str(r["confidence_kind"])),
                        provenance=str(r["provenance"]),
                    )
                )

        hits.sort(key=lambda h: (-h.score, h.rel_path, h.line_start))
        return hits[:limit]

    def search_fts(self, project_id: str, query: str, limit: int = 20) -> list[SearchHit]:
        fts_query = _fts_safe_query(query)
        if not fts_query:
            return []
        table_name = fts_table_name(project_id)
        with self.db.transaction() as conn:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
                (table_name,),
            ).fetchone()
            if not exists:
                return []
            rows = conn.execute(
                f"""
                SELECT
                    rel_path,
                    language,
                    bm25("{table_name}") AS rank_score,
                    snippet("{table_name}", 2, '', '', ' ... ', 24) AS match_snippet
                FROM "{table_name}"
                WHERE "{table_name}" MATCH ?
                ORDER BY rank_score ASC, rel_path ASC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()

        hits: list[SearchHit] = []
        for r in rows:
            raw_rank = float(r["rank_score"])
            normalized_score = max(0.1, -raw_rank + 1.0)
            hits.append(
                SearchHit(
                    hit_type="text",
                    rel_path=str(r["rel_path"]),
                    symbol_name=None,
                    qualified_name=None,
                    kind=f"fts5:{r['language']}",
                    line_start=1,
                    line_end=1,
                    score=normalized_score,
                    snippet=str(r["match_snippet"]).strip(),
                    confidence_kind=ConfidenceKind.HEURISTIC,
                    provenance="sqlite-fts5",
                )
            )
        return hits

    def list_edges(self, project_id: str, limit: int = 2000) -> list[EdgeRecord]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM edges
                WHERE project_id = ?
                ORDER BY edge_id ASC
                LIMIT ?
                """,
                (project_id, limit),
            ).fetchall()
            return [self._row_to_edge(r) for r in rows]

    def find_edges_for_symbol(self, project_id: str, symbol: str) -> list[EdgeRecord]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM edges
                WHERE project_id = ?
                  AND (source_symbol = ? OR target_symbol = ?
                       OR source_symbol LIKE ? OR target_symbol LIKE ?)
                ORDER BY edge_id ASC
                """,
                (project_id, symbol, symbol, f"%.{symbol}", f"%.{symbol}"),
            ).fetchall()
            return [self._row_to_edge(r) for r in rows]

    def find_reverse_dependents(self, project_id: str, target_symbol: str) -> list[EdgeRecord]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM edges
                WHERE project_id = ?
                  AND (target_symbol = ? OR target_symbol LIKE ?)
                ORDER BY edge_id ASC
                """,
                (project_id, target_symbol, f"%.{target_symbol}"),
            ).fetchall()
            return [self._row_to_edge(r) for r in rows]

    def list_diagnostics(self, project_id: str, limit: int = 100) -> list[DiagnosticRecord]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM diagnostics WHERE project_id = ? ORDER BY diag_id ASC LIMIT ?",
                (project_id, limit),
            ).fetchall()
            return [
                DiagnosticRecord(
                    project_id=str(r["project_id"]),
                    provider=str(r["provider"]),
                    rel_path=str(r["rel_path"]),
                    severity=r["severity"],
                    kind=str(r["kind"]),
                    message=str(r["message"]),
                    line=r["line"],
                )
                for r in rows
            ]

    def get_project_stats(self, project_id: str) -> dict[str, Any]:
        with self.db.transaction() as conn:
            file_rows = conn.execute(
                """
                SELECT language, indexer_tier, COUNT(*) AS cnt, SUM(line_count) AS lines
                FROM files WHERE project_id = ?
                GROUP BY language, indexer_tier
                ORDER BY cnt DESC
                """,
                (project_id,),
            ).fetchall()
            sym_count = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM symbols WHERE project_id = ?", (project_id,)
                ).fetchone()["c"]
            )
            edge_rows = conn.execute(
                """
                SELECT kind, confidence_kind, COUNT(*) AS cnt
                FROM edges WHERE project_id = ?
                GROUP BY kind, confidence_kind
                """,
                (project_id,),
            ).fetchall()
            diag_count = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM diagnostics WHERE project_id = ?", (project_id,)
                ).fetchone()["c"]
            )
        languages: dict[str, int] = {}
        tiers: dict[str, int] = {}
        total_files = 0
        total_lines = 0
        for r in file_rows:
            cnt = int(r["cnt"])
            total_files += cnt
            total_lines += int(r["lines"] or 0)
            lang = str(r["language"])
            tier = str(r["indexer_tier"])
            languages[lang] = languages.get(lang, 0) + cnt
            tiers[tier] = tiers.get(tier, 0) + cnt
        return {
            "total_files": total_files,
            "total_lines": total_lines,
            "languages": languages,
            "indexer_tiers": tiers,
            "total_symbols": sym_count,
            "total_edges": sum(int(r["cnt"]) for r in edge_rows),
            "edge_breakdown": [
                {
                    "kind": str(r["kind"]),
                    "confidence_kind": str(r["confidence_kind"]),
                    "count": int(r["cnt"]),
                }
                for r in edge_rows
            ],
            "diagnostics_count": diag_count,
        }

    # ------------------------------------------------------------------
    # Context Snapshots
    # ------------------------------------------------------------------
    def save_context_snapshot(self, package: ContextPackage, markdown: str) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO context_snapshots (
                    snapshot_id, project_id, task, token_budget, estimated_tokens,
                    state_fingerprint, referenced_files_json, package_json,
                    package_markdown, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    package.package_id,
                    package.project_id,
                    package.task,
                    package.token_budget,
                    package.estimated_tokens,
                    package.state_fingerprint,
                    json.dumps(package.referenced_files),
                    package.model_dump_json(),
                    markdown,
                    package.generated_at,
                ),
            )

    def get_context_snapshot(self, snapshot_id: str) -> ContextPackage | None:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT package_json FROM context_snapshots WHERE snapshot_id = ? LIMIT 1",
                (snapshot_id,),
            ).fetchone()
            if not row:
                return None
            return ContextPackage.model_validate_json(str(row["package_json"]))

    def list_context_snapshots(self, project_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT snapshot_id, task, token_budget, estimated_tokens,
                       state_fingerprint, created_at
                FROM context_snapshots
                WHERE project_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (project_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def _row_to_edge(row: sqlite3.Row) -> EdgeRecord:
        return EdgeRecord(
            project_id=str(row["project_id"]),
            source_symbol=str(row["source_symbol"]),
            source_file=row["source_file"],
            target_symbol=str(row["target_symbol"]),
            target_file=row["target_file"],
            kind=str(row["kind"]),
            confidence_kind=ConfidenceKind(str(row["confidence_kind"])),
            confidence_score=row["confidence_score"],
            provenance=str(row["provenance"]),
            evidence=str(row["evidence"]),
            line=row["line"],
            calibrated=bool(row["calibrated"]),
        )

    # ------------------------------------------------------------------
    # Persistent Task Journal, Ordered Events & Verification Records
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(
            task_id=str(row["task_id"]),
            project_id=str(row["project_id"]),
            worktree_id=str(row["worktree_id"]),
            objective=str(row["objective"]),
            acceptance_criteria=list(json.loads(str(row["acceptance_criteria_json"]))),
            next_action=str(row["next_action"]),
            status=TaskStatus(str(row["status"])),
            role=TaskRole(row["role"]) if row["role"] else None,
            owner=str(row["owner"]) if row["owner"] else None,
            version=int(row["version"]),
            linked_snapshot_id=(
                str(row["linked_snapshot_id"]) if row["linked_snapshot_id"] else None
            ),
            linked_refs=list(json.loads(str(row["linked_refs_json"]))),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            claimed_at=str(row["claimed_at"]) if row["claimed_at"] else None,
            closed_at=str(row["closed_at"]) if row["closed_at"] else None,
        )

    @staticmethod
    def _row_to_task_event(row: sqlite3.Row) -> TaskEventRecord:
        return TaskEventRecord(
            seq=int(row["seq"]),
            event_id=str(row["event_id"]),
            task_id=str(row["task_id"]),
            project_id=str(row["project_id"]),
            worktree_id=str(row["worktree_id"]),
            task_version=int(row["task_version"]),
            event_kind=TaskEventKind(str(row["event_kind"])),
            actor=str(row["actor"]),
            summary=str(row["summary"]),
            rationale=str(row["rationale"]) if row["rationale"] is not None else None,
            supersedes_event_id=(
                str(row["supersedes_event_id"]) if row["supersedes_event_id"] is not None else None
            ),
            payload=dict(json.loads(str(row["payload_json"]))),
            created_at=str(row["created_at"]),
        )

    @staticmethod
    def _row_to_verification(row: sqlite3.Row) -> VerificationRecord:
        raw_res = str(row["result"])
        valid_res: VerificationResultStatus = (
            raw_res  # type: ignore[assignment]
            if raw_res in {"passed", "failed", "skipped", "inconclusive", "unknown"}
            else "unknown"
        )
        raw_orig = str(row["origin"])
        return VerificationRecord(
            verification_id=str(row["verification_id"]),
            task_id=str(row["task_id"]),
            project_id=str(row["project_id"]),
            worktree_id=str(row["worktree_id"]),
            command=str(row["command"]),
            result=valid_res,
            origin="observed" if raw_orig == "observed" else "reported",
            actor=str(row["actor"]),
            git_head=str(row["git_head"]) if row["git_head"] is not None else None,
            git_dirty=bool(row["git_dirty"]),
            tested_fingerprint=str(row["tested_fingerprint"]),
            tested_files=dict(json.loads(str(row["tested_files_json"]))),
            evidence_ids=list(json.loads(str(row["evidence_ids_json"]))),
            note=str(row["note"]) if row["note"] is not None else None,
            recorded_at=str(row["recorded_at"]),
        )

    def _find_task_row_conn(self, conn: sqlite3.Connection, identifier: str) -> sqlite3.Row | None:
        clean = identifier.strip()
        if not clean:
            return None
        exact = conn.execute(
            "SELECT * FROM tasks WHERE task_id = ? LIMIT 1",
            (clean,),
        ).fetchone()
        if exact is not None:
            return cast(sqlite3.Row, exact)
        if len(clean) >= 6:
            pref = conn.execute(
                "SELECT * FROM tasks WHERE task_id LIKE ? ORDER BY created_at ASC LIMIT 2",
                (f"{clean}%",),
            ).fetchall()
            if len(pref) == 1:
                return cast(sqlite3.Row, pref[0])
            if len(pref) > 1:
                raise TaskConflictError(
                    f"Ambiguous task prefix '{clean}'; specify the full task_id."
                )
        return None

    def _resolve_task_conn(
        self,
        conn: sqlite3.Connection,
        identifier: str,
        *,
        project_id: str,
        worktree_id: str,
    ) -> sqlite3.Row:
        row = self._find_task_row_conn(conn, identifier)
        if row is None:
            raise KeyError(f"Task '{identifier}' not found.")
        if str(row["project_id"]) != project_id or str(row["worktree_id"]) != worktree_id:
            raise ProjectMismatchError(
                f"Task '{row['task_id']}' does not belong to target project/worktree "
                f"({project_id} / {worktree_id})."
            )
        return row

    def create_task_atomic(
        self,
        task: TaskRecord,
        initial_event: TaskEventRecord,
        before_event_hook: Callable[[], None] | None = None,
        *,
        after: list[str] | None = None,
    ) -> tuple[TaskRecord, TaskEventRecord]:
        with self.db.immediate_transaction() as conn:
            # Existing tasks only. Every edge points backwards in creation order.
            parents = sorted(
                {
                    str(
                        self._resolve_task_conn(
                            conn, parent, project_id=task.project_id, worktree_id=task.worktree_id
                        )["task_id"]
                    )
                    for parent in after or []
                }
            )
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, project_id, worktree_id, objective, acceptance_criteria_json,
                    next_action, status, owner, version, linked_snapshot_id, linked_refs_json,
                    created_at, updated_at, claimed_at, closed_at, role
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task.task_id,
                    task.project_id,
                    task.worktree_id,
                    task.objective,
                    json.dumps(task.acceptance_criteria),
                    task.next_action,
                    task.status.value,
                    task.owner,
                    task.version,
                    task.linked_snapshot_id,
                    json.dumps(task.linked_refs),
                    task.created_at,
                    task.updated_at,
                    task.claimed_at,
                    task.closed_at,
                    task.role,
                ),
            )
            if parents:
                conn.executemany(
                    "INSERT INTO task_dependencies VALUES(?,?)",
                    [(task.task_id, parent) for parent in parents],
                )
                initial_event.payload["after"] = parents
            if before_event_hook is not None:
                before_event_hook()
            stored_event = self._insert_event_conn(conn, initial_event)
            row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task.task_id,)).fetchone()
            assert row is not None
            return self._row_to_task(row), stored_event

    def get_task(self, identifier: str, *, project_id: str, worktree_id: str) -> TaskRecord:
        with self.db.transaction() as conn:
            row = self._resolve_task_conn(
                conn, identifier, project_id=project_id, worktree_id=worktree_id
            )
            return self._row_to_task(row)

    def list_tasks(
        self,
        *,
        project_id: str,
        worktree_id: str,
        status: TaskStatus | None = None,
        limit: int = 100,
    ) -> list[TaskRecord]:
        with self.db.transaction() as conn:
            if status is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM tasks
                    WHERE project_id = ? AND worktree_id = ? AND status = ?
                    ORDER BY updated_at DESC, created_at DESC
                    LIMIT ?
                    """,
                    (project_id, worktree_id, status.value, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM tasks
                    WHERE project_id = ? AND worktree_id = ?
                    ORDER BY updated_at DESC, created_at DESC
                    LIMIT ?
                    """,
                    (project_id, worktree_id, limit),
                ).fetchall()
            return [self._row_to_task(r) for r in rows]

    def _insert_event_conn(self, conn: sqlite3.Connection, ev: TaskEventRecord) -> TaskEventRecord:
        if ev.supersedes_event_id is not None:
            prev = conn.execute(
                """
                SELECT 1 FROM task_events
                WHERE event_id = ? AND task_id = ? AND project_id = ? AND worktree_id = ?
                """,
                (ev.supersedes_event_id, ev.task_id, ev.project_id, ev.worktree_id),
            ).fetchone()
            if prev is None:
                raise KeyError(
                    f"Superseded event '{ev.supersedes_event_id}' not found on task '{ev.task_id}'."
                )
        cur = conn.execute(
            """
            INSERT INTO task_events (
                event_id, task_id, project_id, worktree_id, task_version,
                event_kind, actor, summary, rationale, supersedes_event_id,
                payload_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ev.event_id,
                ev.task_id,
                ev.project_id,
                ev.worktree_id,
                ev.task_version,
                ev.event_kind.value,
                ev.actor,
                ev.summary,
                ev.rationale,
                ev.supersedes_event_id,
                json.dumps(ev.payload, sort_keys=True),
                ev.created_at,
            ),
        )
        return ev.model_copy(update={"seq": int(cur.lastrowid or 0)})

    @staticmethod
    def _assert_ready(conn: sqlite3.Connection, task_id: str) -> None:
        if conn.execute(
            """
            SELECT 1 FROM task_dependencies d
            JOIN tasks t ON t.task_id=d.prerequisite
            WHERE d.task_id=? AND t.status!='completed' LIMIT 1
        """,
            (task_id,),
        ).fetchone():
            raise TaskConflictError(
                "Complete prerequisites before claiming or completing this task"
            )

    def ready_tasks(self, project: ProjectRecord, role: TaskRole | None = None) -> list[TaskRecord]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM tasks t
                WHERE project_id=? AND worktree_id=? AND status='open' AND owner IS NULL
                    AND (? IS NULL OR role=?)
                    AND NOT EXISTS (
                        SELECT 1 FROM task_dependencies d
                        JOIN tasks p ON p.task_id=d.prerequisite
                        WHERE d.task_id=t.task_id AND p.status!='completed'
                    )
                ORDER BY created_at,task_id
            """,
                (project.project_id, project.worktree_id, role, role),
            )
            return [self._row_to_task(row) for row in rows]

    def pending_dependencies(self, task: TaskRecord) -> list[str]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT p.task_id FROM task_dependencies d
                JOIN tasks p ON p.task_id=d.prerequisite
                WHERE d.task_id=? AND p.project_id=? AND p.worktree_id=?
                      AND p.status!='completed' ORDER BY p.task_id
            """,
                (task.task_id, task.project_id, task.worktree_id),
            )
            return [str(row[0]) for row in rows]

    @staticmethod
    def _check_lease(conn: sqlite3.Connection, task_id: str) -> None:
        row = conn.execute(
            """
            SELECT payload_json FROM task_events
            WHERE task_id=? AND event_kind IN ('claimed','heartbeat','claim-recovered')
            ORDER BY seq DESC LIMIT 1
        """,
            (task_id,),
        ).fetchone()
        expires = json.loads(row[0]).get("expires_at") if row else None
        if expires and datetime.fromisoformat(expires) <= datetime.fromisoformat(utc_now_iso()):
            raise OwnershipConflictError("Lease expired. Use task recover to fence the old owner.")

    @staticmethod
    def _start_lease(event: TaskEventRecord) -> None:
        seconds = event.payload.get("lease_seconds")
        if seconds is not None:
            if type(seconds) is not int or not 1 <= seconds <= 86400:
                raise ValueError("A lease must be between 1 and 86400 seconds")
            expiry = datetime.fromisoformat(utc_now_iso()) + timedelta(seconds=seconds)
            event.payload["expires_at"] = expiry.isoformat()

    def claim_task_atomic(
        self,
        *,
        task_id: str,
        project_id: str,
        worktree_id: str,
        actor: str,
        expected_version: int,
        event: TaskEventRecord,
        now: str,
        before_event_hook: Callable[[], None] | None = None,
    ) -> tuple[TaskRecord, TaskEventRecord]:
        with self.db.immediate_transaction() as conn:
            row = self._resolve_task_conn(
                conn, task_id, project_id=project_id, worktree_id=worktree_id
            )
            full_id = str(row["task_id"])
            curr_ver = int(row["version"])
            curr_status = str(row["status"])
            curr_owner = str(row["owner"]) if row["owner"] else None

            if curr_ver != expected_version:
                raise StaleVersionError(
                    f"Stale version for task '{full_id}': expected v{expected_version}, "
                    f"live is v{curr_ver} (status={curr_status}, owner={curr_owner or 'none'})."
                )
            if curr_status in {TaskStatus.COMPLETED.value, TaskStatus.CANCELLED.value}:
                raise TaskConflictError(
                    f"Task '{full_id}' is '{curr_status}' and cannot be claimed."
                )
            if curr_owner is not None:
                raise OwnershipConflictError(
                    f"Task '{full_id}' is already claimed by '{curr_owner}' (v{curr_ver}). "
                    "Release it first or use `task recover` for abandoned claims."
                )
            if curr_status not in {TaskStatus.OPEN.value, TaskStatus.BLOCKED.value}:
                raise TaskConflictError(
                    f"Task '{full_id}' cannot be claimed from state '{curr_status}'."
                )

            self._start_lease(event)
            self._assert_ready(conn, full_id)
            cur = conn.execute(
                """
                UPDATE tasks
                SET status = 'in_progress',
                    owner = ?,
                    version = version + 1,
                    claimed_at = ?,
                    updated_at = ?
                WHERE task_id = ?
                  AND project_id = ?
                  AND worktree_id = ?
                  AND version = ?
                  AND status IN ('open', 'blocked')
                  AND (owner IS NULL OR owner = '')
                """,
                (actor, now, now, full_id, project_id, worktree_id, expected_version),
            )
            if cur.rowcount != 1:
                raise StaleVersionError(
                    f"Concurrent modification rejected claim on task '{full_id}'."
                )
            if before_event_hook is not None:
                before_event_hook()
            stored_ev = self._insert_event_conn(
                conn,
                event.model_copy(update={"task_id": full_id, "task_version": expected_version + 1}),
            )
            updated_row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (full_id,)
            ).fetchone()
            assert updated_row is not None
            return self._row_to_task(updated_row), stored_ev

    def mutate_task_atomic(
        self,
        *,
        task_id: str,
        project_id: str,
        worktree_id: str,
        actor: str,
        expected_version: int,
        mode: str,
        event: TaskEventRecord,
        now: str,
        new_status: TaskStatus | None = None,
        new_next_action: str | None = None,
        new_acceptance: list[str] | None = None,
        linked_snapshot_id: str | None = None,
        add_refs: list[str] | None = None,
        claim_after_recover: bool = False,
        before_event_hook: Callable[[], None] | None = None,
    ) -> tuple[TaskRecord, TaskEventRecord]:
        with self.db.immediate_transaction() as conn:
            row = self._resolve_task_conn(
                conn, task_id, project_id=project_id, worktree_id=worktree_id
            )
            full_id = str(row["task_id"])
            curr_ver = int(row["version"])
            curr_status = TaskStatus(str(row["status"]))
            curr_owner = str(row["owner"]) if row["owner"] else None

            if curr_ver != expected_version:
                raise StaleVersionError(
                    f"Stale version for task '{full_id}': expected v{expected_version}, "
                    f"live is v{curr_ver} (status={curr_status.value}, "
                    f"owner={curr_owner or 'none'})."
                )

            target_status = curr_status
            target_owner: str | None = curr_owner
            claimed_at = str(row["claimed_at"]) if row["claimed_at"] else None
            closed_at = str(row["closed_at"]) if row["closed_at"] else None

            if curr_owner and mode != "recover":
                self._check_lease(conn, full_id)
            if mode == "heartbeat":
                if curr_owner != actor:
                    raise OwnershipConflictError("Only the current owner can renew a lease")
                self._start_lease(event)

            if mode == "release":
                if curr_owner is None:
                    raise TaskConflictError(f"Task '{full_id}' has no active owner to release.")
                if curr_owner != actor:
                    raise OwnershipConflictError(
                        f"Only current owner '{curr_owner}' can release task '{full_id}' "
                        f"(got '{actor}'). Use `task recover` if abandoned."
                    )
                target_owner = None
                if curr_status == TaskStatus.IN_PROGRESS:
                    target_status = TaskStatus.OPEN
            elif mode == "recover":
                if curr_owner is None and curr_status != TaskStatus.IN_PROGRESS:
                    raise TaskConflictError(
                        f"Task '{full_id}' has no active or abandoned claim to recover."
                    )
                if curr_status in {TaskStatus.COMPLETED, TaskStatus.CANCELLED}:
                    raise TaskConflictError(
                        f"Cannot recover terminal task '{full_id}' ({curr_status.value})."
                    )
                if claim_after_recover:
                    target_owner = actor
                    target_status = TaskStatus.IN_PROGRESS
                    claimed_at = now
                else:
                    target_owner = None
                    target_status = TaskStatus.OPEN
            else:
                # note / update / evidence: reject if claimed by someone else!
                if curr_owner is not None and curr_owner != actor:
                    raise OwnershipConflictError(
                        f"Task '{full_id}' is locked by '{curr_owner}'; '{actor}' cannot mutate "
                        f"without release or `task recover`."
                    )
                if new_status is not None and new_status != curr_status:
                    if curr_status in {TaskStatus.COMPLETED, TaskStatus.CANCELLED}:
                        raise TaskConflictError(
                            f"Task '{full_id}' is '{curr_status.value}' and cannot transition "
                            f"to '{new_status.value}'."
                        )
                    if new_status == TaskStatus.IN_PROGRESS and curr_owner is None:
                        raise TaskConflictError(
                            "Use `task claim` to move an unclaimed task into `in_progress`."
                        )
                    target_status = new_status
                    if new_status in {TaskStatus.COMPLETED, TaskStatus.CANCELLED}:
                        target_owner = None
                        closed_at = now

            if target_status in {TaskStatus.COMPLETED, TaskStatus.IN_PROGRESS}:
                self._assert_ready(conn, full_id)
            next_act = new_next_action if new_next_action is not None else str(row["next_action"])
            acc_json = (
                json.dumps(new_acceptance)
                if new_acceptance is not None
                else str(row["acceptance_criteria_json"])
            )
            snap_id = (
                linked_snapshot_id
                if linked_snapshot_id is not None
                else (str(row["linked_snapshot_id"]) if row["linked_snapshot_id"] else None)
            )
            existing_refs = list(json.loads(str(row["linked_refs_json"])))
            if add_refs:
                for ref in add_refs:
                    if ref not in existing_refs:
                        existing_refs.append(ref)

            cur = conn.execute(
                """
                UPDATE tasks
                SET status = ?,
                    owner = ?,
                    version = version + 1,
                    next_action = ?,
                    acceptance_criteria_json = ?,
                    linked_snapshot_id = ?,
                    linked_refs_json = ?,
                    claimed_at = ?,
                    closed_at = ?,
                    updated_at = ?
                WHERE task_id = ?
                  AND project_id = ?
                  AND worktree_id = ?
                  AND version = ?
                """,
                (
                    target_status.value,
                    target_owner,
                    next_act,
                    acc_json,
                    snap_id,
                    json.dumps(existing_refs),
                    claimed_at,
                    closed_at,
                    now,
                    full_id,
                    project_id,
                    worktree_id,
                    expected_version,
                ),
            )
            if cur.rowcount != 1:
                raise StaleVersionError(
                    f"Concurrent modification rejected update on task '{full_id}'."
                )
            if before_event_hook is not None:
                before_event_hook()
            stored_ev = self._insert_event_conn(
                conn,
                event.model_copy(update={"task_id": full_id, "task_version": expected_version + 1}),
            )
            updated_row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (full_id,)
            ).fetchone()
            assert updated_row is not None
            return self._row_to_task(updated_row), stored_ev

    def record_verification_atomic(
        self,
        *,
        task_id: str,
        project_id: str,
        worktree_id: str,
        actor: str,
        expected_version: int,
        verification: VerificationRecord,
        event: TaskEventRecord,
        now: str,
        before_event_hook: Callable[[], None] | None = None,
    ) -> tuple[TaskRecord, VerificationRecord, TaskEventRecord]:
        with self.db.immediate_transaction() as conn:
            row = self._resolve_task_conn(
                conn, task_id, project_id=project_id, worktree_id=worktree_id
            )
            full_id = str(row["task_id"])
            curr_ver = int(row["version"])
            curr_owner = str(row["owner"]) if row["owner"] else None

            if curr_ver != expected_version:
                raise StaleVersionError(
                    f"Stale version for task '{full_id}': expected v{expected_version}, "
                    f"live is v{curr_ver}."
                )
            if curr_owner is not None and curr_owner != actor:
                raise OwnershipConflictError(
                    f"Task '{full_id}' is claimed by '{curr_owner}'; '{actor}' cannot attach "
                    "verification evidence without ownership recovery."
                )

            if curr_owner:
                self._check_lease(conn, full_id)
            cur = conn.execute(
                """
                UPDATE tasks
                SET version = version + 1,
                    updated_at = ?
                WHERE task_id = ? AND project_id = ? AND worktree_id = ? AND version = ?
                """,
                (now, full_id, project_id, worktree_id, expected_version),
            )
            if cur.rowcount != 1:
                raise StaleVersionError(
                    f"Concurrent modification rejected verification on task '{full_id}'."
                )
            if before_event_hook is not None:
                before_event_hook()

            stored_ver = verification.model_copy(update={"task_id": full_id})
            conn.execute(
                """
                INSERT INTO verification_records (
                    verification_id, task_id, project_id, worktree_id, command, result,
                    origin, actor, git_head, git_dirty, tested_fingerprint,
                    tested_files_json, evidence_ids_json, note, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stored_ver.verification_id,
                    stored_ver.task_id,
                    stored_ver.project_id,
                    stored_ver.worktree_id,
                    stored_ver.command,
                    stored_ver.result,
                    stored_ver.origin,
                    stored_ver.actor,
                    stored_ver.git_head,
                    int(stored_ver.git_dirty),
                    stored_ver.tested_fingerprint,
                    json.dumps(stored_ver.tested_files, sort_keys=True),
                    json.dumps(stored_ver.evidence_ids),
                    stored_ver.note,
                    stored_ver.recorded_at,
                ),
            )
            stored_ev = self._insert_event_conn(
                conn,
                event.model_copy(update={"task_id": full_id, "task_version": expected_version + 1}),
            )
            updated_row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (full_id,)
            ).fetchone()
            assert updated_row is not None
            return self._row_to_task(updated_row), stored_ver, stored_ev

    def list_task_events(
        self, task_id: str, *, project_id: str, worktree_id: str, limit: int = 200
    ) -> list[TaskEventRecord]:
        with self.db.transaction() as conn:
            row = self._resolve_task_conn(
                conn, task_id, project_id=project_id, worktree_id=worktree_id
            )
            full_id = str(row["task_id"])
            rows = conn.execute(
                """
                SELECT * FROM task_events
                WHERE task_id = ? AND project_id = ? AND worktree_id = ?
                ORDER BY seq ASC
                LIMIT ?
                """,
                (full_id, project_id, worktree_id, limit),
            ).fetchall()
            return [self._row_to_task_event(r) for r in rows]

    def list_verifications(
        self, task_id: str, *, project_id: str, worktree_id: str, limit: int = 100
    ) -> list[VerificationRecord]:
        with self.db.transaction() as conn:
            row = self._resolve_task_conn(
                conn, task_id, project_id=project_id, worktree_id=worktree_id
            )
            full_id = str(row["task_id"])
            rows = conn.execute(
                """
                SELECT * FROM verification_records
                WHERE task_id = ? AND project_id = ? AND worktree_id = ?
                ORDER BY recorded_at DESC
                LIMIT ?
                """,
                (full_id, project_id, worktree_id, limit),
            ).fetchall()
            return [self._row_to_verification(r) for r in rows]
