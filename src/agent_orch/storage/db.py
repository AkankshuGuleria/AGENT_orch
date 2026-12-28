"""SQLite WAL + per-project isolated FTS5 persistent database and migrations."""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from agent_orch.models import utc_now_iso

SCHEMA_VERSION = 7

_VALID_HEX_RE = re.compile(r"^[0-9a-f]{32}$")


def fts_table_name(project_id: str) -> str:
    """Return a validated, strictly per-project FTS5 virtual table name."""
    cleaned = project_id.replace("-", "").lower()
    if not _VALID_HEX_RE.match(cleaned):
        raise ValueError(f"Invalid project_id for FTS5 partition: {project_id!r}")
    return f"files_fts_{cleaned}"


def ensure_project_fts_table(conn: sqlite3.Connection, project_id: str) -> str:
    """Create the isolated FTS5 virtual table for `project_id` if absent."""
    table_name = fts_table_name(project_id)
    conn.execute(
        f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS "{table_name}" USING fts5(
            rel_path,
            language UNINDEXED,
            content,
            tokenize='unicode61'
        )
        """
    )
    return table_name


def _execute_schema(conn: sqlite3.Connection, script: str) -> None:
    """Keep schema changes in the caller's transaction. executescript commits implicitly."""
    statement = ""
    for line in script.splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            conn.execute(statement)
            statement = ""
    if statement.strip():
        raise ValueError("Incomplete schema statement")


def _migrate_v1(conn: sqlite3.Connection) -> None:
    _execute_schema(
        conn,
        """
        CREATE TABLE IF NOT EXISTS projects (
            project_id TEXT PRIMARY KEY,
            slug TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            root_path TEXT NOT NULL UNIQUE,
            stack_json TEXT NOT NULL,
            git_branch TEXT,
            git_head TEXT,
            git_dirty INTEGER NOT NULL DEFAULT 0,
            state_fingerprint TEXT NOT NULL DEFAULT '',
            last_indexed_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS project_state (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS files (
            project_id TEXT NOT NULL,
            rel_path TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            language TEXT NOT NULL,
            indexer_tier TEXT NOT NULL,
            line_count INTEGER NOT NULL,
            indexed_at TEXT NOT NULL,
            PRIMARY KEY (project_id, rel_path),
            FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS symbols (
            symbol_id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id TEXT NOT NULL,
            rel_path TEXT NOT NULL,
            name TEXT NOT NULL,
            qualified_name TEXT NOT NULL,
            kind TEXT NOT NULL,
            line_start INTEGER NOT NULL,
            line_end INTEGER NOT NULL,
            signature TEXT NOT NULL DEFAULT '',
            confidence_kind TEXT NOT NULL,
            provenance TEXT NOT NULL,
            FOREIGN KEY (project_id, rel_path)
                REFERENCES files(project_id, rel_path) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_symbols_project_name
            ON symbols(project_id, name);
        CREATE INDEX IF NOT EXISTS idx_symbols_project_qname
            ON symbols(project_id, qualified_name);
        CREATE INDEX IF NOT EXISTS idx_symbols_project_file
            ON symbols(project_id, rel_path);

        CREATE TABLE IF NOT EXISTS edges (
            edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id TEXT NOT NULL,
            source_symbol TEXT NOT NULL,
            source_file TEXT,
            target_symbol TEXT NOT NULL,
            target_file TEXT,
            kind TEXT NOT NULL,
            confidence_kind TEXT NOT NULL,
            confidence_score REAL,
            provenance TEXT NOT NULL,
            evidence TEXT NOT NULL,
            line INTEGER,
            calibrated INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_edges_project_source
            ON edges(project_id, source_symbol);
        CREATE INDEX IF NOT EXISTS idx_edges_project_target
            ON edges(project_id, target_symbol);

        CREATE TABLE IF NOT EXISTS diagnostics (
            diag_id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id TEXT NOT NULL,
            provider TEXT NOT NULL,
            rel_path TEXT NOT NULL,
            severity TEXT NOT NULL,
            kind TEXT NOT NULL,
            message TEXT NOT NULL,
            line INTEGER,
            FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
            project_id UNINDEXED,
            rel_path,
            language UNINDEXED,
            content,
            tokenize='unicode61'
        );

        CREATE TABLE IF NOT EXISTS context_snapshots (
            snapshot_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            task TEXT NOT NULL,
            token_budget INTEGER NOT NULL,
            estimated_tokens INTEGER NOT NULL,
            state_fingerprint TEXT NOT NULL,
            referenced_files_json TEXT NOT NULL,
            package_json TEXT NOT NULL,
            package_markdown TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
        );
        """,
    )


def _migrate_v2(conn: sqlite3.Connection) -> None:
    """Add worktree/generation metadata and isolate FTS5 tables per project."""
    cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(projects)").fetchall()}
    if "repo_identity" not in cols:
        conn.execute("ALTER TABLE projects ADD COLUMN repo_identity TEXT NOT NULL DEFAULT ''")
    if "worktree_id" not in cols:
        conn.execute("ALTER TABLE projects ADD COLUMN worktree_id TEXT NOT NULL DEFAULT ''")
    if "index_generation" not in cols:
        conn.execute("ALTER TABLE projects ADD COLUMN index_generation INTEGER NOT NULL DEFAULT 0")
    if "last_index_status" not in cols:
        conn.execute(
            "ALTER TABLE projects ADD COLUMN last_index_status TEXT NOT NULL DEFAULT 'never'"
        )
    if "last_index_error" not in cols:
        conn.execute("ALTER TABLE projects ADD COLUMN last_index_error TEXT")
    if "cache_meta_json" not in cols:
        conn.execute("ALTER TABLE projects ADD COLUMN cache_meta_json TEXT NOT NULL DEFAULT '{}'")

    conn.execute(
        """
        UPDATE projects
        SET repo_identity = CASE WHEN repo_identity = '' THEN project_id ELSE repo_identity END,
            worktree_id = CASE WHEN worktree_id = '' THEN project_id ELSE worktree_id END
        """
    )

    has_legacy_fts = bool(
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='files_fts'"
        ).fetchone()
    )
    proj_rows = conn.execute("SELECT project_id FROM projects").fetchall()
    for prow in proj_rows:
        pid = str(prow["project_id"])
        table_name = ensure_project_fts_table(conn, pid)
        if has_legacy_fts:
            legacy_rows = conn.execute(
                "SELECT rel_path, language, content FROM files_fts WHERE project_id = ?",
                (pid,),
            ).fetchall()
            if legacy_rows:
                conn.executemany(
                    f'INSERT INTO "{table_name}" (rel_path, language, content) VALUES (?, ?, ?)',
                    [
                        (str(r["rel_path"]), str(r["language"]), str(r["content"]))
                        for r in legacy_rows
                    ],
                )
    if has_legacy_fts:
        conn.execute("DROP TABLE files_fts")


def _migrate_v3(conn: sqlite3.Connection) -> None:
    """Create project- and worktree-scoped task journal, event log, and verification tables."""
    _execute_schema(
        conn,
        """
        CREATE TABLE IF NOT EXISTS tasks (
            task_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            worktree_id TEXT NOT NULL,
            objective TEXT NOT NULL,
            acceptance_criteria_json TEXT NOT NULL DEFAULT '[]',
            next_action TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            owner TEXT,
            version INTEGER NOT NULL DEFAULT 1,
            linked_snapshot_id TEXT,
            linked_refs_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            claimed_at TEXT,
            closed_at TEXT,
            FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_tasks_project_worktree_status
            ON tasks(project_id, worktree_id, status, updated_at);

        CREATE TABLE IF NOT EXISTS task_events (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT NOT NULL UNIQUE,
            task_id TEXT NOT NULL,
            project_id TEXT NOT NULL,
            worktree_id TEXT NOT NULL,
            task_version INTEGER NOT NULL,
            event_kind TEXT NOT NULL,
            actor TEXT NOT NULL,
            summary TEXT NOT NULL,
            rationale TEXT,
            supersedes_event_id TEXT,
            payload_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            FOREIGN KEY (task_id) REFERENCES tasks(task_id) ON DELETE CASCADE,
            FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_task_events_task_seq
            ON task_events(task_id, seq);

        CREATE TABLE IF NOT EXISTS verification_records (
            verification_id TEXT PRIMARY KEY,
            task_id TEXT NOT NULL,
            project_id TEXT NOT NULL,
            worktree_id TEXT NOT NULL,
            command TEXT NOT NULL,
            result TEXT NOT NULL,
            origin TEXT NOT NULL,
            actor TEXT NOT NULL,
            git_head TEXT,
            git_dirty INTEGER NOT NULL DEFAULT 0,
            tested_fingerprint TEXT NOT NULL,
            tested_files_json TEXT NOT NULL DEFAULT '{}',
            evidence_ids_json TEXT NOT NULL DEFAULT '[]',
            note TEXT,
            recorded_at TEXT NOT NULL,
            FOREIGN KEY (task_id) REFERENCES tasks(task_id) ON DELETE CASCADE,
            FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_verifications_task_time
            ON verification_records(task_id, recorded_at);
        """,
    )


def resolve_workspace_home(home: Path | None = None) -> Path:
    """Resolve the central Agent_Orch state directory."""
    if home is not None:
        return home.expanduser().resolve()
    env_home = os.environ.get("AGENT_ORCH_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / ".agent_orch").resolve()


class Database:
    """Embedded SQLite store configured with WAL, per-project FTS5, and strict foreign keys."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def connect(self) -> sqlite3.Connection:
        """Open a configured SQLite connection."""
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute statements in a single atomic transaction."""
        conn = self.connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @contextmanager
    def immediate_transaction(self) -> Iterator[sqlite3.Connection]:
        """Acquire SQLite RESERVED lock immediately (`BEGIN IMMEDIATE`)."""
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            with suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _initialize(self) -> None:
        # Readers (including online backups) must not compete with an existing WAL writer.
        with self.transaction() as conn:
            table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
            ).fetchone()
            if table:
                versions = {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}
                if versions == set(range(1, SCHEMA_VERSION + 1)):
                    return
        # Re-read the ledger under lock in case another process just migrated the database.
        with self.immediate_transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                )
                """
            )
            rows = conn.execute("SELECT version FROM schema_migrations").fetchall()
            applied = {int(row["version"]) for row in rows}
            if any(version > SCHEMA_VERSION for version in applied):
                raise ValueError("Workspace requires a newer Agent Orch version")
            if 1 not in applied:
                _migrate_v1(conn)
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (1, utc_now_iso()),
                )
            if 2 not in applied:
                _migrate_v2(conn)
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (2, utc_now_iso()),
                )
            if 3 not in applied:
                _migrate_v3(conn)
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (3, utc_now_iso()),
                )

            if 4 not in applied:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS memories (
                        memory_id TEXT PRIMARY KEY,
                        project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
                        worktree_id TEXT NOT NULL,
                        layer TEXT NOT NULL,
                        topic TEXT NOT NULL,
                        statement TEXT NOT NULL,
                        rel_path TEXT NOT NULL,
                        line INTEGER NOT NULL CHECK(line > 0),
                        sha256 TEXT NOT NULL,
                        git_head TEXT,
                        created_at TEXT NOT NULL,
                        expires_at TEXT,
                        UNIQUE(project_id, worktree_id, layer, topic, statement,
                               rel_path, line, sha256)
                    )
                """)
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (4, utc_now_iso()),
                )

            if 5 not in applied:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS task_dependencies (
                        task_id TEXT NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
                        prerequisite TEXT NOT NULL REFERENCES tasks(task_id),
                        CHECK(task_id != prerequisite),
                        PRIMARY KEY(task_id, prerequisite)
                    )
                """)
                columns = {row[1] for row in conn.execute("PRAGMA table_info(tasks)")}
                if "role" not in columns:
                    conn.execute("ALTER TABLE tasks ADD COLUMN role TEXT")
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (5, utc_now_iso()),
                )

            if 6 not in applied:
                mem_cols = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
                if "expires_at" not in mem_cols:
                    conn.execute("ALTER TABLE memories ADD COLUMN expires_at TEXT")
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (6, utc_now_iso()),
                )

            if 7 not in applied:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS reasoning_runs (
                        run_id TEXT PRIMARY KEY,
                        project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
                        worktree_id TEXT NOT NULL,
                        task_id TEXT,
                        objective TEXT NOT NULL,
                        phase TEXT NOT NULL,
                        status TEXT NOT NULL,
                        state_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                """)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_reasoning_project "
                    "ON reasoning_runs(project_id, worktree_id, updated_at DESC)"
                )
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (7, utc_now_iso()),
                )

    def schema_version(self) -> int:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations"
            ).fetchone()
            return int(row["v"]) if row else 0

    def check_fts5(self) -> bool:
        """Verify SQLite FTS5 compilation and runtime table creation."""
        try:
            mem = sqlite3.connect(":memory:")
            mem.execute("CREATE VIRTUAL TABLE _probe USING fts5(body, tokenize='unicode61')")
            mem.execute("INSERT INTO _probe(body) VALUES ('agent orch fts5 probe')")
            row = mem.execute("SELECT body FROM _probe WHERE _probe MATCH 'probe'").fetchone()
            mem.close()
            return row is not None
        except sqlite3.Error:
            return False
