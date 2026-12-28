"""Local SQLite backups and integrity checks without replacing existing state."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path

from agent_orch.storage.db import SCHEMA_VERSION


def audit(conn: sqlite3.Connection) -> int:
    """Check database consistency and journal continuity, without claiming authenticity."""
    if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        raise ValueError("SQLite integrity check failed")
    if conn.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Broken database references")
    if conn.execute("SELECT max(version) FROM schema_migrations").fetchone()[0] != SCHEMA_VERSION:
        raise ValueError("Workspace schema mismatch")
    broken = conn.execute("""
        WITH history AS (
            SELECT task_id, project_id, worktree_id, task_version,
                   row_number() OVER(PARTITION BY task_id ORDER BY seq) AS expected
            FROM task_events
        )
        SELECT t.task_id FROM tasks t LEFT JOIN history h USING(task_id)
        GROUP BY t.task_id
        HAVING count(h.task_version) != t.version
            OR max(h.task_version != h.expected OR h.worktree_id != t.worktree_id
                   OR h.project_id != t.project_id)
        LIMIT 1
    """).fetchone()
    if broken:
        raise ValueError("Journal sequence or checkout mismatch")
    return int(conn.execute("SELECT count(*) FROM tasks").fetchone()[0])


def copy_workspace(source: Path, destination: Path) -> int:
    """Snapshot committed WAL data with SQLite's backup API. Require a fresh destination."""
    if not source.is_file():
        raise FileNotFoundError("Workspace database unavailable")
    if destination.suffix.lower() != ".db":
        raise ValueError("Use a .db destination for the private workspace backup")
    for suffix in ("-wal", "-shm", "-journal"):
        if os.path.lexists(str(destination) + suffix):
            raise FileExistsError("Destination has existing SQLite state")
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)
    try:
        uri = source.resolve().as_uri() + "?mode=ro"
        with (
            closing(sqlite3.connect(uri, uri=True)) as src,
            closing(sqlite3.connect(destination)) as dst,
        ):
            src.backup(dst)
            dst.execute("PRAGMA journal_mode=DELETE")
            dst.execute("PRAGMA trusted_schema=OFF")
            return audit(dst)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
