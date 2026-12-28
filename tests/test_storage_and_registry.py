"""Tests for SQLite WAL/FTS5 storage, multi-project isolation, and registry switching."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_orch.registry.service import ProjectRegistry
from agent_orch.storage.db import Database
from agent_orch.storage.repository import WorkspaceRepository


def test_database_initializes_wal_and_fts5(workspace_home: Path) -> None:
    db = Database(workspace_home / "workspace.db")
    assert db.check_fts5() is True
    with db.transaction() as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    assert str(mode).lower() == "wal"
    assert int(fk) == 1


def test_multi_project_registration_switching_and_isolation(
    workspace_home: Path, sample_repos: tuple[Path, Path]
) -> None:
    repo_a, repo_b = sample_repos
    db = Database(workspace_home / "workspace.db")
    repo = WorkspaceRepository(db)
    registry = ProjectRegistry(repo)

    proj_a = registry.add_project(repo_a)
    proj_b = registry.add_project(repo_b)

    assert proj_a.project_id != proj_b.project_id
    assert proj_a.slug == "shop-fullstack"
    assert proj_b.slug == "telemetry-polyglot"
    assert "python" in proj_a.stack
    assert "javascript/node" in proj_b.stack
    assert proj_a.git_branch is not None
    assert proj_a.git_head is not None

    # First registered project becomes active automatically
    assert registry.resolve_project().project_id == proj_a.project_id

    # Re-adding same path preserves immutable project_id
    proj_a_again = registry.add_project(repo_a)
    assert proj_a_again.project_id == proj_a.project_id

    # Switching updates active project cleanly
    registry.use_project(proj_b.slug)
    assert registry.resolve_project().project_id == proj_b.project_id

    projects, active_id = registry.list_projects()
    assert len(projects) == 2
    assert active_id == proj_b.project_id


def test_register_missing_directory_fails(workspace_home: Path, tmp_path: Path) -> None:
    db = Database(workspace_home / "workspace.db")
    registry = ProjectRegistry(WorkspaceRepository(db))
    with pytest.raises(FileNotFoundError):
        registry.add_project(tmp_path / "does-not-exist")


def test_git_status_preserves_first_unstaged_path_and_rename(tmp_path: Path) -> None:
    import subprocess

    from agent_orch.registry.service import detect_git_state

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    path = tmp_path / "a file.py"
    path.write_text("original")
    git("add", ".")
    git("-c", "user.name=Tester", "-c", "user.email=test@example.invalid", "commit", "-m", "seed")
    path.write_text("modified")
    assert detect_git_state(tmp_path).changed_files == ["a file.py"]
    git("mv", "a file.py", "new name.py")
    assert detect_git_state(tmp_path).changed_files == ["new name.py"]


def test_schema_failure_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite3
    from contextlib import closing

    from agent_orch.storage import db as storage

    db_path = tmp_path / "atomic.db"

    def fail(conn: sqlite3.Connection) -> None:
        raise RuntimeError("injected migration failure")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_migrate_v3", fail)
        with pytest.raises(RuntimeError, match="injected"):
            Database(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        assert not conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    assert Database(db_path).schema_version() == storage.SCHEMA_VERSION


def test_commit_only_change_invalidates_context(workspace_home: Path, tmp_path: Path) -> None:
    import subprocess

    from agent_orch.cli.app import RuntimeServices

    root = tmp_path / "git"
    root.mkdir()
    subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)

    def commit() -> None:
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Tester",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "--allow-empty",
                "-m",
                "revision",
            ],
            cwd=root,
            check=True,
            capture_output=True,
        )

    commit()
    svc = RuntimeServices(workspace_home)
    project = svc.registry.add_project(root)
    pkg, _ = svc.compiler.compile(
        project, "Inspect", use_cartograph=False, tokenizer_spec="estimate"
    )
    assert svc.compiler.verify_package(pkg, project).is_valid
    commit()
    result = svc.compiler.verify_package(pkg, project)
    assert result.is_stale and "HEAD" in result.message
