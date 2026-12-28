"""Tests for multi-project FTS5 isolation, atomic generations, worktrees, and concurrency."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from agent_orch.adapters.cartograph import CartographAdapter
from agent_orch.indexing.pipeline import IndexingPipeline
from agent_orch.registry.service import ProjectRegistry
from agent_orch.storage.db import Database, fts_table_name
from agent_orch.storage.repository import WorkspaceRepository
from benchmarks.fixtures import build_godot_repair_fixture, build_webapp_fullstack_fixture


def test_fts5_bm25_isolated_across_projects(workspace_home: Path, tmp_path: Path) -> None:
    """Adding noisy docs to Project B must not alter Project A's BM25 scores or ranking."""
    repo_a = tmp_path / "proj_a"
    repo_b = tmp_path / "proj_b"
    repo_a.mkdir()
    repo_b.mkdir()

    (repo_a / "repair_doc.txt").write_text("repair repair", encoding="utf-8")
    (repo_a / "scene_doc.txt").write_text("scene editor", encoding="utf-8")
    for idx in range(8):
        (repo_a / f"other_{idx:02d}.txt").write_text("other item", encoding="utf-8")

    for idx in range(20):
        (repo_b / f"notes_{idx:02d}.txt").write_text("repair notes", encoding="utf-8")

    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    reg = ProjectRegistry(store)
    pipe = IndexingPipeline(store, CartographAdapter(executable="__none__"))

    proj_a = reg.add_project(repo_a, name="proj-a")
    pipe.index_project(proj_a, use_cartograph=False, use_treesitter=False)
    before = store.search_fts(proj_a.project_id, "repair OR scene", limit=10)
    assert [h.rel_path for h in before[:2]] == ["repair_doc.txt", "scene_doc.txt"]
    before_scores = [(h.rel_path, round(h.score, 8)) for h in before]

    # Add and index Project B with 20 documents matching 'repair'
    proj_b = reg.add_project(repo_b, name="proj-b")
    pipe.index_project(proj_b, use_cartograph=False, use_treesitter=False)

    after = store.search_fts(proj_a.project_id, "repair OR scene", limit=10)
    after_scores = [(h.rel_path, round(h.score, 8)) for h in after]
    assert after_scores == before_scores
    assert [h.rel_path for h in after[:2]] == ["repair_doc.txt", "scene_doc.txt"]


def test_schema_v1_to_v2_migration_preserves_records_and_isolates_fts(tmp_path: Path) -> None:
    """Migrating a legacy v1 DB creates per-project FTS5 tables and preserves project records."""
    db_path = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
        INSERT INTO schema_migrations VALUES (1, '2026-01-01T00:00:00Z');
        CREATE TABLE projects (
            project_id TEXT PRIMARY KEY, slug TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
            root_path TEXT NOT NULL UNIQUE, stack_json TEXT NOT NULL, git_branch TEXT,
            git_head TEXT, git_dirty INTEGER NOT NULL DEFAULT 0,
            state_fingerprint TEXT NOT NULL DEFAULT '', last_indexed_at TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE project_state (
            key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE files (
            project_id TEXT NOT NULL, rel_path TEXT NOT NULL, sha256 TEXT NOT NULL,
            size_bytes INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, language TEXT NOT NULL,
            indexer_tier TEXT NOT NULL, line_count INTEGER NOT NULL, indexed_at TEXT NOT NULL,
            PRIMARY KEY (project_id, rel_path)
        );
        CREATE TABLE symbols (
            symbol_id INTEGER PRIMARY KEY AUTOINCREMENT, project_id TEXT NOT NULL,
            rel_path TEXT NOT NULL, name TEXT NOT NULL, qualified_name TEXT NOT NULL,
            kind TEXT NOT NULL, line_start INTEGER NOT NULL, line_end INTEGER NOT NULL,
            signature TEXT NOT NULL DEFAULT '', confidence_kind TEXT NOT NULL,
            provenance TEXT NOT NULL
        );
        CREATE TABLE edges (
            edge_id INTEGER PRIMARY KEY AUTOINCREMENT, project_id TEXT NOT NULL,
            source_symbol TEXT NOT NULL, source_file TEXT, target_symbol TEXT NOT NULL,
            target_file TEXT, kind TEXT NOT NULL, confidence_kind TEXT NOT NULL,
            confidence_score REAL, provenance TEXT NOT NULL, evidence TEXT NOT NULL,
            line INTEGER, calibrated INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE diagnostics (
            diag_id INTEGER PRIMARY KEY AUTOINCREMENT, project_id TEXT NOT NULL,
            provider TEXT NOT NULL, rel_path TEXT NOT NULL, severity TEXT NOT NULL,
            kind TEXT NOT NULL, message TEXT NOT NULL, line INTEGER
        );
        CREATE VIRTUAL TABLE files_fts USING fts5(
            project_id UNINDEXED, rel_path, language UNINDEXED, content, tokenize='unicode61'
        );
        CREATE TABLE context_snapshots (
            snapshot_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, task TEXT NOT NULL,
            token_budget INTEGER NOT NULL, estimated_tokens INTEGER NOT NULL,
            state_fingerprint TEXT NOT NULL, referenced_files_json TEXT NOT NULL,
            package_json TEXT NOT NULL, package_markdown TEXT NOT NULL, created_at TEXT NOT NULL
        );
        """
    )
    pid = "11111111-2222-3333-4444-555555555555"
    conn.execute(
        "INSERT INTO projects VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            pid,
            "legacy-app",
            "Legacy App",
            str(tmp_path),
            '["python"]',
            None,
            None,
            0,
            "fp1",
            None,
            "t1",
            "t1",
        ),
    )
    conn.execute(
        "INSERT INTO files_fts (project_id, rel_path, language, content) VALUES (?,?,?,?)",
        (pid, "main.py", "python", "def legacy_migrated_fn(): pass"),
    )
    conn.commit()
    conn.close()

    migrated_db = Database(db_path)
    assert migrated_db.schema_version() >= 2
    store = WorkspaceRepository(migrated_db)
    proj = store.get_project("legacy-app")
    assert proj is not None
    assert proj.project_id == pid

    hits = store.search_fts(pid, "legacy_migrated_fn")
    assert len(hits) == 1
    assert hits[0].rel_path == "main.py"

    with migrated_db.transaction() as c:
        old_fts = c.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'files_fts'"
        ).fetchone()
        new_fts = c.execute(
            "SELECT 1 FROM sqlite_master WHERE name = ?", (fts_table_name(pid),)
        ).fetchone()
    assert old_fts is None
    assert new_fts is not None


def test_atomic_index_generation_survives_mid_refresh_failure(
    workspace_home: Path, tmp_path: Path
) -> None:
    """Failed refresh must keep last complete generation intact with zero mixed state."""
    repo = tmp_path / "atomic-repo"
    repo.mkdir()
    (repo / "keep.py").write_text("def stable_fn():\n    return 1\n", encoding="utf-8")
    (repo / "edit_me.py").write_text("def old_symbol():\n    return 'v1'\n", encoding="utf-8")
    (repo / "remove_me.py").write_text("def doomed_symbol():\n    return 0\n", encoding="utf-8")

    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    reg = ProjectRegistry(store)
    pipe = IndexingPipeline(store, CartographAdapter(executable="__none__"))

    proj = reg.add_project(repo)
    stats1 = pipe.index_project(proj, use_cartograph=False)
    assert stats1.index_generation == 1

    # Mutate, delete, and rename-add, then fail mid-commit
    (repo / "edit_me.py").write_text("def new_symbol():\n    return 'v2'\n", encoding="utf-8")
    (repo / "remove_me.py").unlink()
    (repo / "renamed_new.py").write_text("def renamed_fn():\n    return 2\n", encoding="utf-8")

    def boom() -> None:
        raise RuntimeError("simulated crash mid-refresh")

    with pytest.raises(RuntimeError, match="simulated crash mid-refresh"):
        pipe.index_project(
            reg.resolve_project(proj.project_id),
            use_cartograph=False,
            before_commit_hook=boom,
        )

    # Generation 1 remains intact (old_symbol/doomed_symbol kept, new_symbol absent)
    after_fail = reg.resolve_project(proj.project_id)
    assert after_fail.index_generation == 1
    assert after_fail.last_index_status == "failed"
    assert "simulated crash" in (after_fail.last_index_error or "")

    assert store.search_symbols(proj.project_id, "old_symbol")
    assert store.search_symbols(proj.project_id, "doomed_symbol")
    assert store.search_symbols(proj.project_id, "new_symbol") == []
    assert store.search_symbols(proj.project_id, "renamed_fn") == []
    assert store.search_fts(proj.project_id, "renamed_fn") == []

    # Clean retry commits generation 2 atomically
    stats2 = pipe.index_project(after_fail, use_cartograph=False)
    assert stats2.index_generation == 2
    assert store.search_symbols(proj.project_id, "new_symbol")
    assert store.search_symbols(proj.project_id, "renamed_fn")
    assert store.search_symbols(proj.project_id, "old_symbol") == []
    assert store.search_symbols(proj.project_id, "doomed_symbol") == []


def test_two_worktrees_same_revision_different_uncommitted_changes(
    workspace_home: Path, tmp_path: Path
) -> None:
    """Two checkouts/worktrees of the same revision stay isolated with distinct worktree_ids."""
    main_wt = build_webapp_fullstack_fixture(tmp_path / "wt1")
    second_wt = tmp_path / "wt2" / "webapp-wt2"
    second_wt.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "-C", str(main_wt), "worktree", "add", "--detach", str(second_wt), "HEAD"],
        capture_output=True,
        check=True,
    )

    # Apply distinct uncommitted edits to each worktree
    (main_wt / "api" / "routes" / "orders.py").write_text(
        (main_wt / "api" / "routes" / "orders.py").read_text(encoding="utf-8")
        + "\ndef wt1_only_helper():\n    return 1\n",
        encoding="utf-8",
    )
    (second_wt / "api" / "routes" / "orders.py").write_text(
        (second_wt / "api" / "routes" / "orders.py").read_text(encoding="utf-8")
        + "\ndef wt2_only_helper():\n    return 2\n",
        encoding="utf-8",
    )

    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    reg = ProjectRegistry(store)
    pipe = IndexingPipeline(store, CartographAdapter(executable="__none__"))

    p1 = reg.add_project(main_wt, name="webapp-wt1")
    p2 = reg.add_project(second_wt, name="webapp-wt2")
    assert p1.project_id != p2.project_id
    assert p1.worktree_id != p2.worktree_id
    assert p1.repo_identity == p2.repo_identity
    assert p1.git_head == p2.git_head

    pipe.index_project(p1, use_cartograph=False)
    pipe.index_project(p2, use_cartograph=False)

    assert pipe.search(p1, "wt1_only_helper")
    assert pipe.search(p1, "wt2_only_helper") == []
    assert pipe.search(p2, "wt2_only_helper")
    assert pipe.search(p2, "wt1_only_helper") == []


def test_concurrent_cli_processes_and_mismatched_project_rejection(
    workspace_home: Path, tmp_path: Path
) -> None:
    """Two interleaved CLI processes with overlapping filenames/symbols stay isolated."""
    repo_alpha = build_webapp_fullstack_fixture(tmp_path / "c1")
    repo_beta = build_godot_repair_fixture(tmp_path / "c2")
    # Add overlapping filename `shared_handler.py` & symbol `Order` in both
    (repo_alpha / "shared_handler.py").write_text(
        "class Order:\n    origin = 'alpha_marker'\n", encoding="utf-8"
    )
    (repo_beta / "shared_handler.py").write_text(
        "class Order:\n    origin = 'beta_marker'\n", encoding="utf-8"
    )

    py = sys.executable
    base_cmd = [py, "-m", "agent_orch", "--home", str(workspace_home)]

    subprocess.run([*base_cmd, "init"], check=True, capture_output=True)
    subprocess.run(
        [*base_cmd, "project", "add", str(repo_alpha), "--name", "alpha"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [*base_cmd, "project", "add", str(repo_beta), "--name", "beta"],
        check=True,
        capture_output=True,
    )

    # Set active project to alpha and verify --project beta never mutates it
    brief_alpha = tmp_path / "alpha_brief.json"
    p_a = subprocess.Popen(
        [*base_cmd, "--project", "alpha", "index", "--no-cartograph"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p_b = subprocess.Popen(
        [*base_cmd, "--project", "beta", "index", "--no-cartograph"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out_a, err_a = p_a.communicate(timeout=30)
    out_b, err_b = p_b.communicate(timeout=30)
    assert p_a.returncode == 0, err_a
    assert p_b.returncode == 0, err_b

    # Interleaved searches with --project selector
    s_alpha = subprocess.run(
        [*base_cmd, "--project", "alpha", "search", "alpha_marker", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    s_beta = subprocess.run(
        [*base_cmd, "--project", "beta", "search", "alpha_marker", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(s_alpha.stdout)["hits"]
    assert json.loads(s_beta.stdout)["hits"] == []

    # Active project must still be alpha!
    st = subprocess.run([*base_cmd, "status", "--json"], capture_output=True, text=True, check=True)
    assert json.loads(st.stdout)["active_project"]["slug"] == "alpha"

    # Export alpha brief and verify beta rejects both verify and expand
    subprocess.run(
        [
            *base_cmd,
            "--project",
            "alpha",
            "context",
            "Inspect shared_handler Order",
            "--budget",
            "2048",
            "--no-cartograph",
            "--out",
            str(brief_alpha),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    brief_data = json.loads(brief_alpha.read_text(encoding="utf-8"))
    ref_id = brief_data["ranked_files"][0]["evidence_id"]

    mismatch_ver = subprocess.run(
        [*base_cmd, "--project", "beta", "context-verify", str(brief_alpha), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert mismatch_ver.returncode == 6
    assert json.loads(mismatch_ver.stdout)["project_match"] is False

    mismatch_exp = subprocess.run(
        [
            *base_cmd,
            "--project",
            "beta",
            "context-expand",
            str(brief_alpha),
            "--ref",
            ref_id,
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert mismatch_exp.returncode == 6
