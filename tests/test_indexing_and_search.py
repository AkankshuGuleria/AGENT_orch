"""Tests for repository discovery, incremental indexing, search, and security boundaries."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_orch.adapters.cartograph import CartographAdapter
from agent_orch.indexing.pipeline import IndexingPipeline
from agent_orch.models import ConfidenceKind, ToolAvailability
from agent_orch.registry.service import ProjectRegistry
from agent_orch.security.filters import SecurityBoundaryError
from agent_orch.storage.db import Database
from agent_orch.storage.repository import WorkspaceRepository


def test_incremental_indexing_secret_exclusion_and_cross_project_isolation(
    workspace_home: Path, sample_repos: tuple[Path, Path]
) -> None:
    repo_a, repo_b = sample_repos
    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    registry = ProjectRegistry(store)
    pipeline = IndexingPipeline(store, CartographAdapter(executable="__missing_cartograph__"))

    proj_a = registry.add_project(repo_a)
    proj_b = registry.add_project(repo_b)

    stats_a1 = pipeline.index_project(proj_a, use_cartograph=False)
    assert stats_a1.files_added == 8
    assert stats_a1.files_skipped_secret >= 3  # .env, .env.example and server.key excluded
    assert stats_a1.symbols_indexed >= 8
    assert stats_a1.cartograph_status == ToolAvailability.UNAVAILABLE

    # Secret files must never enter files or files_fts
    indexed_paths_a = {f.rel_path for f in store.list_files(proj_a.project_id)}
    assert ".env" not in indexed_paths_a
    assert "server.key" not in indexed_paths_a
    assert ".env.example" not in indexed_paths_a
    assert not pipeline.search(proj_a, "sk-live-secret1234567890abcdef")

    # Second run with no changes does zero reparsing
    proj_a_refreshed = registry.resolve_project(proj_a.project_id)
    stats_a2 = pipeline.index_project(proj_a_refreshed, use_cartograph=False)
    assert stats_a2.files_added == 0
    assert stats_a2.files_updated == 0
    assert stats_a2.files_unchanged == 8
    assert stats_a2.state_fingerprint == stats_a1.state_fingerprint

    # Index Repo B (JS Express + Go + GDScript)
    stats_b = pipeline.index_project(proj_b, use_cartograph=False)
    assert stats_b.files_added == 5

    # Project A searches never leak Project B symbols and vice versa
    hits_a_on_b = pipeline.search(proj_b, "create_order")
    assert hits_a_on_b == []
    hits_b_on_a = pipeline.search(proj_a, "ParseFrame")
    assert hits_b_on_a == []

    # Tier 2 JS structural & Tier 3 Go/GDScript FTS5 search work on Repo B
    js_hits = pipeline.search(proj_b, "validatePacket")
    assert any(h.rel_path == "server/app.js" and h.hit_type == "symbol" for h in js_hits)
    go_hits = pipeline.search(proj_b, "ParseFrame")
    assert any(h.rel_path == "ingest/worker.go" for h in go_hits)
    gd_hits = pipeline.search(proj_b, "_on_packet_received")
    assert any(h.rel_path == "client/player_hud.gd" for h in gd_hits)

    # Incremental update & deletion
    (repo_a / "api" / "routes.py").write_text(
        (repo_a / "api" / "routes.py").read_text(encoding="utf-8")
        + "\ndef healthcheck():\n    return {'ok': True}\n",
        encoding="utf-8",
    )
    (repo_a / "db" / "schema.sql").unlink()

    stats_a3 = pipeline.index_project(
        registry.resolve_project(proj_a.project_id), use_cartograph=False
    )
    assert stats_a3.files_updated == 1
    assert stats_a3.files_removed == 1
    assert stats_a3.state_fingerprint != stats_a1.state_fingerprint
    assert any(h.symbol_name == "healthcheck" for h in pipeline.search(proj_a, "healthcheck"))
    assert "db/schema.sql" not in {f.rel_path for f in store.list_files(proj_a.project_id)}


def test_inspect_file_enforces_path_confinement_and_secret_blocks(
    workspace_home: Path, sample_repos: tuple[Path, Path], tmp_path: Path
) -> None:
    repo_a, _ = sample_repos
    outside_secret = tmp_path / "outside.txt"
    outside_secret.write_text("TOP SECRET OUTSIDE", encoding="utf-8")

    db = Database(workspace_home / "workspace.db")
    registry = ProjectRegistry(WorkspaceRepository(db))
    pipeline = IndexingPipeline(WorkspaceRepository(db))
    proj_a = registry.add_project(repo_a)
    pipeline.index_project(proj_a, use_cartograph=False)

    with pytest.raises(SecurityBoundaryError):
        pipeline.inspect_file(proj_a, "../outside.txt")
    with pytest.raises(SecurityBoundaryError):
        pipeline.inspect_file(proj_a, ".env")
    with pytest.raises(SecurityBoundaryError):
        pipeline.inspect_file(proj_a, "server.key")

    ok = pipeline.inspect_file(proj_a, "api/routes.py", start_line=1, end_line=15)
    assert "create_order" in ok["content"]
    assert ok["symbols"]
    assert any(s["confidence_kind"] == ConfidenceKind.VERIFIED.value for s in ok["symbols"])


def test_nested_ignore_negation_and_secret_precedence(tmp_path: Path) -> None:
    from agent_orch.indexing.discovery import discover_repository_files

    child = tmp_path / "src"
    child.mkdir()
    (tmp_path / ".gitignore").write_text("*.tmp")
    (child / ".gitignore").write_text("!keep.tmp\nlocal.txt\n!.env.example")
    for name in ("keep.tmp", "ignored.tmp", "local.txt", ".env.example"):
        (child / name).write_text("data")
    assert {f.rel_path for f in discover_repository_files(tmp_path).files} == {
        ".gitignore",
        "src/.gitignore",
        "src/keep.tmp",
    }
