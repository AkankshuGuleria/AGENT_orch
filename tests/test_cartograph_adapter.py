"""Tests for the versioned Cartograph adapter and graceful fallback behavior."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from agent_orch.adapters.cartograph import CartographAdapter
from agent_orch.indexing.pipeline import IndexingPipeline
from agent_orch.models import ToolAvailability
from agent_orch.registry.service import ProjectRegistry
from agent_orch.storage.db import Database
from agent_orch.storage.repository import WorkspaceRepository


def test_cartograph_graceful_fallback_when_unavailable(
    workspace_home: Path, sample_repos: tuple[Path, Path]
) -> None:
    repo_a, _ = sample_repos
    adapter = CartographAdapter(executable="nonexistent-cartograph-binary-xyz")
    cap = adapter.probe_capabilities()
    assert cap.status == ToolAvailability.UNAVAILABLE
    assert cap.reason is not None

    analysis = adapter.analyze_repository("proj-x", repo_a)
    assert analysis.available is False
    assert analysis.ok is False

    trace = adapter.trace_symbol(repo_a, "placeOrder")
    assert trace["ok"] is False

    # IndexingPipeline still succeeds cleanly with fallback local AST/structural parsers
    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    registry = ProjectRegistry(store)
    pipeline = IndexingPipeline(store, adapter)
    proj = registry.add_project(repo_a)
    stats = pipeline.index_project(proj, use_cartograph=True)
    assert stats.cartograph_used is False
    assert stats.cartograph_status == ToolAvailability.UNAVAILABLE
    assert stats.symbols_indexed >= 8


def test_cartograph_live_integration_when_installed(
    workspace_home: Path, sample_repos: tuple[Path, Path]
) -> None:
    if shutil.which("cartograph") is None:
        pytest.skip("cartograph binary not installed in PATH")

    repo_a, repo_b = sample_repos
    adapter = CartographAdapter()
    cap = adapter.probe_capabilities()
    assert cap.status == ToolAvailability.AVAILABLE
    assert cap.version is not None
    assert "typescript" in cap.supported_languages
    assert "python" in cap.supported_languages

    # Cross-stack resolution on Repo Alpha (TS fetch -> FastAPI route -> Order -> orders table)
    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    registry = ProjectRegistry(store)
    pipeline = IndexingPipeline(store, adapter)

    proj_a = registry.add_project(repo_a)
    stats_a = pipeline.index_project(proj_a, use_cartograph=True)
    assert stats_a.cartograph_used is True
    edges = store.list_edges(proj_a.project_id)
    assert any(e.kind == "http-call" and e.provenance.startswith("cartograph:") for e in edges)
    assert any(e.kind == "orm-access" and e.target_symbol == "Order" for e in edges)
    assert any(e.kind == "queries" and e.target_symbol == "orders" for e in edges)
    assert all(e.calibrated is False for e in edges)

    trace_res = pipeline.trace_symbol(proj_a, "placeOrder", use_cartograph=True)
    assert trace_res["provider"] == "cartograph"
    assert trace_res["result"]["reaches_table"] is True

    blast_res = pipeline.impact_symbol(proj_a, "orders", use_cartograph=True)
    assert blast_res["provider"] == "cartograph"
    reached_names = {entry["node"]["name"] for entry in blast_res["result"]["reached"]}
    assert {"Order", "create_order", "placeOrder"}.issubset(reached_names)

    # Repo Beta contains only JS/Go/GDScript (no TS/Py): Cartograph gracefully skipped
    proj_b = registry.add_project(repo_b)
    stats_b = pipeline.index_project(proj_b, use_cartograph=True)
    assert stats_b.cartograph_used is False
    assert stats_b.symbols_indexed >= 3


def test_cartograph_adapter_refuses_unknown_schema_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = CartographAdapter(executable="fake-cartograph")
    monkeypatch.setattr(adapter, "resolve_executable", lambda: "fake-cartograph")
    monkeypatch.setattr(
        adapter,
        "_run_json",
        lambda _args: (0, {"schema_version": "9.9", "command": "summary"}, None),
    )
    res = adapter.analyze_repository("proj-1", tmp_path)
    assert res.ok is False
    assert "9.9" in (res.fallback_reason or "")
