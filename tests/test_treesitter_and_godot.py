"""Tests for Tree-sitter (GDScript/JS/TS/TSX), `.tscn` reader, fallback, and sanitization."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_orch.adapters.cartograph import CartographAdapter
from agent_orch.indexing.pipeline import IndexingPipeline
from agent_orch.indexing.treesitter_provider import TreeSitterProvider
from agent_orch.models import CartographCapability, ConfidenceKind, ToolAvailability
from agent_orch.registry.service import ProjectRegistry
from agent_orch.storage.db import Database
from agent_orch.storage.repository import WorkspaceRepository
from benchmarks.fixtures import build_godot_repair_fixture, build_polyglot_distractors_fixture


def test_treesitter_gdscript_and_tscn_scene_reader(workspace_home: Path, tmp_path: Path) -> None:
    repo = build_godot_repair_fixture(tmp_path)
    # Add an incomplete GDScript file and a scene pointing outside project root
    (repo / "scripts" / "broken_draft.gd").write_text(
        "class_name BrokenDraft\nextends Node\nfunc incomplete_helper(x: int\n",
        encoding="utf-8",
    )
    (repo / "scenes" / "unsafe.tscn").write_text(
        "[gd_scene load_steps=2 format=3]\n"
        '[ext_resource type="Script" path="res://../../outside.gd" id="1_bad"]\n'
        '[node name="UnsafeNode" type="Node"]\n'
        'script = ExtResource("1_bad")\n',
        encoding="utf-8",
    )

    ts = TreeSitterProvider(enabled=True)
    cap = ts.probe_capabilities()
    assert cap.status == ToolAvailability.AVAILABLE
    assert "gdscript" in cap.supported_languages
    assert {"go", "rust", "java", "c", "cpp", "csharp", "sql"}.issubset(
        set(cap.supported_languages)
    )

    assert not cap.remaining_m19_languages
    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    reg = ProjectRegistry(store)
    pipe = IndexingPipeline(store, CartographAdapter(executable="__none__"), ts)

    proj = reg.add_project(repo)
    stats = pipe.index_project(proj, use_cartograph=False, use_treesitter=True)
    assert stats.tree_sitter_used is True

    # GDScript Tree-sitter captures class, signal, multiline function, and res:// refs
    syms = store.list_symbols(proj.project_id, rel_path="scripts/repair_preview.gd")
    sym_names = {s.name: s for s in syms}
    assert "RepairPreviewController" in sym_names
    assert sym_names["preview_generated"].kind == "signal"
    assert sym_names["build_preview_plan"].line_end > sym_names["build_preview_plan"].line_start

    # Bounded .tscn reader links RepairDialog -> scripts/repair_preview.gd as verified
    edges = store.list_edges(proj.project_id)
    assert any(
        e.kind == "attaches-script"
        and e.source_file == "scenes/repair_dialog.tscn"
        and e.target_file == "scripts/repair_preview.gd"
        and e.confidence_kind == ConfidenceKind.VERIFIED
        for e in edges
    )
    # Unsafe res://../../outside.gd must NOT resolve to an external path
    unsafe_edges = [e for e in edges if e.source_file == "scenes/unsafe.tscn"]
    assert unsafe_edges
    assert unsafe_edges[0].target_file is None
    assert unsafe_edges[0].confidence_kind == ConfidenceKind.UNKNOWN

    # Incomplete GDScript emits diagnostic rather than crashing
    diags = store.list_diagnostics(proj.project_id)
    assert any(d.rel_path == "scripts/broken_draft.gd" for d in diags)


def test_treesitter_jsts_multiline_aliases_duplicates_and_incomplete(
    workspace_home: Path, tmp_path: Path
) -> None:
    repo = build_polyglot_distractors_fixture(tmp_path)
    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    reg = ProjectRegistry(store)
    pipe = IndexingPipeline(store, CartographAdapter(executable="__none__"), TreeSitterProvider())

    proj = reg.add_project(repo)
    pipe.index_project(proj, use_cartograph=False, use_treesitter=True)

    # Multiline arrow/function in ingest.ts + export alias
    ts_syms = store.list_symbols(proj.project_id, rel_path="src/telemetry/ingest.ts")
    ts_by_name = {s.name: s for s in ts_syms}
    assert "computeJitterMs" in ts_by_name
    assert ts_by_name["computeJitterMs"].line_end > ts_by_name["computeJitterMs"].line_start
    assert "processTelemetryEvent" in ts_by_name

    # Duplicate overloaded methods in gateway.js preserved distinctly
    js_syms = store.list_symbols(proj.project_id, rel_path="src/payments/gateway.js")
    charge_syms = [s for s in js_syms if s.name == "charge"]
    assert len(charge_syms) == 2
    assert charge_syms[0].qualified_name != charge_syms[1].qualified_name

    # Incomplete syntax TS file recorded with diagnostic without failing repo index
    diags = store.list_diagnostics(proj.project_id)
    assert any(d.rel_path == "src/telemetry/incomplete_draft.ts" for d in diags)


def test_absent_treesitter_provider_falls_back_cleanly(
    workspace_home: Path, tmp_path: Path
) -> None:
    repo = build_godot_repair_fixture(tmp_path)
    disabled_ts = TreeSitterProvider(enabled=False)
    cap = disabled_ts.probe_capabilities()
    assert cap.status == ToolAvailability.UNAVAILABLE

    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    reg = ProjectRegistry(store)
    pipe = IndexingPipeline(store, CartographAdapter(executable="__none__"), disabled_ts)

    proj = reg.add_project(repo)
    stats = pipe.index_project(proj, use_cartograph=False, use_treesitter=True)
    assert stats.tree_sitter_used is False
    # Fallback GDScript + .tscn reader still extract core symbols and scene attachments
    assert pipe.search(proj, "build_preview_plan")
    assert any(e.kind == "attaches-script" for e in store.list_edges(proj.project_id))


def test_cartograph_sanitizes_output_and_filters_denied_paths(
    workspace_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "cg-sanitize"
    repo.mkdir()
    (repo / ".gitignore").write_text("ignored_secret.py\n", encoding="utf-8")
    (repo / "ignored_secret.py").write_text(
        "API_KEY='sk-1234567890abcdef123456'\n", encoding="utf-8"
    )
    (repo / "app.py").write_text("def ok(): return 1\n", encoding="utf-8")

    adapter = CartographAdapter(executable="fake-cg")
    monkeypatch.setattr(adapter, "resolve_executable", lambda: "fake-cg")
    monkeypatch.setattr(
        adapter,
        "probe_capabilities",
        lambda: CartographCapability(
            status=ToolAvailability.AVAILABLE,
            executable_path="fake-cg",
            version="0.1.0",
            commit="mock-sha",
            supported_languages=["python", "typescript", "tsx"],
        ),
    )
    fake_payload = {
        "schema_version": "1.3",
        "command": "summary",
        "repository": {
            "name": "cg-sanitize",
            "requested": ".",
            "skipped_directories": [],
            "read_build_named_directories": [],
        },
        "summary": {"refused": 1},
        "nodes": [
            {"id": 0, "kind": "function", "name": "ok", "file": "app.py", "line": 1},
            {"id": 1, "kind": "function", "name": "leak", "file": "ignored_secret.py", "line": 1},
            {"id": 2, "kind": "table", "name": "orders"},
        ],
        "edges": [
            {
                "id": 0,
                "source": 0,
                "target": 2,
                "kind": "queries",
                "confidence": 0.8,
                "provenance": "orm-resolution",
                "evidence": "\x1b[31msecret=sk-1234567890abcdef1234567890\x1b[0m at app.py:1",
                "file": "app.py",
                "line": 1,
            },
            {
                "id": 1,
                "source": 0,
                "target": 1,
                "kind": "call",
                "confidence": 0.9,
                "provenance": "static-import-resolution",
                "evidence": "calls denied file",
                "file": "ignored_secret.py",
                "line": 1,
            },
        ],
        "diagnostics": [
            {
                "file": ".env",
                "severity": "warning",
                "kind": "SecretLeak",
                "message": "should be filtered",
            },
        ],
        "errors": [],
    }
    monkeypatch.setattr(adapter, "_run_json", lambda _args: (0, fake_payload, None))

    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    reg = ProjectRegistry(store)
    pipe = IndexingPipeline(store, adapter, TreeSitterProvider(enabled=False))

    proj = reg.add_project(repo)
    pipe.index_project(proj, use_cartograph=True, use_treesitter=False)

    edges = store.list_edges(proj.project_id)
    assert len(edges) == 1
    assert "\x1b" not in edges[0].evidence
    assert "sk-1234567890" not in edges[0].evidence
    assert "[REDACTED_SECRET]" in edges[0].evidence
    assert all(e.target_file != "ignored_secret.py" for e in edges)

    diags = store.list_diagnostics(proj.project_id)
    assert all(d.rel_path != ".env" for d in diags)
    assert any(d.kind == "DeniedPathsFiltered" for d in diags)


def test_polyglot_declarations_and_fallback(workspace_home: Path, tmp_path: Path) -> None:
    root = tmp_path / "sources"
    root.mkdir()
    cases = {
        "go": ("package example\nfunc Compute() {}\n", "Compute"),
        "rs": ("struct Engine {}\nfn drive() {}", "drive"),
        "java": ("class Driver {\nvoid run() {} }", "run"),
        "c": ("/* int fake() {} */\nint *lookup(void) { return 0; }", "lookup"),
        "cpp": ("class Queue { public:\nvoid push() {} };", "push"),
        "cs": ("class Book {\nvoid Read() {} }", "Read"),
        "sql": (
            "-- CREATE TABLE fake\nCREATE TABLE\norders(id INT REFERENCES users(id));",
            "orders",
        ),
    }
    for ext, (source, _) in cases.items():
        (root / f"entry.{ext}").write_text(source, encoding="utf-8")
    store = WorkspaceRepository(Database(workspace_home / "workspace.db"))
    proj = ProjectRegistry(store).add_project(root)
    pipe = IndexingPipeline(store, CartographAdapter(executable="__none__"))
    pipe.index_project(proj, use_cartograph=False)
    for ext, (_, name) in cases.items():
        symbols = store.list_symbols(proj.project_id, rel_path=f"entry.{ext}")
        assert not any(s.name == "fake" for s in symbols)
        (symbol,) = [s for s in symbols if s.name == name]
        assert symbol.line_start == 2
        assert symbol.provenance.startswith("tree-sitter-")
        assert symbol.confidence_kind == ConfidenceKind.VERIFIED
    assert any(
        e.target_symbol == "users" and e.line == 3 for e in store.list_edges(proj.project_id)
    )
    pipe.index_project(proj, use_cartograph=False, use_treesitter=False)
    assert not store.list_symbols(proj.project_id, rel_path="entry.go")
    assert store.search_fts(proj.project_id, "Compute")
