import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_orch.cli.app import RuntimeServices, app
from agent_orch.memory import Layer, MemoryStore, Procedure


def test_memory_currency_conflict_and_privacy(workspace_home: Path, tmp_path: Path) -> None:
    services = RuntimeServices(workspace_home)
    store = MemoryStore(services.db)
    roots = [tmp_path / name for name in ("one", "two")]
    for root in roots:
        root.mkdir()
        (root / "main.py").write_text("x = 1")
        (root / "other.py").write_text("y = 2")
        (root / ".env").write_text("excluded")
    a, b = [services.registry.add_project(root) for root in roots]
    for layer in Layer:
        first = store.remember(a, layer, "  Entry ", "First", "main.py", 1)
        assert store.remember(a, layer, "entry", "First", "main.py", 1) == first
    assert len(store.recall(a)) == 7
    assert not store.recall(b, history=True)
    for path, line in [(".env", 1), ("../two/main.py", 1), ("main.py", 2)]:
        with pytest.raises(ValueError):
            store.remember(a, Layer.PROJECT, "entry", "Other", path, line)
    conflict = store.remember(a, Layer.PROJECT, "entry", "Second", "other.py", 1)
    assert conflict.status == "conflict"
    assert len(store.recall(a)) == 6
    (roots[0] / "main.py").write_text("x = 3")
    (current,) = store.recall(a)
    assert current.statement == "Second"
    assert sum(m.status == "stale" for m in store.recall(a, history=True)) == 7
    runner = CliRunner()
    flags = ["--home", str(workspace_home), "--project", a.slug, "memory"]
    result = runner.invoke(
        app, [*flags, "add", "session", "build", "Use pytest", "--file", "main.py", "--line", "1"]
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, [*flags, "list"])
    assert len(json.loads(result.stdout)["memories"]) == 2


def test_discovery_skips_credential_alias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent_orch.indexing.discovery import discover_repository_files

    alias = tmp_path / "alias.txt"
    alias.write_text("excluded")
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == alias or original(path))
    assert not discover_repository_files(tmp_path).files


def test_approved_procedure_only(workspace_home: Path, tmp_path: Path) -> None:
    svc = RuntimeServices(workspace_home)
    store = MemoryStore(svc.db)
    for name in ("private", "target"):
        root = tmp_path / name
        root.mkdir()
        (root / f"{name}.py").write_text("pass")
    a, b = [svc.registry.add_project(tmp_path / name) for name in ("private", "target")]
    first = store.remember(
        a, Layer.PROCEDURAL, "private topic", Procedure.RECHECK.value, "private.py", 1
    )
    with pytest.raises(ValueError):
        store.share(a, b, first.memory_id, Procedure.REGRESSION, "target.py", 1)
    assert not store.recall(b)
    shared = store.share(a, b, first.memory_id, Procedure.RECHECK, "target.py", 1)
    assert "private" not in shared.model_dump_json()
    assert store.recall(b) == [shared]
    (tmp_path / "private" / "private.py").unlink()
    with pytest.raises(ValueError):
        store.share(a, b, first.memory_id, Procedure.RECHECK, "target.py", 1)


def test_session_ttl_expiry_semantic_contradiction_and_retrieval_integration(
    workspace_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify TTL expiry, cross-topic contradiction detection, and ranked retrieval integration."""
    from agent_orch import memory as memory_mod

    repo = tmp_path / "checkout"
    repo.mkdir()
    (repo / "orders.py").write_text(
        "def submit_order(total_cents: int) -> bool:\n    return total_cents > 0\n",
        encoding="utf-8",
    )
    (repo / "helper.py").write_text(
        "def format_order_label(sku: str) -> str:\n    return sku.upper()\n",
        encoding="utf-8",
    )

    svc = RuntimeServices(workspace_home)
    store = MemoryStore(svc.db)
    project = svc.registry.add_project(repo)
    svc.pipeline.index_project(project, use_cartograph=False)
    project = svc.registry.resolve_project(project.project_id)

    # 1. Session TTL expiration & renewal
    monkeypatch.setattr(memory_mod, "utc_now_iso", lambda: "2026-01-01T00:00:00Z")
    session_mem = store.remember(
        project,
        Layer.SESSION,
        "temp-note",
        "Inspect helper order formatting",
        "helper.py",
        1,
        ttl_seconds=10,
    )
    assert session_mem.expires_at == "2026-01-01T00:00:10+00:00"
    assert any(m.memory_id == session_mem.memory_id for m in store.recall(project))

    monkeypatch.setattr(memory_mod, "utc_now_iso", lambda: "2026-01-01T00:00:15Z")
    assert all(m.memory_id != session_mem.memory_id for m in store.recall(project))
    hist = store.recall(project, history=True)
    assert any(
        m.memory_id == session_mem.memory_id and m.status == "expired" for m in hist
    )

    # Re-remembering the identical claim without TTL clears expires_at and restores current state
    refreshed = store.remember(
        project,
        Layer.SESSION,
        "temp-note",
        "Inspect helper order formatting",
        "helper.py",
        1,
    )
    assert refreshed.memory_id == session_mem.memory_id
    assert refreshed.expires_at is None
    assert refreshed.status == "current"

    # CLI --ttl smoke test
    cli = CliRunner()
    res = cli.invoke(
        app,
        [
            "--home",
            str(workspace_home),
            "--project",
            project.slug,
            "memory",
            "add",
            "session",
            "short-ttl",
            "Check order helper",
            "--file",
            "helper.py",
            "--line",
            "1",
            "--ttl",
            "60",
        ],
    )
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["memory"]["expires_at"] is not None

    # 2. Cross-topic semantic contradiction detection vs non-conflicting project fact
    proj_fact = store.remember(
        project,
        Layer.PROJECT,
        "invariant",
        "Validate positive totals before persisting orders",
        "orders.py",
        1,
    )
    assert proj_fact.status == "current"

    pkg_boosted, _ = svc.compiler.compile(
        project,
        "Check submit_order positive totals invariant",
        token_budget=4096,
        auto_index=False,
        save_snapshot=False,
    )
    orders_entry = next(rf for rf in pkg_boosted.ranked_files if rf.rel_path == "orders.py")
    assert any(r == "memory:project" for r in orders_entry.dependency_reasons)
    assert any("[memory:project" in c for c in pkg_boosted.constraints)

    # Add opposing polarity claim under a DIFFERENT topic citing helper.py
    store.remember(
        project,
        Layer.PROJECT,
        "policy-a",
        "Allow zero order discounts in helper formatting",
        "helper.py",
        1,
    )
    store.remember(
        project,
        Layer.PROJECT,
        "policy-b",
        "Never allow zero order discounts in helper formatting",
        "helper.py",
        1,
    )
    all_hist = store.recall(project, history=True)
    conflicts = [m for m in all_hist if m.topic in {"policy-a", "policy-b"}]
    assert len(conflicts) == 2
    assert all(m.status == "conflict" for m in conflicts)

    # Conflicting memory warns inside missing_information and is excluded from boosts
    pkg_conflict, _ = svc.compiler.compile(
        project,
        "Review zero order discounts formatting",
        token_budget=4096,
        auto_index=False,
        save_snapshot=False,
    )
    assert any("Conflicting memory claim" in gap for gap in pkg_conflict.missing_information)
    helper_entry = next(
        (rf for rf in pkg_conflict.ranked_files if rf.rel_path == "helper.py"), None
    )
    if helper_entry is not None:
        assert "memory:project" not in helper_entry.dependency_reasons
