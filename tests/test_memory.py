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
