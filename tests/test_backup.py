from pathlib import Path

from typer.testing import CliRunner

from agent_orch.cli.app import RuntimeServices, app
from agent_orch.memory import Layer, MemoryStore


def test_backup_restore_and_journal_integrity(tmp_path: Path, workspace_home: Path) -> None:
    repo = tmp_path / "project"
    repo.mkdir()
    (repo / "main.py").write_text("def greet(): pass")
    svc = RuntimeServices(workspace_home)
    project = svc.registry.add_project(repo)
    svc.pipeline.index_project(project, use_cartograph=False)
    task, _ = svc.tasks.create_task(
        project, objective="Review", acceptance_criteria=[], next_action="Read"
    )
    item = MemoryStore(svc.db).remember(project, Layer.PROJECT, "start", "Read main", "main.py", 1)
    runner = CliRunner()
    out = tmp_path / "snapshot.db"
    backup = ["--home", str(workspace_home), "backup", "--out", str(out)]
    home = tmp_path / "restored"
    restore = ["--home", str(home), "restore", str(out)]
    with svc.db.transaction() as conn:
        conn.execute("BEGIN")
        conn.execute("UPDATE tasks SET version=5")
        result = runner.invoke(app, backup)
        assert result.exit_code == 0, result.output
        conn.rollback()
    assert runner.invoke(app, backup).exit_code == 3
    result = runner.invoke(app, restore)
    assert result.exit_code == 0, result.output
    assert runner.invoke(app, restore).exit_code == 3
    restored = RuntimeServices(home)
    assert restored.tasks.get_task(project, task.task_id) == task
    assert MemoryStore(restored.db).recall(project) == [item]
    assert restored.repo.search_fts(project.project_id, "greet")
    args = ["--home", str(home), "audit"]
    assert runner.invoke(app, args).exit_code == 0
    with restored.db.transaction() as conn:
        conn.execute("UPDATE task_events SET task_version=99")
    assert runner.invoke(app, args).exit_code == 3
    bad = tmp_path / "bad.db"
    assert runner.invoke(app, ["--home", str(home), "backup", "--out", str(bad)]).exit_code == 3
    assert not bad.exists()
