from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_orch.cli.app import RuntimeServices, app
from agent_orch.context.compiler import BudgetTooSmallError
from agent_orch.models import TaskEventKind
from agent_orch.tasks.handoff import Audience, Handoff


def test_handoff_rechecks_local_evidence(tmp_path: Path, workspace_home: Path) -> None:
    svc = RuntimeServices(workspace_home)
    root = tmp_path / "project"
    root.mkdir()
    source = root / "main.py"
    source.write_text("pass")
    project = svc.registry.add_project(root)
    svc.pipeline.index_project(project, use_cartograph=False)
    source.write_text("x=2")
    task, _ = svc.tasks.create_task(
        project,
        objective="Review change",
        acceptance_criteria=["Check"],
        next_action="Read the diff",
    )
    flags = ["--home", str(workspace_home), "--project", project.slug]
    runner = CliRunner()
    for target in Audience:
        out = tmp_path / f"{target}.json"
        args = [*flags, "handoff", task.task_id, "--to", target.value, "--out", str(out)]
        exported = runner.invoke(app, args)
        assert exported.exit_code == 0, exported.output
        bundle = Handoff.model_validate_json(out.read_bytes())
        assert exported.stdout.strip() == bundle.render()
        assert bundle.changes_since_index and bundle.changes_since_index[0].path == "main.py"
        verify = [*flags, "resume", "--verify", str(out)]
        resumed = runner.invoke(app, verify)
        assert resumed.exit_code == 0, resumed.output
        assert runner.invoke(app, args).exit_code == 3
        bundle.resume.task.next_action = "forged action"
        original = out.read_bytes()
        out.write_text(bundle.model_dump_json(), encoding="utf-8")
        refused = runner.invoke(app, verify)
        assert refused.exit_code == 3 and "forged" not in refused.output
        out.write_bytes(original)
        source.write_text("x=3")
        assert runner.invoke(app, verify).exit_code == 3
        source.write_text("x=2")


def test_resume_keeps_all_active_failures(tmp_path: Path, workspace_home: Path) -> None:
    svc = RuntimeServices(workspace_home)
    root = tmp_path / "project"
    root.mkdir()
    project = svc.registry.add_project(root)
    task, _ = svc.tasks.create_task(
        project, objective="Review", acceptance_criteria=[], next_action="Check"
    )
    for n in range(10):
        task, _ = svc.tasks.add_note(
            project,
            task.task_id,
            kind=TaskEventKind.FAILED_ATTEMPT,
            text=f"Attempt {n} failed",
            actor="developer",
            expected_version=task.version,
        )
    pkg, _ = svc.tasks.resume_task(
        project, task.task_id, token_budget=8192, tokenizer_spec="estimate"
    )
    assert len(pkg.failed_attempts) == 10
    with pytest.raises(BudgetTooSmallError):
        svc.tasks.resume_task(project, task.task_id, token_budget=256, tokenizer_spec="estimate")
