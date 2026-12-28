import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_orch.cli.app import RuntimeServices, app
from agent_orch.models import TaskConflictError, TaskRole, TaskStatus
from agent_orch.security.filters import ProjectMismatchError


def test_prerequisites_are_durable_and_enforced_on_write(
    workspace_home: Path, tmp_path: Path
) -> None:
    svc = RuntimeServices(workspace_home)
    roots = [tmp_path / r for r in ("api", "docs")]
    for root in roots:
        root.mkdir()
    project, other = [svc.registry.add_project(root) for root in roots]
    parent, _ = svc.tasks.create_task(
        project, objective="Implement", acceptance_criteria=[], next_action="Code"
    )
    with pytest.raises(ProjectMismatchError):
        svc.tasks.create_task(
            other,
            objective="Review",
            acceptance_criteria=[],
            next_action="Check",
            after=[parent.task_id],
        )
    assert not svc.repo.ready_tasks(other)
    runner = CliRunner()
    flags = ["--home", str(workspace_home), "--project", project.slug, "task"]
    result = runner.invoke(
        app, [*flags, "create", "Review", "--role", "reviewer", "--after", parent.task_id, "--json"]
    )
    assert result.exit_code == 0, result.output
    child = json.loads(result.stdout)["task"]["task_id"]
    assert svc.repo.ready_tasks(project) == [parent]
    with pytest.raises(TaskConflictError):
        svc.tasks.claim_task(project, child, actor="review", expected_version=1)
    with pytest.raises(TaskConflictError):
        svc.tasks.update_task(
            project, child, actor="review", expected_version=1, status=TaskStatus.COMPLETED
        )
    pkg, _ = svc.tasks.resume_task(project, child, tokenizer_spec="estimate")
    assert any(parent.task_id in w for w in pkg.stale_warnings)
    svc.tasks.update_task(
        project, parent.task_id, actor="dev", expected_version=1, status=TaskStatus.COMPLETED
    )
    result = runner.invoke(app, [*flags, "ready", "--role", "reviewer"])
    assert json.loads(result.stdout)["tasks"][0]["task_id"] == child
    assert not svc.repo.ready_tasks(project, TaskRole.DEVELOPER)
    svc.tasks.claim_task(project, child, actor="review", expected_version=1)
    assert not svc.repo.ready_tasks(project)


def test_lease_renew_expire_recover(
    workspace_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent_orch.models import OwnershipConflictError, StaleVersionError
    from agent_orch.storage import repository

    root = tmp_path / "lease"
    root.mkdir()
    svc = RuntimeServices(workspace_home)
    p = svc.registry.add_project(root)
    t, _ = svc.tasks.create_task(
        p, objective="Review", acceptance_criteria=[], next_action="Inspect"
    )
    monkeypatch.setattr(repository, "utc_now_iso", lambda: "2026-01-01T00:00:00Z")
    claimed, ev = svc.tasks.claim_task(
        p, t.task_id, actor="owner", expected_version=1, lease_seconds=5
    )
    assert ev.payload["expires_at"] == "2026-01-01T00:00:05+00:00"
    with pytest.raises(OwnershipConflictError):
        svc.tasks.heartbeat(p, t.task_id, actor="other", expected_version=2, lease_seconds=60)
    renewed, _ = svc.tasks.heartbeat(
        p, t.task_id, actor="owner", expected_version=2, lease_seconds=10
    )
    assert renewed.version == claimed.version + 1
    monkeypatch.setattr(repository, "utc_now_iso", lambda: "2026-01-01T00:00:10Z")
    with pytest.raises(OwnershipConflictError):
        svc.tasks.heartbeat(p, t.task_id, actor="owner", expected_version=3, lease_seconds=60)
    with pytest.raises(OwnershipConflictError):
        svc.tasks.update_task(
            p, t.task_id, actor="owner", expected_version=3, status=TaskStatus.COMPLETED
        )
    with pytest.raises(OwnershipConflictError):
        svc.tasks.record_verification(
            p, t.task_id, actor="owner", expected_version=3, command="test", result="passed"
        )
    recovered, _ = svc.tasks.recover_claim(
        p, t.task_id, actor="replacement", reason="Expired", expected_version=3, claim=True
    )
    assert recovered.owner == "replacement"
    with pytest.raises(StaleVersionError):
        svc.tasks.heartbeat(p, t.task_id, actor="owner", expected_version=3, lease_seconds=60)
    svc.tasks.heartbeat(p, t.task_id, actor="replacement", expected_version=4, lease_seconds=60)
