"""Tests for M5.1-M5.4 DAG scheduling, deadlocks, file locks, and worktree integration gates."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from agent_orch.adapters.cartograph import CartographAdapter
from agent_orch.cli.app import RuntimeServices, app
from agent_orch.models import TaskRole, TaskStatus
from agent_orch.orchestration.scheduler import TaskOrchestrator

runner = CliRunner()


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "app.py").write_text("def add(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    (repo / "other.py").write_text("def sub(x: int) -> int:\n    return x - 1\n", encoding="utf-8")
    for args in (
        ["init"],
        ["config", "user.email", "test@agent-orch.local"],
        ["config", "user.name", "Agent Orch Test"],
        ["add", "."],
        ["commit", "-m", "initial"],
    ):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_m5_dispatch_file_conflicts_deadlocks_and_duplicates(
    workspace_home: Path, tmp_path: Path
) -> None:
    """Verify DAG role dispatch, file lock collision avoidance, duplicates, and deadlocks."""
    repo = tmp_path / "orch-repo"
    _init_git_repo(repo)
    svc = RuntimeServices(workspace_home)
    proj = svc.registry.add_project(repo, name="orch")
    svc.pipeline.index_project(proj, use_cartograph=False)
    proj = svc.registry.resolve_project(proj.project_id)
    orch = TaskOrchestrator(svc.tasks, CartographAdapter(executable="__none__"))

    # Create t1 holding app.py, t2 also touching app.py (conflict), t3 touching other.py (disjoint)
    t1, _ = svc.tasks.create_task(
        proj,
        objective="Update add logic",
        acceptance_criteria=[],
        next_action="Edit app.py",
        role=TaskRole.DEVELOPER,
    )
    t1, _ = svc.tasks.attach_evidence(
        proj, t1.task_id, actor="lead", expected_version=1, rel_paths=["app.py"]
    )
    t2, _ = svc.tasks.create_task(
        proj,
        objective="Refactor add signature",
        acceptance_criteria=[],
        next_action="Edit app.py",
        role=TaskRole.DEVELOPER,
    )
    t2, _ = svc.tasks.attach_evidence(
        proj, t2.task_id, actor="lead", expected_version=1, rel_paths=["app.py"]
    )
    t3, _ = svc.tasks.create_task(
        proj,
        objective="Update add logic",  # intentional duplicate objective to test detection
        acceptance_criteria=[],
        next_action="Edit other.py",
        role=TaskRole.REVIEWER,
    )
    t3, _ = svc.tasks.attach_evidence(
        proj, t3.task_id, actor="lead", expected_version=1, rel_paths=["other.py"]
    )

    # Dispatch up to 3 tasks: t1 claims app.py -> t2 skipped for file conflict -> t3 claims other.py
    plan = orch.dispatch_ready(proj, actor="worker-1", limit=3, lease_seconds=120)
    assert [t.task_id for t in plan.dispatched] == [t1.task_id, t3.task_id]
    assert plan.skipped_file_conflict == {t2.task_id: ["app.py"]}
    assert any(set(grp) == {t1.task_id, t3.task_id} for grp in plan.duplicate_objectives)

    # Create child blocked on t3 -> cancel t3 -> deadlock detector flags child cleanly
    child, _ = svc.tasks.create_task(
        proj,
        objective="Sign off other module",
        acceptance_criteria=[],
        next_action="Approve",
        after=[t3.task_id],
    )
    # Release or cancel t3 directly via orchestrator.cancel_task (with current version of t3)
    t3_now = svc.repo.get_task(t3.task_id, project_id=proj.project_id, worktree_id=proj.worktree_id)
    orch.cancel_task(
        proj, t3.task_id, actor="worker-1", expected_version=t3_now.version, reason="Superseded"
    )

    # Inject a synthetic dependency cycle in SQLite to verify cycle DFS too
    cyc_a, _ = svc.tasks.create_task(
        proj, objective="Cycle A", acceptance_criteria=[], next_action="a"
    )
    cyc_b, _ = svc.tasks.create_task(
        proj, objective="Cycle B", acceptance_criteria=[], next_action="b", after=[cyc_a.task_id]
    )
    with svc.db.immediate_transaction() as conn:
        conn.execute("INSERT INTO task_dependencies VALUES (?, ?)", (cyc_a.task_id, cyc_b.task_id))

    deadlocks = orch.detect_deadlocks(proj)
    assert child.task_id in deadlocks.blocked_on_cancelled
    assert deadlocks.blocked_on_cancelled[child.task_id] == [t3.task_id]
    assert cyc_a.task_id in deadlocks.deadlocked_task_ids
    assert cyc_b.task_id in deadlocks.deadlocked_task_ids

    # CLI deadlocks + dispatch --dry-run + heartbeat check
    cli_dead = runner.invoke(
        app, ["--home", str(workspace_home), "task", "deadlocks", "--project", "orch", "--json"]
    )
    assert cli_dead.exit_code == 0, cli_dead.output
    assert child.task_id in json.loads(cli_dead.stdout)["deadlocked_task_ids"]

    t1_now = svc.repo.get_task(t1.task_id, project_id=proj.project_id, worktree_id=proj.worktree_id)
    cli_hb = runner.invoke(
        app,
        [
            "--home",
            str(workspace_home),
            "task",
            "heartbeat",
            t1.task_id,
            "--project",
            "orch",
            "--actor",
            "worker-1",
            "--expected-version",
            str(t1_now.version),
            "--lease-seconds",
            "200",
            "--json",
        ],
    )
    assert cli_hb.exit_code == 0, cli_hb.output
    assert json.loads(cli_hb.stdout)["task"]["status"] == TaskStatus.IN_PROGRESS.value


def test_m5_worktree_integration_gate_protects_dirty_user_work_and_requires_verification(
    workspace_home: Path, tmp_path: Path
) -> None:
    """Gate rejects dirty target user worktrees and failing syntax; approves verified clean."""
    main_repo = tmp_path / "main-wt"
    _init_git_repo(main_repo)

    res_init = runner.invoke(
        app, ["--home", str(workspace_home), "project", "add", str(main_repo), "--name", "main-wt"]
    )
    assert res_init.exit_code == 0, res_init.output

    wt_dest = tmp_path / "feature-wt"
    res_wt = runner.invoke(
        app,
        [
            "--home",
            str(workspace_home),
            "--project",
            "main-wt",
            "worktree",
            "create",
            str(wt_dest),
            "--branch",
            "feat/check",
        ],
    )
    assert res_wt.exit_code == 0, res_wt.output
    cand_slug = json.loads(res_wt.stdout)["project"]

    # 1. Introduce syntax error in candidate -> gate blocks (exit 4)
    (wt_dest / "app.py").write_text("def broken(:\n", encoding="utf-8")
    gate_fail = runner.invoke(
        app,
        [
            "--home",
            str(workspace_home),
            "--project",
            "main-wt",
            "worktree",
            "gate",
            cand_slug,
            "--no-cartograph",
        ],
    )
    assert gate_fail.exit_code == 4
    fail_payload = json.loads(gate_fail.stdout)
    assert fail_payload["approved_for_integration"] is False
    assert fail_payload["candidate_verification_passed"] is False
    assert "app.py" in fail_payload["failed_files"]

    # 2. Fix candidate syntax, but dirty user working tree in main -> gate still blocks!
    (wt_dest / "app.py").write_text("def add(x: int) -> int:\n    return x + 2\n", encoding="utf-8")
    (main_repo / "other.py").write_text("# uncommitted user work\n", encoding="utf-8")
    gate_dirty = runner.invoke(
        app,
        [
            "--home",
            str(workspace_home),
            "--project",
            "main-wt",
            "worktree",
            "gate",
            cand_slug,
            "--no-cartograph",
        ],
    )
    assert gate_dirty.exit_code == 4
    dirty_payload = json.loads(gate_dirty.stdout)
    assert dirty_payload["approved_for_integration"] is False
    assert dirty_payload["source_dirty"] is True

    # 3. Clean user working tree -> gate passes (exit 0) cleanly!
    (main_repo / "other.py").write_text(
        "def sub(x: int) -> int:\n    return x - 1\n", encoding="utf-8"
    )
    gate_ok = runner.invoke(
        app,
        [
            "--home",
            str(workspace_home),
            "--project",
            "main-wt",
            "worktree",
            "gate",
            cand_slug,
            "--no-cartograph",
        ],
    )
    assert gate_ok.exit_code == 0, gate_ok.output
    ok_payload = json.loads(gate_ok.stdout)
    assert ok_payload["approved_for_integration"] is True
    assert ok_payload["candidate_verification_passed"] is True
    assert ok_payload["overlapping_paths"] == []

    # 4. When both clean worktrees edit app.py, overlap is surfaced while gate stays non-destructive
    (main_repo / "app.py").write_text(
        "def add(x: int) -> int:\n    return x + 10\n", encoding="utf-8"
    )
    subprocess.run(["git", "-C", str(main_repo), "add", "app.py"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(main_repo), "commit", "-m", "main edit"],
        check=True,
        capture_output=True,
    )
    gate_overlap = runner.invoke(
        app,
        [
            "--home",
            str(workspace_home),
            "--project",
            "main-wt",
            "worktree",
            "gate",
            cand_slug,
            "--no-cartograph",
        ],
    )
    assert gate_overlap.exit_code == 0, gate_overlap.output
    ov_payload = json.loads(gate_overlap.stdout)
    assert ov_payload["approved_for_integration"] is True
    assert ov_payload["overlapping_paths"] == ["app.py"]
