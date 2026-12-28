import json
from pathlib import Path

from typer.testing import CliRunner

from agent_orch.cli.app import RuntimeServices, app


def test_observed_checks_are_bound_and_never_execute_source(
    tmp_path: Path, workspace_home: Path
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    source = root / "test.py"
    source.write_text("raise RuntimeError('must never run')")
    (root / "data.json").write_text('{"x":NaN}')
    (root / ".env.sample").write_text("excluded")
    svc = RuntimeServices(workspace_home)
    project = svc.registry.add_project(root)
    task, _ = svc.tasks.create_task(
        project, objective="Review", acceptance_criteria=[], next_action="Check"
    )
    flags = [
        "--home",
        str(workspace_home),
        "--project",
        project.slug,
        "task",
        "check",
        task.task_id,
    ]
    runner = CliRunner()

    def run(check: str, path: str, version: int, code: int) -> dict[str, object]:
        result = runner.invoke(app, [*flags, check, "--file", path, "--version", str(version)])
        assert result.exit_code == code, result.output
        return json.loads(result.stdout)

    assert run("python-syntax", ".env.sample", 1, 3)["error"] == "validation-or-security"
    first = run("python-syntax", "test.py", 1, 0)["verification"]
    assert isinstance(first, dict) and first["origin"] == "observed" and first["result"] == "passed"
    source.write_text("def broken(")
    pkg, _ = svc.tasks.resume_task(project, task.task_id, tokenizer_spec="estimate")
    assert pkg.last_verification and not pkg.last_verification.is_current
    failed = run("python-syntax", "test.py", 2, 1)["verification"]
    assert isinstance(failed, dict) and failed["result"] == "failed"
    assert failed["note"] == "Syntax error on line 1."
    skipped = run("python-syntax", "data.json", 3, 1)["verification"]
    assert isinstance(skipped, dict) and skipped["result"] == "skipped"
    invalid = run("json-syntax", "data.json", 4, 1)["verification"]
    assert isinstance(invalid, dict) and invalid["result"] == "failed"
    (root / "data.json").write_text("{}")
    assert run("json-syntax", "data.json", 5, 0)["version"] == 6
