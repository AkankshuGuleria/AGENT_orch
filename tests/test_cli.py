"""End-to-end CLI tests via Typer CliRunner."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from agent_orch.cli.app import app

runner = CliRunner()


def test_cli_end_to_end_workflow(
    workspace_home: Path, sample_repos: tuple[Path, Path], tmp_path: Path
) -> None:
    repo_a, repo_b = sample_repos
    home_flag = ["--home", str(workspace_home)]

    res_init = runner.invoke(app, [*home_flag, "init", "--json"])
    assert res_init.exit_code == 0, res_init.output
    init_data = json.loads(res_init.stdout)
    assert init_data["fts5_ready"] is True

    res_doc = runner.invoke(app, [*home_flag, "doctor", "--json"])
    assert res_doc.exit_code == 0
    doc_data = json.loads(res_doc.stdout)
    assert doc_data["fts5_available"] is True

    res_add_a = runner.invoke(app, [*home_flag, "project", "add", str(repo_a), "--json"])
    assert res_add_a.exit_code == 0
    res_add_b = runner.invoke(app, [*home_flag, "project", "add", str(repo_b), "--json"])
    assert res_add_b.exit_code == 0

    res_list = runner.invoke(app, [*home_flag, "project", "list", "--json"])
    assert res_list.exit_code == 0
    assert len(json.loads(res_list.stdout)["projects"]) == 2

    res_idx = runner.invoke(app, [*home_flag, "index", "--no-cartograph", "--json"])
    assert res_idx.exit_code == 0
    assert json.loads(res_idx.stdout)["files_added"] == 8

    res_search = runner.invoke(app, [*home_flag, "search", "create_order", "--json"])
    assert res_search.exit_code == 0
    search_data = json.loads(res_search.stdout)
    assert any(h["rel_path"] == "api/routes.py" for h in search_data["hits"])

    out_ctx = tmp_path / "context.json"
    res_ctx = runner.invoke(
        app,
        [
            *home_flag,
            "context",
            "Fix total_cents validation in create_order",
            "--budget",
            "4096",
            "--no-cartograph",
            "--json",
            "--out",
            str(out_ctx),
        ],
    )
    assert res_ctx.exit_code == 0
    ctx_data = json.loads(out_ctx.read_text(encoding="utf-8"))
    assert ctx_data["estimated_tokens"] <= 4096

    # Verify fresh snapshot succeeds (exit 0)
    res_ver_ok = runner.invoke(app, [*home_flag, "context-verify", str(out_ctx), "--json"])
    assert res_ver_ok.exit_code == 0
    assert json.loads(res_ver_ok.stdout)["is_valid"] is True

    # Mutate file -> context-verify exits 7 (stale)
    (repo_a / "api" / "routes.py").write_text("# modified\n", encoding="utf-8")
    res_ver_stale = runner.invoke(app, [*home_flag, "context-verify", str(out_ctx), "--json"])
    assert res_ver_stale.exit_code == 7
    assert json.loads(res_ver_stale.stdout)["is_stale"] is True

    # Switch to Repo B cleanly
    res_use_b = runner.invoke(app, [*home_flag, "project", "use", "telemetry-polyglot", "--json"])
    assert res_use_b.exit_code == 0
    res_status = runner.invoke(app, [*home_flag, "status", "--json"])
    assert res_status.exit_code == 0
    assert json.loads(res_status.stdout)["active_project"]["slug"] == "telemetry-polyglot"
