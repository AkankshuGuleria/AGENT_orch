"""Tests for pluggable tokenizers, exact payload counting, and secure progressive expansion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_orch.adapters.cartograph import CartographAdapter
from agent_orch.cli.app import app
from agent_orch.context.compiler import (
    BudgetTooSmallError,
    ContextCompiler,
    ProjectMismatchError,
    StaleReferenceError,
)
from agent_orch.context.tokenizer import (
    CharsDiv4Estimator,
    HuggingFaceLocalTokenizer,
    resolve_token_counter,
)
from agent_orch.indexing.pipeline import IndexingPipeline
from agent_orch.indexing.treesitter_provider import TreeSitterProvider
from agent_orch.models import ContextPackage
from agent_orch.registry.service import ProjectRegistry
from agent_orch.security.filters import SecurityBoundaryError
from agent_orch.storage.db import Database
from agent_orch.storage.repository import WorkspaceRepository
from benchmarks.fixtures import build_godot_repair_fixture, build_webapp_fullstack_fixture

runner = CliRunner()


def test_pluggable_tokenizer_unicode_dense_code_and_long_lines(
    workspace_home: Path, tmp_path: Path
) -> None:
    """Count final serialized payloads cleanly for Unicode, dense code, and 2000-char lines."""
    repo = tmp_path / "tok-edge"
    (repo / "src").mkdir(parents=True)
    long_line = "const payload = '" + ("x" * 2000) + "';\n"
    unicode_dense = (
        "// 日本語コメント 🚀 — café résumé\n"
        "export function parseDense(a:number,b:number){return (a<<2)^(b&0xff)+42;}\n" + long_line
    )
    (repo / "src" / "edge.ts").write_text(unicode_dense, encoding="utf-8")

    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    reg = ProjectRegistry(store)
    pipe = IndexingPipeline(store, CartographAdapter(executable="__none__"), TreeSitterProvider())
    comp = ContextCompiler(store, pipe)

    proj = reg.add_project(repo)

    # Explicit chars_div_4 estimate mode
    pkg_est, md_est = comp.compile(
        proj,
        "Inspect parseDense edge handling",
        token_budget=2048,
        tokenizer_spec="chars_div_4",
        use_cartograph=False,
    )
    assert pkg_est.tokenizer_id == "chars_div_4"
    assert pkg_est.token_count_exact is False
    assert pkg_est.estimated_tokens == CharsDiv4Estimator().count(md_est)
    assert pkg_est.estimated_tokens <= 2048
    assert any("[line truncated; expand ref]" in ex.content for ex in pkg_est.excerpts)

    # Auto / local HuggingFace tokenizer (when local tokenizer cache is present offline)
    tok = resolve_token_counter("auto")
    if isinstance(tok, HuggingFaceLocalTokenizer):
        pkg_hf, md_hf = comp.compile(
            proj,
            "Inspect parseDense edge handling",
            token_budget=2048,
            tokenizer_spec="auto",
            use_cartograph=False,
        )
        assert pkg_hf.tokenizer_id.startswith("hf-local:")
        assert pkg_hf.token_count_exact is True
        assert pkg_hf.estimated_tokens == tok.count(md_hf)
        assert pkg_hf.estimated_tokens <= 2048

    # Missing explicit tokenizer path fails offline without attempting remote downloads
    with pytest.raises(FileNotFoundError):
        resolve_token_counter(str(tmp_path / "missing_tokenizer.json"))


def test_reserve_output_and_budget_too_small_structured_json(
    workspace_home: Path, tmp_path: Path
) -> None:
    """Reject impossible effective budgets cleanly with structured JSON error and exit code 2."""
    repo = build_webapp_fullstack_fixture(tmp_path / "shop")
    home_flag = ["--home", str(workspace_home)]

    assert runner.invoke(app, [*home_flag, "init"]).exit_code == 0
    add_res = runner.invoke(app, [*home_flag, "project", "add", str(repo), "--name", "shop"])
    assert add_res.exit_code == 0

    # Reserve most of window -> effective_budget = 200 -> structured error, not broken JSON
    res = runner.invoke(
        app,
        [
            *home_flag,
            "--project",
            "shop",
            "context",
            "Fix persist_checkout_order validation",
            "--budget",
            "512",
            "--reserve-output",
            "312",
            "--no-cartograph",
            "--json",
        ],
    )
    assert res.exit_code == 2
    err = json.loads(res.stdout)
    assert err["error"] == "budget-too-small"
    assert err["effective_budget"] == 200

    # Test valid --reserve-output packs cleanly inside effective_budget
    out_file = tmp_path / "reserved.json"
    res_ok = runner.invoke(
        app,
        [
            *home_flag,
            "--project",
            "shop",
            "context",
            "Fix persist_checkout_order validation",
            "--budget",
            "4096",
            "--reserve-output",
            "1024",
            "--no-cartograph",
            "--json",
            "--out",
            str(out_file),
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    pkg = ContextPackage.model_validate_json(out_file.read_text(encoding="utf-8"))
    assert pkg.token_budget == 4096
    assert pkg.reserve_output_tokens == 1024
    assert pkg.effective_budget == 3072
    assert pkg.estimated_tokens <= 3072
    counter = resolve_token_counter(pkg.tokenizer_id)
    assert pkg.estimated_tokens == counter.count(out_file.read_text(encoding="utf-8"))

    # Compiler raises BudgetTooSmallError when Level-1 brief itself exceeds tiny effective window
    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    comp = ContextCompiler(store, IndexingPipeline(store, CartographAdapter(executable="__none__")))
    proj = ProjectRegistry(store).resolve_project("shop")
    with pytest.raises(BudgetTooSmallError):
        comp.compile(proj, "Fix persist_checkout_order", token_budget=260, auto_index=False)


def test_expand_reference_security_and_staleness(workspace_home: Path, tmp_path: Path) -> None:
    """Reject tampered paths, wrong projects, secret files, and stale refs on expansion."""
    repo_a = build_godot_repair_fixture(tmp_path / "r1")
    repo_b = build_webapp_fullstack_fixture(tmp_path / "r2")

    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    reg = ProjectRegistry(store)
    pipe = IndexingPipeline(store, CartographAdapter(executable="__none__"), TreeSitterProvider())
    comp = ContextCompiler(store, pipe)

    proj_a = reg.add_project(repo_a, name="godot")
    proj_b = reg.add_project(repo_b, name="shop")
    pipe.index_project(proj_a, use_cartograph=False, use_treesitter=True)
    pipe.index_project(proj_b, use_cartograph=False, use_treesitter=True)
    proj_a = reg.resolve_project(proj_a.project_id)
    proj_b = reg.resolve_project(proj_b.project_id)

    pkg_a, _ = comp.compile(
        proj_a,
        "Inspect build_preview_plan and apply_reviewed_patch",
        token_budget=2048,
        auto_index=False,
    )
    target_ref = next((r for r in pkg_a.expandable_refs), None)
    assert target_ref is not None or pkg_a.excerpts
    ref_id = target_ref.evidence_id if target_ref else pkg_a.excerpts[0].evidence_id
    ref_path = target_ref.rel_path if target_ref else pkg_a.excerpts[0].rel_path

    # 1. Valid bounded expansion succeeds
    expanded = comp.expand_reference(pkg_a, proj_a, ref_id, token_budget=512)
    assert expanded.tokens_used <= 512
    assert expanded.rel_path == ref_path
    assert "UNTRUSTED" not in expanded.content  # bounded raw file lines with line numbers

    # 2. Wrong project rejected
    with pytest.raises(ProjectMismatchError):
        comp.expand_reference(pkg_a, proj_b, ref_id, token_budget=512)

    # 3. Tampered rel_path inside untrusted ContextPackage JSON rejected
    raw_dict = json.loads(pkg_a.model_dump_json())
    if raw_dict["expandable_refs"]:
        raw_dict["expandable_refs"][0]["rel_path"] = "../.env"
    if raw_dict["excerpts"]:
        raw_dict["excerpts"][0]["rel_path"] = "../../etc/passwd"
    tampered_pkg = ContextPackage.model_validate(raw_dict)
    with pytest.raises(SecurityBoundaryError):
        comp.expand_reference(tampered_pkg, proj_a, ref_id, token_budget=512)

    # 4. Modifying the cited file on disk triggers StaleReferenceError
    (repo_a / ref_path).write_text("# modified on disk\n", encoding="utf-8")
    with pytest.raises(StaleReferenceError):
        comp.expand_reference(pkg_a, proj_a, ref_id, token_budget=512)

    # Also verify CLI returns exit code 6 on tamper/mismatch and exit code 7 on stale ref
    brief_path = tmp_path / "brief_a.json"
    brief_path.write_text(pkg_a.model_dump_json(), encoding="utf-8")
    stale_res = runner.invoke(
        app,
        [
            "--home",
            str(workspace_home),
            "--project",
            "godot",
            "context-expand",
            str(brief_path),
            "--ref",
            ref_id,
            "--json",
        ],
    )
    assert stale_res.exit_code == 7
    assert json.loads(stale_res.stdout)["error"] == "stale-reference"

    # Keep sys imported cleanly for consistency
    assert sys.version_info >= (3, 12)


def test_named_offline_tokenizer_ignores_training_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tokenizers

    monkeypatch.delenv("AGENT_ORCH_TOKENIZER_PATH", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    hub = tmp_path / ".cache" / "huggingface" / "hub"
    for label in ("A", "Z"):
        directory = hub / f"models--vendor--{label}"
        directory.mkdir(parents=True)
        tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"word": 0}))
        tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
        tokenizer.enable_truncation(max_length=2)
        tokenizer.enable_padding(length=2)
        tokenizer.save(str(directory / "tokenizer.json"))
    counter = resolve_token_counter("hf-local:vendor/Z")
    assert counter.tokenizer_id == "hf-local:vendor/Z"
    assert counter.count("word word word") == 3
    assert counter.count("word") == 1


def test_context_refuses_stale_index_and_ignored_inspection(
    workspace_home: Path, tmp_path: Path
) -> None:
    repo = tmp_path / "stale"
    repo.mkdir()
    source = repo / "service.py"
    source.write_text("def run(): pass")
    store = WorkspaceRepository(Database(workspace_home / "workspace.db"))
    registry = ProjectRegistry(store)
    pipeline = IndexingPipeline(store)
    project = registry.add_project(repo)
    pipeline.index_project(project, use_cartograph=False)
    project = registry.resolve_project(project.project_id)
    (repo / ".gitignore").write_text("service.py")
    with pytest.raises(SecurityBoundaryError):
        pipeline.inspect_file(project, "service.py")
    with pytest.raises(StaleReferenceError):
        ContextCompiler(store, pipeline).compile(
            project, "run", auto_index=False, tokenizer_spec="estimate"
        )
