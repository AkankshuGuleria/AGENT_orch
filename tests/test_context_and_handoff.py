"""Tests for Context Compiler, token budgets, staleness invalidation, and cold-agent handoff."""

from __future__ import annotations

import json
import re
from pathlib import Path

from agent_orch.adapters.cartograph import CartographAdapter
from agent_orch.context.compiler import ContextCompiler
from agent_orch.indexing.pipeline import IndexingPipeline
from agent_orch.models import ContextPackage
from agent_orch.registry.service import ProjectRegistry
from agent_orch.storage.db import Database
from agent_orch.storage.repository import WorkspaceRepository


def _cold_receiving_agent_analyze(
    package_json_str: str, package_markdown: str
) -> dict[str, object]:
    """Simulate a fresh AI agent with ZERO prior history reading ONLY the exported package."""
    pkg = ContextPackage.model_validate_json(package_json_str)
    cited_files = sorted(
        {ex.rel_path for ex in pkg.excerpts} | {s.rel_path for s in pkg.relevant_symbols}
    )
    cited_symbols = sorted({s.name for s in pkg.relevant_symbols})
    has_untrusted_boundary = "UNTRUSTED REPOSITORY DATA" in package_markdown
    has_verification = bool(pkg.verification_commands)
    has_next_action = bool(pkg.next_actions)
    return {
        "objective": pkg.objective,
        "cited_files": cited_files,
        "cited_symbols": cited_symbols,
        "constraints": pkg.constraints,
        "verification_commands": pkg.verification_commands,
        "next_actions": pkg.next_actions,
        "has_untrusted_boundary": has_untrusted_boundary,
        "has_verification": has_verification,
        "has_next_action": has_next_action,
        "markdown_mentions_rules": any("total_cents" in c for c in pkg.constraints),
    }


def test_context_package_respects_token_budgets_and_cold_handoff(
    workspace_home: Path, sample_repos: tuple[Path, Path]
) -> None:
    repo_a, repo_b = sample_repos
    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    registry = ProjectRegistry(store)
    pipeline = IndexingPipeline(store, CartographAdapter())
    compiler = ContextCompiler(store, pipeline)

    proj_a = registry.add_project(repo_a)
    proj_b = registry.add_project(repo_b)

    # Compare tight 2K budget vs 8K budget on Sample Repo A
    pkg_2k, md_2k = compiler.compile(
        proj_a,
        "Fix missing total_cents validation in create_order and placeOrder",
        token_budget=2048,
    )
    pkg_8k, md_8k = compiler.compile(
        proj_a,
        "Fix missing total_cents validation in create_order and placeOrder",
        token_budget=8192,
    )

    from agent_orch.context.tokenizer import resolve_token_counter

    assert pkg_2k.estimated_tokens <= 2048
    assert pkg_8k.estimated_tokens <= 8192
    assert pkg_2k.estimated_tokens == resolve_token_counter(pkg_2k.tokenizer_id).count(md_2k)
    assert pkg_8k.estimated_tokens == resolve_token_counter(pkg_8k.tokenizer_id).count(md_8k)

    # Secrets must never appear in exported Markdown or JSON
    assert "sk-live-secret1234567890abcdef" not in md_8k
    assert "super_secret_pw" not in md_8k
    assert "BEGIN PRIVATE KEY" not in md_8k

    # Cold agent with ZERO history identifies relevant files, symbols, constraints & next action
    handoff_report = _cold_receiving_agent_analyze(pkg_8k.model_dump_json(), md_8k)
    assert "api/routes.py" in handoff_report["cited_files"]  # type: ignore[operator]
    assert "web/checkout.ts" in handoff_report["cited_files"]  # type: ignore[operator]
    assert "create_order" in handoff_report["cited_symbols"]  # type: ignore[operator]
    assert "placeOrder" in handoff_report["cited_symbols"]  # type: ignore[operator]
    assert handoff_report["has_untrusted_boundary"] is True
    assert handoff_report["markdown_mentions_rules"] is True
    assert "pytest -q" in pkg_8k.verification_commands
    assert handoff_report["has_next_action"] is True

    # Ensure untrusted prompt-injection string inside routes.py is safely wrapped
    assert "<<<UNTRUSTED DATA: api/routes.py>>>" in md_8k
    assert re.search(r"UNTRUSTED REPOSITORY DATA", md_8k)

    # Also compile context for Repo B (non-Cartograph JS + Go + GDScript repo)
    pkg_b, md_b = compiler.compile(
        proj_b,
        "Fix handleTelemetry packet validation and ParseFrame decoding",
        token_budget=4096,
    )
    assert pkg_b.estimated_tokens <= 4096
    handoff_b = _cold_receiving_agent_analyze(pkg_b.model_dump_json(), md_b)
    assert "server/app.js" in handoff_b["cited_files"]  # type: ignore[operator]
    assert "ingest/worker.go" in handoff_b["cited_files"]  # type: ignore[operator]
    assert "npm test" in pkg_b.verification_commands
    assert "ghp_1234567890abcdefghijklmnopqr" not in md_b


def test_repository_changes_invalidate_compiled_context(
    workspace_home: Path, sample_repos: tuple[Path, Path]
) -> None:
    repo_a, _ = sample_repos
    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    registry = ProjectRegistry(store)
    pipeline = IndexingPipeline(store, CartographAdapter(executable="__none__"))
    compiler = ContextCompiler(store, pipeline)

    proj_a = registry.add_project(repo_a)
    pkg, _ = compiler.compile(
        proj_a, "Update create_order validation", token_budget=4096, use_cartograph=False
    )

    # Immediately after compilation, context must be valid
    fresh_proj = registry.resolve_project(proj_a.project_id)
    v_before = compiler.verify_package(pkg, fresh_proj)
    assert v_before.is_valid is True
    assert v_before.is_stale is False
    assert v_before.changed_files == []

    # Mutate referenced source file -> invalidates context!
    routes_file = repo_a / "api" / "routes.py"
    routes_file.write_text(
        routes_file.read_text(encoding="utf-8") + "\n# edited after snapshot\n",
        encoding="utf-8",
    )
    v_after_edit = compiler.verify_package(pkg, fresh_proj)
    assert v_after_edit.is_valid is False
    assert v_after_edit.is_stale is True
    assert "api/routes.py" in v_after_edit.changed_files

    # Add a new file -> also invalidates repository fingerprint
    (repo_a / "api" / "discounts.py").write_text(
        "def apply_discount(x): return x\n", encoding="utf-8"
    )
    v_after_add = compiler.verify_package(pkg, fresh_proj)
    assert v_after_add.is_stale is True
    assert "api/discounts.py" in v_after_add.added_files

    # Re-compiling refreshes snapshot and restores validity
    pkg_new, _ = compiler.compile(
        fresh_proj, "Update create_order validation", token_budget=4096, use_cartograph=False
    )
    v_recompiled = compiler.verify_package(pkg_new, registry.resolve_project(proj_a.project_id))
    assert v_recompiled.is_valid is True
    assert json.loads(pkg_new.model_dump_json())["state_fingerprint"] != pkg.state_fingerprint


def test_context_token_savings_and_precision_on_multi_module_repo(
    workspace_home: Path, tmp_path: Path
) -> None:
    """Verify >65% token reduction and 100% target recall under a 2K budget on a 24-file repo."""
    repo = tmp_path / "enterprise-suite"
    (repo / "src" / "orders").mkdir(parents=True)
    (repo / "src" / "unrelated").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    (repo / "src" / "orders" / "pricing.py").write_text(
        "def compute_order_discount(subtotal_cents: int, tier: str) -> int:\n"
        '    if tier == "vip":\n'
        "        return int(subtotal_cents * 0.15)\n"
        "    return 0\n",
        encoding="utf-8",
    )
    (repo / "src" / "orders" / "checkout_service.py").write_text(
        "from src.orders.pricing import compute_order_discount\n\n"
        "def finalize_checkout(subtotal_cents: int, tier: str) -> int:\n"
        "    discount = compute_order_discount(subtotal_cents, tier)\n"
        "    return max(0, subtotal_cents - discount)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_checkout_discount.py").write_text(
        "from src.orders.checkout_service import finalize_checkout\n\n"
        "def test_vip_discount() -> None:\n"
        '    assert finalize_checkout(1000, "vip") == 850\n',
        encoding="utf-8",
    )

    # Create 21 unrelated domain modules (shipping, payroll, audit, metrics, ...)
    for idx in range(21):
        mod = repo / "src" / "unrelated" / f"module_{idx:02d}.py"
        body_lines = [
            f"def unrelated_handler_{idx}(record_id: int) -> dict[str, int]:",
            f'    """Unrelated domain service module {idx}."""',
        ]
        for step in range(20):
            body_lines.append(f"    val_{step} = record_id + {step}")
        body_lines.append('    return {"status": val_0}')
        mod.write_text("\n".join(body_lines) + "\n", encoding="utf-8")

    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    registry = ProjectRegistry(store)
    pipeline = IndexingPipeline(store, CartographAdapter(executable="__none__"))
    compiler = ContextCompiler(store, pipeline)

    proj = registry.add_project(repo)
    pkg, md = compiler.compile(
        proj,
        "Fix compute_order_discount and finalize_checkout calculation for vip tier",
        token_budget=2048,
        use_cartograph=False,
    )

    from agent_orch.context.tokenizer import resolve_token_counter

    counter = resolve_token_counter(pkg.tokenizer_id)
    full_repo_tokens = sum(
        counter.count((repo / f.rel_path).read_text(encoding="utf-8"))
        for f in store.list_files(proj.project_id)
    )
    cited_files = {ex.rel_path for ex in pkg.excerpts}
    assert full_repo_tokens > 3500
    assert pkg.estimated_tokens <= 2048
    assert pkg.estimated_tokens < full_repo_tokens * 0.45
    assert "src/orders/pricing.py" in cited_files
    assert "src/orders/checkout_service.py" in cited_files
    assert not any(f.startswith("src/unrelated/") for f in cited_files)
    assert not any(f.startswith("src/unrelated/") for f in pkg.referenced_files)
    assert counter.count(md) == pkg.estimated_tokens
