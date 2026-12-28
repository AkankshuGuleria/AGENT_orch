"""Reproducible Milestone 1 context retrieval and indexing benchmark harness."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from agent_orch.adapters.cartograph import CartographAdapter
from agent_orch.context.compiler import ContextCompiler, estimate_tokens
from agent_orch.indexing.pipeline import IndexingPipeline
from agent_orch.registry.service import ProjectRegistry
from agent_orch.storage.db import Database
from agent_orch.storage.repository import WorkspaceRepository


def run_self_benchmark(
    repo_path: Path,
    task: str,
    budgets: tuple[int, ...] = (2048, 4096, 8192),
) -> dict[str, object]:
    """Benchmark incremental indexing and context compilation on a real repository."""
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp) / "bench_home"
        db = Database(home / "workspace.db")
        store = WorkspaceRepository(db)
        registry = ProjectRegistry(store)
        pipeline = IndexingPipeline(store, CartographAdapter())
        compiler = ContextCompiler(store, pipeline)

        proj = registry.add_project(repo_path)

        t0 = time.perf_counter()
        cold_stats = pipeline.index_project(proj, use_cartograph=True)
        cold_ms = round((time.perf_counter() - t0) * 1000, 2)

        proj = registry.resolve_project(proj.project_id)
        t1 = time.perf_counter()
        warm_stats = pipeline.index_project(proj, use_cartograph=True)
        warm_ms = round((time.perf_counter() - t1) * 1000, 2)

        full_repo_tokens = sum(
            estimate_tokens((repo_path / f.rel_path).read_text(encoding="utf-8", errors="replace"))
            for f in store.list_files(proj.project_id)
        )

        budget_runs = []
        for budget in budgets:
            tb = time.perf_counter()
            pkg, _md = compiler.compile(proj, task, token_budget=budget, auto_index=False)
            compile_ms = round((time.perf_counter() - tb) * 1000, 2)
            savings_pct = round(
                ((full_repo_tokens - pkg.estimated_tokens) / max(1, full_repo_tokens)) * 100.0,
                2,
            )
            budget_runs.append(
                {
                    "token_budget": budget,
                    "estimated_tokens": pkg.estimated_tokens,
                    "full_repo_tokens": full_repo_tokens,
                    "token_savings_pct": savings_pct,
                    "excerpts_count": len(pkg.excerpts),
                    "omitted_count": len(pkg.omitted_items),
                    "cited_files": [e.rel_path for e in pkg.excerpts],
                    "compile_ms": compile_ms,
                }
            )

        return {
            "repository": str(repo_path),
            "task": task,
            "cold_index_ms": cold_ms,
            "warm_index_ms": warm_ms,
            "files_scanned": cold_stats.files_scanned,
            "symbols_indexed": cold_stats.symbols_indexed,
            "edges_indexed": cold_stats.edges_indexed,
            "warm_unchanged": warm_stats.files_unchanged,
            "cartograph_used": cold_stats.cartograph_used,
            "full_repo_tokens": full_repo_tokens,
            "budget_runs": budget_runs,
        }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    report = run_self_benchmark(
        root,
        "Inspect CartographAdapter schema validation and context staleness verification",
    )
    print(json.dumps(report, indent=2))
