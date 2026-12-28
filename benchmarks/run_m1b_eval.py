"""Reproducible 24-task evaluation & repeated timing/memory benchmark for Milestone 1B."""

from __future__ import annotations

import json
import math
import platform
import statistics
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

from agent_orch.adapters.cartograph import CartographAdapter
from agent_orch.context.compiler import ContextCompiler, RankingMode
from agent_orch.context.tokenizer import resolve_token_counter
from agent_orch.indexing.pipeline import IndexingPipeline
from agent_orch.indexing.treesitter_provider import TreeSitterProvider
from agent_orch.registry.service import ProjectRegistry
from agent_orch.storage.db import Database
from agent_orch.storage.repository import WorkspaceRepository
from benchmarks.fixtures import (
    build_godot_repair_fixture,
    build_large_perf_fixture,
    build_polyglot_distractors_fixture,
    build_webapp_fullstack_fixture,
)

EVAL_SET_PATH = Path(__file__).resolve().parent / "eval_set.json"
DEFAULT_OUT_PATH = Path(__file__).resolve().parent / "results" / "m1b_eval_results.json"

STRATEGIES: tuple[RankingMode, ...] = (
    "lexical_only",
    "m1_baseline",
    "enhanced_no_pagerank",
    "enhanced_pagerank",
)
BUDGETS: tuple[int, ...] = (2048, 4096, 8192)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_vals[lo]
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _score_rendered_package(task: dict[str, Any], pkg: Any, markdown: str) -> dict[str, Any]:
    """Score ONLY what was actually rendered inside the final package output."""
    top5_rendered = [rf.rel_path for rf in pkg.ranked_files[:5]]
    if not top5_rendered:
        top5_rendered = [ex.rel_path for ex in pkg.excerpts[:5]]

    required = list(task["required_files"])
    acceptable = set(task["acceptable_alternatives"])
    essential_syms = list(task["essential_symbols"])
    rel_tests = list(task["relevant_tests"])
    expect_unknown = bool(task["expect_unknown"])

    if required:
        hits_req = sum(1 for r in required if r in top5_rendered)
        recall_at_5 = hits_req / len(required)
    else:
        recall_at_5 = None

    if top5_rendered:
        allowed_good = set(required) | acceptable | set(rel_tests)
        prec_hits = sum(1 for p in top5_rendered if p in allowed_good)
        precision_at_5 = prec_hits / len(top5_rendered)
    else:
        precision_at_5 = 1.0 if expect_unknown else 0.0

    # Complete evidence check strictly on rendered markdown content
    all_req_in_md = all(rf in markdown for rf in required)
    all_syms_in_md = all(sym in markdown for sym in essential_syms)
    complete_evidence = (not expect_unknown) and all_req_in_md and all_syms_in_md

    has_test = None
    if rel_tests:
        has_test = any(tf in markdown for tf in rel_tests)

    false_answer_unknown = None
    if expect_unknown:
        lower_md = markdown.lower()
        warned = (
            "no high-confidence file" in lower_md
            or "known unknowns" in lower_md
            or "verify symbols" in lower_md
            or not pkg.excerpts
        )
        false_answer_unknown = not warned

    return {
        "task_id": task["task_id"],
        "split": task["split"],
        "family": task["family"],
        "top5_rendered": top5_rendered,
        "recall_at_5": recall_at_5,
        "precision_at_5": precision_at_5,
        "complete_evidence": complete_evidence if not expect_unknown else None,
        "test_included": has_test,
        "false_answer_on_unknown": false_answer_unknown,
        "tokens": pkg.estimated_tokens,
        "budget_ok": pkg.estimated_tokens <= pkg.effective_budget,
    }


def _aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    recalls = [r["recall_at_5"] for r in rows if r["recall_at_5"] is not None]
    precs = [r["precision_at_5"] for r in rows]
    completes = [r["complete_evidence"] for r in rows if r["complete_evidence"] is not None]
    tests = [r["test_included"] for r in rows if r["test_included"] is not None]
    unknowns = [
        r["false_answer_on_unknown"] for r in rows if r["false_answer_on_unknown"] is not None
    ]
    tokens = [r["tokens"] for r in rows]
    budget_fails = sum(1 for r in rows if not r["budget_ok"])
    return {
        "task_count": len(rows),
        "known_task_count": len(completes),
        "unknown_task_count": len(unknowns),
        "recall_at_5": round(statistics.mean(recalls), 4) if recalls else 0.0,
        "precision_at_5": round(statistics.mean(precs), 4) if precs else 0.0,
        "complete_evidence_rate": round(sum(1 for c in completes if c) / len(completes), 4)
        if completes
        else 0.0,
        "complete_evidence_count": f"{sum(1 for c in completes if c)}/{len(completes)}",
        "test_inclusion_rate": round(sum(1 for t in tests if t) / len(tests), 4) if tests else 0.0,
        "test_inclusion_count": f"{sum(1 for t in tests if t)}/{len(tests)}",
        "false_answer_rate_on_unknown": round(
            sum(1 for u in unknowns if u) / len(unknowns), 4
        )
        if unknowns
        else 0.0,
        "false_answer_unknown_count": f"{sum(1 for u in unknowns if u)}/{len(unknowns)}",
        "avg_tokens": round(statistics.mean(tokens), 1) if tokens else 0.0,
        "budget_failures": budget_fails,
    }


def _benchmark_perf_and_overhead(
    scale_repo: Path, repeats: int = 5
) -> dict[str, Any]:
    cold_times: list[float] = []
    warm_times: list[float] = []
    one_file_times: list[float] = []
    no_pr_compile_times: list[float] = []
    pr_compile_times: list[float] = []
    peak_mem_kib = 0.0

    tracemalloc.start()
    try:
        for run_idx in range(repeats):
            with tempfile.TemporaryDirectory() as tmp:
                home = Path(tmp) / "perf_home"
                db = Database(home / "workspace.db")
                store = WorkspaceRepository(db)
                reg = ProjectRegistry(store)
                pipe = IndexingPipeline(store, CartographAdapter(executable="__none__"))
                comp = ContextCompiler(store, pipe)
                proj = reg.add_project(scale_repo)

                t0 = time.perf_counter()
                pipe.index_project(proj, use_cartograph=False, use_treesitter=True)
                cold_times.append((time.perf_counter() - t0) * 1000.0)

                proj = reg.resolve_project(proj.project_id)
                t1 = time.perf_counter()
                pipe.index_project(proj, use_cartograph=False, use_treesitter=True)
                warm_times.append((time.perf_counter() - t1) * 1000.0)

                # One-file reindex measurement
                mod_file = scale_repo / "src" / "py_mods" / "mod_025.py"
                orig_txt = mod_file.read_text(encoding="utf-8")
                mod_file.write_text(orig_txt + f"\n# edit {run_idx}\n", encoding="utf-8")
                t2 = time.perf_counter()
                pipe.index_project(reg.resolve_project(proj.project_id), use_cartograph=False)
                one_file_times.append((time.perf_counter() - t2) * 1000.0)
                mod_file.write_text(orig_txt, encoding="utf-8")
                # Restore the matching index outside the measured intervals.
                pipe.index_project(reg.resolve_project(proj.project_id), use_cartograph=False)

                # Compare retrieval latency PageRank OFF vs ON on the 150-file graph
                proj_now = reg.resolve_project(proj.project_id)
                t3 = time.perf_counter()
                comp.compile(
                    proj_now,
                    "Trace fn_025 and fn_024 across py_mods",
                    token_budget=4096,
                    ranking_mode="enhanced_no_pagerank",
                    auto_index=False,
                    save_snapshot=False,
                )
                no_pr_compile_times.append((time.perf_counter() - t3) * 1000.0)

                t4 = time.perf_counter()
                comp.compile(
                    proj_now,
                    "Trace fn_025 and fn_024 across py_mods",
                    token_budget=4096,
                    ranking_mode="enhanced_pagerank",
                    auto_index=False,
                    save_snapshot=False,
                )
                pr_compile_times.append((time.perf_counter() - t4) * 1000.0)

        _cur, peak_bytes = tracemalloc.get_traced_memory()
        peak_mem_kib = round(peak_bytes / 1024.0, 2)
    finally:
        tracemalloc.stop()

    no_pr_p95 = _percentile(sorted(no_pr_compile_times), 95)
    pr_p95 = _percentile(sorted(pr_compile_times), 95)
    pr_overhead_pct = (
        round(((pr_p95 - no_pr_p95) / no_pr_p95) * 100.0, 2) if no_pr_p95 > 0 else 0.0
    )

    return {
        "sample_size": repeats,
        "fixture": scale_repo.name,
        "cold_index_ms": {
            "p50": round(_percentile(sorted(cold_times), 50), 2),
            "p95": round(_percentile(sorted(cold_times), 95), 2),
        },
        "unchanged_warm_ms": {
            "p50": round(_percentile(sorted(warm_times), 50), 2),
            "p95": round(_percentile(sorted(warm_times), 95), 2),
        },
        "one_file_reindex_ms": {
            "p50": round(_percentile(sorted(one_file_times), 50), 2),
            "p95": round(_percentile(sorted(one_file_times), 95), 2),
        },
        "compile_no_pagerank_ms": {
            "p50": round(_percentile(sorted(no_pr_compile_times), 50), 2),
            "p95": round(no_pr_p95, 2),
        },
        "compile_pagerank_ms": {
            "p50": round(_percentile(sorted(pr_compile_times), 50), 2),
            "p95": round(pr_p95, 2),
        },
        "pagerank_p95_overhead_pct": pr_overhead_pct,
        "peak_tracemalloc_kib": peak_mem_kib,
    }


def run_evaluation(
    *,
    eval_set_path: Path = EVAL_SET_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    perf_repeats: int = 5,
) -> dict[str, Any]:
    tasks: list[dict[str, Any]] = json.loads(eval_set_path.read_text(encoding="utf-8"))
    tok = resolve_token_counter("auto")
    ts_cap = TreeSitterProvider().probe_capabilities()
    cg_cap = CartographAdapter().probe_capabilities()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        repos = {
            "webapp-fullstack": build_webapp_fullstack_fixture(tmp_root / "repos"),
            "godot-repair": build_godot_repair_fixture(tmp_root / "repos"),
            "polyglot-distractors": build_polyglot_distractors_fixture(tmp_root / "repos"),
        }
        scale_repo = build_large_perf_fixture(tmp_root / "repos", file_count=150)

        home = tmp_root / "eval_home"
        db = Database(home / "workspace.db")
        store = WorkspaceRepository(db)
        reg = ProjectRegistry(store)
        pipe = IndexingPipeline(store, CartographAdapter(), TreeSitterProvider())
        comp = ContextCompiler(store, pipe)

        projects: dict[str, Any] = {}
        for key, rpath in repos.items():
            proj = reg.add_project(rpath, name=key)
            pipe.index_project(proj, use_cartograph=True, use_treesitter=True)
            projects[key] = reg.resolve_project(proj.project_id)

        matrix: dict[str, dict[str, Any]] = {}
        misses: list[dict[str, Any]] = []
        strategy_times: dict[str, list[float]] = {s: [] for s in STRATEGIES}

        for strategy in STRATEGIES:
            matrix[strategy] = {}
            for budget in BUDGETS:
                rows_all: list[dict[str, Any]] = []
                rows_dev: list[dict[str, Any]] = []
                rows_held: list[dict[str, Any]] = []
                for task in tasks:
                    proj = projects[task["repo_key"]]
                    t0 = time.perf_counter()
                    pkg, md = comp.compile(
                        proj,
                        task["query"],
                        token_budget=budget,
                        ranking_mode=strategy,
                        tokenizer_spec="auto",
                        auto_index=False,
                        save_snapshot=False,
                    )
                    strategy_times[strategy].append((time.perf_counter() - t0) * 1000.0)
                    scored = _score_rendered_package(task, pkg, md)
                    rows_all.append(scored)
                    if task["split"] == "heldout":
                        rows_held.append(scored)
                    else:
                        rows_dev.append(scored)

                    is_miss = (
                        scored["complete_evidence"] is False
                        or scored["false_answer_on_unknown"] is True
                        or scored["test_included"] is False
                        or (scored["recall_at_5"] is not None and scored["recall_at_5"] < 1.0)
                    )
                    if is_miss and budget in {2048, 4096}:
                        reasons_missed: list[str] = []
                        if scored["complete_evidence"] is False:
                            reasons_missed.append("incomplete_evidence")
                        if scored["false_answer_on_unknown"] is True:
                            reasons_missed.append("false_answer_on_unknown")
                        if scored["test_included"] is False:
                            reasons_missed.append("missing_relevant_test")
                        if scored["recall_at_5"] is not None and scored["recall_at_5"] < 1.0:
                            reasons_missed.append(f"recall_at_5={scored['recall_at_5']:.2f}")
                        misses.append(
                            {
                                "strategy": strategy,
                                "budget": budget,
                                "task_id": task["task_id"],
                                "split": task["split"],
                                "family": task["family"],
                                "reasons": reasons_missed,
                                "query": task["query"],
                                "required_files": task["required_files"],
                                "relevant_tests": task["relevant_tests"],
                                "top5_rendered": scored["top5_rendered"],
                            }
                        )

                matrix[strategy][str(budget)] = {
                    "all": _aggregate_metrics(rows_all),
                    "dev": _aggregate_metrics(rows_dev),
                    "heldout": _aggregate_metrics(rows_held),
                }

        perf = _benchmark_perf_and_overhead(scale_repo, repeats=perf_repeats)

    # Check Section 7 gating criteria for PageRank on heldout 2K/4K
    h2k_no = matrix["enhanced_no_pagerank"]["2048"]["heldout"]
    h2k_pr = matrix["enhanced_pagerank"]["2048"]["heldout"]
    h4k_no = matrix["enhanced_no_pagerank"]["4096"]["heldout"]
    h4k_pr = matrix["enhanced_pagerank"]["4096"]["heldout"]

    improves_complete = (
        h2k_pr["complete_evidence_rate"] > h2k_no["complete_evidence_rate"]
        or h4k_pr["complete_evidence_rate"] > h4k_no["complete_evidence_rate"]
    )
    preserves_recall = (
        h2k_pr["recall_at_5"] >= h2k_no["recall_at_5"]
        and h4k_pr["recall_at_5"] >= h4k_no["recall_at_5"]
    )
    zero_budget_fails = (h2k_pr["budget_failures"] == 0 and h4k_pr["budget_failures"] == 0)
    within_25pct_overhead = perf["pagerank_p95_overhead_pct"] <= 25.0
    promote_pagerank = bool(
        improves_complete and preserves_recall and zero_budget_fails and within_25pct_overhead
    )

    balanced_misses: list[dict[str, Any]] = []
    for s in STRATEGIES:
        balanced_misses.extend([m for m in misses if m["strategy"] == s][:4])

    result = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": sys.version.split()[0],
        },
        "providers": {
            "tokenizer_id": tok.tokenizer_id,
            "tokenizer_exact": tok.is_exact,
            "tree_sitter": ts_cap.model_dump(),
            "cartograph": cg_cap.model_dump(exclude={"executable_path"}),
        },
        "task_counts": {
            "total": len(tasks),
            "dev": sum(1 for t in tasks if t["split"] == "dev"),
            "heldout": sum(1 for t in tasks if t["split"] == "heldout"),
        },
        "matrix": matrix,
        "misses_sample": balanced_misses,
        "strategy_latency_ms": {
            s: {
                "p50": round(_percentile(sorted(strategy_times[s]), 50), 2),
                "p95": round(_percentile(sorted(strategy_times[s]), 95), 2),
            }
            for s in STRATEGIES
        },
        "performance_scale": perf,
        "pagerank_gate_decision": {
            "heldout_2k_complete_no_pr": h2k_no["complete_evidence_count"],
            "heldout_2k_complete_pr": h2k_pr["complete_evidence_count"],
            "heldout_4k_complete_no_pr": h4k_no["complete_evidence_count"],
            "heldout_4k_complete_pr": h4k_pr["complete_evidence_count"],
            "heldout_2k_recall_no_pr": h2k_no["recall_at_5"],
            "heldout_2k_recall_pr": h2k_pr["recall_at_5"],
            "heldout_4k_recall_no_pr": h4k_no["recall_at_5"],
            "heldout_4k_recall_pr": h4k_pr["recall_at_5"],
            "pagerank_p95_overhead_pct": perf["pagerank_p95_overhead_pct"],
            "promote_to_default": promote_pagerank,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    summary = run_evaluation()
    print(json.dumps(summary["pagerank_gate_decision"], indent=2))
    print("Misses logged:", len(summary["misses_sample"]))
