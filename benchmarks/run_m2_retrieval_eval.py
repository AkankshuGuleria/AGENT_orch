"""M2.5 & M2.6 Context Retrieval Benchmark (precision, recall, irrelevant ratio, savings)."""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from agent_orch.adapters.cartograph import CartographAdapter
from agent_orch.context.compiler import ContextCompiler, RankingMode, estimate_tokens
from agent_orch.context.tokenizer import resolve_token_counter
from agent_orch.context.vector_index import probe_vector_capability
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
from benchmarks.run_m1b_eval import EVAL_SET_PATH, _percentile, _score_rendered_package

DEFAULT_OUT_PATH = Path(__file__).resolve().parent / "results" / "m2_retrieval_eval.json"

STRATEGIES: tuple[RankingMode, ...] = (
    "lexical_only",
    "m1_baseline",
    "enhanced_no_pagerank",
    "enhanced_pagerank",
    "enhanced_vector",
)
BUDGETS: tuple[int, ...] = (2048, 4096, 8192)


def _compute_irrelevant_token_ratio(
    task: dict[str, Any],
    excerpts: list[Any],
    counter: Any,
) -> float:
    """Measure fraction of rendered excerpt tokens coming from files outside allowed_good."""
    allowed_good = (
        set(task["required_files"])
        | set(task["acceptable_alternatives"])
        | set(task["relevant_tests"])
    )
    total_ex_tokens = 0
    irrelevant_ex_tokens = 0
    for ex in excerpts:
        toks = max(1, counter.count(ex.content))
        total_ex_tokens += toks
        if ex.rel_path not in allowed_good:
            irrelevant_ex_tokens += toks
    if total_ex_tokens == 0:
        return 0.0
    return round(irrelevant_ex_tokens / total_ex_tokens, 4)


def _score_with_m26_metrics(
    task: dict[str, Any],
    pkg: Any,
    markdown: str,
    *,
    full_repo_tokens: int,
    counter: Any,
    extra_tokens: int = 0,
    extra_excerpts: list[Any] | None = None,
    extra_ranked_paths: list[str] | None = None,
    extra_markdown: str = "",
) -> dict[str, Any]:
    """Compute M2.6 precision, recall, irrelevant token ratio, and token savings."""
    merged_md = markdown + ("\n" + extra_markdown if extra_markdown else "")
    base = _score_rendered_package(task, pkg, merged_md)

    top5 = list(base["top5_rendered"])
    if extra_ranked_paths:
        for p in extra_ranked_paths:
            if p not in top5:
                top5.append(p)
        top5 = top5[:5]
        required = list(task["required_files"])
        allowed_good = (
            set(required)
            | set(task["acceptable_alternatives"])
            | set(task["relevant_tests"])
        )
        if required:
            base["recall_at_5"] = sum(1 for r in required if r in top5) / len(required)
        if top5:
            base["precision_at_5"] = sum(1 for p in top5 if p in allowed_good) / len(top5)
        base["top5_rendered"] = top5

    all_excerpts = list(pkg.excerpts) + list(extra_excerpts or [])
    total_tokens = int(pkg.estimated_tokens) + int(extra_tokens)
    savings_pct = (
        round(((full_repo_tokens - total_tokens) / max(1, full_repo_tokens)) * 100.0, 2)
        if full_repo_tokens > 0
        else 0.0
    )
    irr_ratio = _compute_irrelevant_token_ratio(task, all_excerpts, counter)

    base["tokens"] = total_tokens
    base["full_repo_tokens"] = full_repo_tokens
    base["token_savings_pct"] = savings_pct
    base["irrelevant_token_ratio"] = irr_ratio
    return base


def _aggregate_m26(rows: list[dict[str, Any]], latencies_ms: list[float]) -> dict[str, Any]:
    recalls = [r["recall_at_5"] for r in rows if r["recall_at_5"] is not None]
    precs = [r["precision_at_5"] for r in rows]
    completes = [r["complete_evidence"] for r in rows if r["complete_evidence"] is not None]
    tests = [r["test_included"] for r in rows if r["test_included"] is not None]
    unknowns = [
        r["false_answer_on_unknown"] for r in rows if r["false_answer_on_unknown"] is not None
    ]
    tokens = [r["tokens"] for r in rows]
    savings = [r["token_savings_pct"] for r in rows]
    irr = [r["irrelevant_token_ratio"] for r in rows]
    budget_fails = sum(1 for r in rows if not r["budget_ok"])
    sorted_lat = sorted(latencies_ms)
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
        "false_answer_rate_on_unknown": round(sum(1 for u in unknowns if u) / len(unknowns), 4)
        if unknowns
        else 0.0,
        "false_answer_unknown_count": f"{sum(1 for u in unknowns if u)}/{len(unknowns)}",
        "irrelevant_token_ratio": round(statistics.mean(irr), 4) if irr else 0.0,
        "token_savings_pct": round(statistics.mean(savings), 2) if savings else 0.0,
        "avg_tokens": round(statistics.mean(tokens), 1) if tokens else 0.0,
        "budget_failures": budget_fails,
        "avg_latency_ms": round(statistics.mean(sorted_lat), 2) if sorted_lat else 0.0,
        "p95_latency_ms": round(_percentile(sorted_lat, 95), 2) if sorted_lat else 0.0,
    }


def run_m2_retrieval_benchmark(
    *,
    eval_set_path: Path = EVAL_SET_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    """Run M2.5 local vector + M2.4 progressive drill-down + M2.6 token-efficiency evaluation."""
    tasks: list[dict[str, Any]] = json.loads(eval_set_path.read_text(encoding="utf-8"))
    tok = resolve_token_counter("auto")
    vec_cap = probe_vector_capability()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        repos = {
            "webapp-fullstack": build_webapp_fullstack_fixture(tmp_root / "repos"),
            "godot-repair": build_godot_repair_fixture(tmp_root / "repos"),
            "polyglot-distractors": build_polyglot_distractors_fixture(tmp_root / "repos"),
        }
        home = tmp_root / "m2_eval_home"
        db = Database(home / "workspace.db")
        store = WorkspaceRepository(db)
        reg = ProjectRegistry(store)
        pipe = IndexingPipeline(store, CartographAdapter(), TreeSitterProvider())
        comp = ContextCompiler(store, pipe)

        projects: dict[str, Any] = {}
        full_tokens_by_repo: dict[str, int] = {}
        for key, rpath in repos.items():
            proj = reg.add_project(rpath, name=key)
            pipe.index_project(proj, use_cartograph=True, use_treesitter=True)
            resolved = reg.resolve_project(proj.project_id)
            projects[key] = resolved
            full_tokens_by_repo[key] = sum(
                max(
                    1,
                    tok.count(
                        (rpath / f.rel_path).read_text(encoding="utf-8", errors="replace")
                    ),
                )
                if tok.is_exact
                else estimate_tokens(
                    (rpath / f.rel_path).read_text(encoding="utf-8", errors="replace")
                )
                for f in store.list_files(resolved.project_id)
            )

        matrix: dict[str, dict[str, Any]] = {}
        for strategy in STRATEGIES:
            matrix[strategy] = {}
            for budget in BUDGETS:
                rows_all, rows_dev, rows_held = [], [], []
                lats_all, lats_dev, lats_held = [], [], []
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
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    scored = _score_with_m26_metrics(
                        task,
                        pkg,
                        md,
                        full_repo_tokens=full_tokens_by_repo[task["repo_key"]],
                        counter=tok,
                    )
                    rows_all.append(scored)
                    lats_all.append(dt_ms)
                    if task["split"] == "heldout":
                        rows_held.append(scored)
                        lats_held.append(dt_ms)
                    else:
                        rows_dev.append(scored)
                        lats_dev.append(dt_ms)
                matrix[strategy][str(budget)] = {
                    "all": _aggregate_m26(rows_all, lats_all),
                    "dev": _aggregate_m26(rows_dev, lats_dev),
                    "heldout": _aggregate_m26(rows_held, lats_held),
                }

        # Evaluate M2.4 progressive 2K brief + 1K follow-up drill-down (total <= 3072)
        prog_all, prog_dev, prog_held = [], [], []
        plat_all, plat_dev, plat_held = [], [], []
        for task in tasks:
            proj = projects[task["repo_key"]]
            t0 = time.perf_counter()
            pkg2k, md2k = comp.compile(
                proj,
                task["query"],
                token_budget=2048,
                ranking_mode="enhanced_no_pagerank",
                tokenizer_spec="auto",
                auto_index=False,
                save_snapshot=False,
            )
            extra_tokens = 0
            extra_excerpts: list[Any] = []
            extra_paths: list[str] = []
            extra_md_parts: list[str] = []
            # Perform 1 neighbor hop on grounded queries with non-empty excerpts
            if pkg2k.excerpts:
                anchor = pkg2k.excerpts[0].rel_path
                drill = comp.drill_down(
                    pkg2k,
                    proj,
                    kind="neighbors",
                    target=anchor,
                    token_budget=1024,
                    tokenizer_spec="auto",
                )
                extra_tokens += drill.tokens_used
                extra_excerpts.extend(drill.excerpts)
                extra_paths.extend(ex.rel_path for ex in drill.excerpts)
                extra_md_parts.extend(f"{ex.rel_path}\n{ex.content}" for ex in drill.excerpts)
                extra_md_parts.extend(s.name for s in drill.symbols)

            dt_ms = (time.perf_counter() - t0) * 1000.0
            scored = _score_with_m26_metrics(
                task,
                pkg2k,
                md2k,
                full_repo_tokens=full_tokens_by_repo[task["repo_key"]],
                counter=tok,
                extra_tokens=extra_tokens,
                extra_excerpts=extra_excerpts,
                extra_ranked_paths=extra_paths,
                extra_markdown="\n".join(extra_md_parts),
            )
            scored["budget_ok"] = scored["tokens"] <= 3072
            prog_all.append(scored)
            plat_all.append(dt_ms)
            if task["split"] == "heldout":
                prog_held.append(scored)
                plat_held.append(dt_ms)
            else:
                prog_dev.append(scored)
                plat_dev.append(dt_ms)

        matrix["progressive_2k_plus_1k_neighbors"] = {
            "3072": {
                "all": _aggregate_m26(prog_all, plat_all),
                "dev": _aggregate_m26(prog_dev, plat_dev),
                "heldout": _aggregate_m26(prog_held, plat_held),
            }
        }

        # Measure realistic token savings and irrelevant ratio on 150-file scale repository
        scale_repo = build_large_perf_fixture(tmp_root / "repos", file_count=150)
        scale_proj = reg.add_project(scale_repo, name="perf-scale-150")
        pipe.index_project(scale_proj, use_cartograph=False, use_treesitter=True)
        scale_proj = reg.resolve_project(scale_proj.project_id)
        scale_full_tokens = sum(
            max(
                1,
                tok.count(
                    (scale_repo / f.rel_path).read_text(encoding="utf-8", errors="replace")
                ),
            )
            if tok.is_exact
            else estimate_tokens(
                (scale_repo / f.rel_path).read_text(encoding="utf-8", errors="replace")
            )
            for f in store.list_files(scale_proj.project_id)
        )
        scale_runs: dict[str, Any] = {}
        for mode_name in ("lexical_only", "enhanced_no_pagerank", "enhanced_vector"):
            t0 = time.perf_counter()
            s_pkg, _ = comp.compile(
                scale_proj,
                "Trace fn_025 and fn_024 across py_mods",
                token_budget=2048,
                ranking_mode=mode_name,
                tokenizer_spec="auto",
                auto_index=False,
                save_snapshot=False,
            )
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            scale_task = {
                "required_files": ["src/py_mods/mod_025.py", "src/py_mods/mod_024.py"],
                "acceptable_alternatives": [],
                "relevant_tests": [],
            }
            scale_runs[mode_name] = {
                "tokens": s_pkg.estimated_tokens,
                "full_repo_tokens": scale_full_tokens,
                "token_savings_pct": round(
                    ((scale_full_tokens - s_pkg.estimated_tokens) / max(1, scale_full_tokens))
                    * 100.0,
                    2,
                ),
                "irrelevant_token_ratio": _compute_irrelevant_token_ratio(
                    scale_task, list(s_pkg.excerpts), tok
                ),
                "top5_rendered": [rf.rel_path for rf in s_pkg.ranked_files[:5]],
                "latency_ms": dt_ms,
            }

    report = {
        "eval_set": str(eval_set_path.name),
        "task_count": len(tasks),
        "tokenizer_id": tok.tokenizer_id,
        "tokenizer_exact": tok.is_exact,
        "local_vector_capability": vec_cap.model_dump(),
        "full_repo_tokens": full_tokens_by_repo,
        "matrix": matrix,
        "scale_150_savings": {
            "full_repo_tokens": scale_full_tokens,
            "runs_2048": scale_runs,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run_m2_retrieval_benchmark()
    print("VECTOR:", json.dumps(result["local_vector_capability"]))
    for strat in ("lexical_only", "enhanced_no_pagerank", "enhanced_pagerank", "enhanced_vector"):
        m = result["matrix"][strat]["2048"]["heldout"]
        print(f"{strat}@2048 heldout:", json.dumps(m))
    print(
        "progressive_2k_plus_1k@3072 heldout:",
        json.dumps(result["matrix"]["progressive_2k_plus_1k_neighbors"]["3072"]["heldout"]),
    )
    print("scale_150_savings:", json.dumps(result["scale_150_savings"]))
