# ADR-0007: Pluggable Exact Token Counting and Opt-In Personalized PageRank Gating

- **Status:** Accepted
- **Date:** 2026-12-24
- **Milestone:** Milestone 1B

## Context

Milestone 1A sized packages using a character heuristic (`ceil(len(text) / 4)`) without counting formatting overhead or reserving response allowance. Meanwhile, adding Personalized PageRank (`M1.10`) over dependency graphs adds graph-construction and iteration overhead and risks changing retrieval precision or recall unless empirically validated.

## Decision

1. **Pluggable Offline Token Accounting (`src/agent_orch/context/tokenizer.py`):**
   - Count the exact final serialized payload (`serialized_markdown` for Markdown briefs; compact single-line `serialized_json` for tool JSON outputs so indentation whitespace does not exhaust small 2K windows).
   - Auto-discover local offline HuggingFace `tokenizer.json` files via `tokenizers` (`hf-local:...`, `is_exact=True`) with zero network calls; fall back cleanly to `CharsDiv4Estimator` (`tokenizer_id="chars_div_4"`, `is_exact=False`), always reporting `tokenizer_id`, `token_count_exact`, and `counted_target`.
   - Support `--reserve-output` (`effective_budget = token_budget - reserve_output_tokens`) and fail cleanly with structured JSON `{"error": "budget-too-small", ...}` (exit code `2`) rather than corrupting JSON or dropping required Level-1 instructions.

2. **Personalized PageRank Gating Decision (`enhanced_no_pagerank` Default):**
   - Implement bounded, deterministic Personalized PageRank (`compute_personalized_pagerank`: max 400 candidate nodes, max 20 power iterations, `alpha=0.85`, high-degree hub damping `max_hub_degree=12`, edge confidence/kind weighting, and clean fallback on empty seeds or disconnected subgraphs).
   - Apply Section 7's strict promotion gate on the frozen 24-task evaluation (`14 dev`, `10 heldout`) across `2048` and `4096` token budgets: PageRank promotes to default ONLY if it improves held-out `complete_evidence_rate` at 2K or 4K, preserves `recall_at_5` at both budgets, incurs zero budget/isolation failures, and adds `<= 25%` p95 retrieval overhead.
   - Observed result on `perf-scale-150` + 24-task frozen benchmark:
     - Held-out `complete_evidence_rate`: `8/8` (`1.000`) for both `enhanced_no_pagerank` and `enhanced_pagerank` at 2K and 4K -> promotion improvement criterion NOT met.
     - Held-out `recall_at_5`: `0.9688` vs `0.9688` (preserved).
     - Budget/isolation failures: `0`.
     - PageRank p95 compile difference on 150-file graph (5-run sample): `-4.20%` (`896.99 ms` -> `859.27 ms`, within normal laptop timer variance and well inside `<= +25%`).
     - Notable secondary win: `enhanced_pagerank` raised held-out `test_inclusion_rate` from `6/7` (`85.71%`) to `7/7` (`100%`) across `2048`/`4096`/`8192`.
   - **Decision:** Keep **`enhanced_no_pagerank`** as the default ranking mode and expose **`enhanced_pagerank`** as a selectable opt-in (`--rank-mode enhanced_pagerank`) with `--explain` diagnostics.

## Consequences

- Agents with small `2048`-token windows get exact budget safety and predictable JSON/Markdown sizes.
- Users wanting multi-hop test surfacing on complex dependency graphs can pass `--rank-mode enhanced_pagerank` while the default path stays simpler and ~15% faster at p95.
