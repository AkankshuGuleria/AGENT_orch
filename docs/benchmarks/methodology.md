# Benchmarking & Evaluation Methodology (Milestone 1B)

> **Status:** 24-task frozen evaluation (`dev` + `heldout`) + 150-file repeated-run scale harness operational in [`benchmarks/run_m1b_eval.py`](../../benchmarks/run_m1b_eval.py); live local LLM comparative task runs remain unrun while no local LLM runner (e.g., Ollama) is configured in this environment.

## Honest Measurement Rules

1. **Frozen Dev / Held-Out Split Before Tuning:** Whole task families (`multi_hop`, `godot_scene_wiring`, semantic/duplicate held-out variants) are reserved for the `heldout` split (`14 dev`, `10 heldout` across 3 offline fixture repos: `webapp-fullstack`, `godot-repair`, `polyglot-distractors`, plus `perf-scale-150`). Gold labels and results are stored outside indexed roots.
2. **Score Rendered Payloads Only:** `recall_at_5`, `precision_at_5`, `complete_evidence_rate` (all required files AND essential symbols present in rendered Markdown/JSON), `test_inclusion_rate`, `false_answer_rate_on_unknown`, and `budget_failures` are evaluated strictly against what appears in the final rendered output at fixed `2048`, `4096`, and `8192` token budgets under a shared exact offline tokenizer.
3. **Strategy Matrix & Promotion Gate:** Compare `lexical_only`, `m1_baseline`, `enhanced_no_pagerank`, and `enhanced_pagerank` identically. PageRank remains opt-in unless it improves held-out `complete_evidence_rate` at 2K or 4K, preserves `recall_at_5`, produces 0 budget/isolation errors, and stays within `+25%` p95 retrieval overhead.
4. **Repeated Runs & Memory Profiling:** Scale runs repeat 5 iterations recording `p50`/`p95` cold index, unchanged warm index, 1-file incremental reindex, PageRank OFF vs ON retrieval latency, and `tracemalloc` peak memory alongside hardware specs.
5. **Negative Results & Misses:** Log misses across strategies and record unrun external evaluations (`ollama` absent) explicitly without extrapolating task-completion gains from compression alone.
