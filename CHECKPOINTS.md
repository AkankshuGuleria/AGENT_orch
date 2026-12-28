# Agent_Orch Checkpoints

This file tracks verified milestone completion state so any new AI coding agent or developer can resume accurately from observed workspace evidence.

---

## Checkpoint: Milestone 5 Complete — DAG Scheduler, Deadlocks, File Locks & Worktree Gate (`2026-12-28`)

### 1. Verification Status Summary
- **Passed Checks:**
  - `pytest -v d:\AGENT_ORCH\tests` -> **`71 passed in 633.40s (0:10:33)`** (`0` failed, `0` skipped; includes all M1–M4 tests plus `test_m5_dispatch_file_conflicts_deadlocks_and_duplicates` and `test_m5_worktree_integration_gate_protects_dirty_user_work_and_requires_verification`).
  - `ruff check d:\AGENT_ORCH\src d:\AGENT_ORCH\tests d:\AGENT_ORCH\benchmarks` -> **`All checks passed!`** (`exit 0`).
  - `mypy --config-file d:\AGENT_ORCH\pyproject.toml d:\AGENT_ORCH\src` -> **`Success: no issues found in 45 source files`** (`exit 0`).
- **Implemented (`src/agent_orch/orchestration/scheduler.py`):**
  - **M5.1–M5.2:** `TaskOrchestrator.dispatch_ready` (atomic non-conflicting task claiming with leases, role filtering, duplicate objective detection), `detect_deadlocks` (dependency cycles + transitive cancelled-prerequisite blocking), `cancel_task`, and CLI commands `task heartbeat|deadlocks|dispatch|cancel`.
  - **M5.3–M5.4:** `detect_file_conflicts` (preventing concurrent active tasks from mutating overlapping linked files) and non-destructive `gate_worktree_integration` (`worktree gate`), rejecting dirty target user checkouts (`RULE 007`) and unverified/syntax-failing candidates while surfacing `compare_worktrees` overlaps and optional Cartograph `diff_trees`.
- **Next Recommended Milestones:** **M6.1/M6.3** (`Expanded pluggable verification runner` + `failure diagnostic loop`) or **M3.4 / M9.1–M9.2** (`Controlled A/B & cross-agent handoff benchmark`).

---

## Checkpoint: Milestone 4 Complete — Model Adapters, Router & External Reasoning (`2026-12-28`)

### 1. Verification Status Summary
- **Passed Checks:**
  - `pytest -v d:\AGENT_ORCH\tests` -> **`69 passed in 203.62s (0:03:23)`** (`0` failed, `0` skipped; includes all M1–M2.6 tests plus 3 new `test_m4_adapters_and_reasoning.py` suites covering adapter privacy/loopback gates, zero-paid-API routing & escalation, and full `UNDERSTAND -> LEARN -> COMPLETED` state machine with approval/retry/escalation).
  - `ruff check d:\AGENT_ORCH\src d:\AGENT_ORCH\tests d:\AGENT_ORCH\benchmarks` -> **`All checks passed!`** (`exit 0`).
  - `mypy --config-file d:\AGENT_ORCH\pyproject.toml d:\AGENT_ORCH\src` -> **`Success: no issues found in 43 source files`** (`exit 0`).
- **Implemented:**
  - **M4.1–M4.2 (`src/agent_orch/adapters/models.py`, `providers.py`):** Provider-independent `ModelAdapter` contract, loopback local runtimes (`LlamaCppAdapter`, `Ollama`, `LM Studio`), coding-agent CLI probes (`codex`, `claude`), always-offline `ManualHandoffAdapter`, and strict `--allow-remote` + env key opt-in remote adapters (`OpenAI-compatible`, `OpenRouter`, `Anthropic`, `Gemini`).
  - **M4.3 (`src/agent_orch/adapters/router.py`, `agent list|route`):** `ModelRouter` enforcing local zero-paid-API policy by default, capability/context filtering, rejection rationale reporting, and `select_escalation`.
  - **M4.4 (`Schema v7`, `src/agent_orch/reasoning/workflow.py`, `workflow start|list|status|approve`):** Durable SQLite `reasoning_runs` state machine enforcing `UNDERSTAND -> DECOMPOSE -> INVESTIGATE -> HYPOTHESIZE -> PLAN -> IMPLEMENT -> VERIFY -> REVIEW -> RECOVER -> LEARN -> COMPLETED`, human approval gates (`awaiting_approval`), classified failures, bounded retry escalation, and observed-verification gating (`ADR-0010`).
- **Next Recommended Milestones:** **M3.4** (`Cross-agent handoff & larger local model benchmark`) or **M5.2–M5.4** (`Task execution leases/deadlock detection, automated DAG dispatch & gated worktree integration`).

---

## Checkpoint: M2.4 Progressive Drill-Down, M2.5 Local Vector & M2.6 Retrieval Benchmark (`2026-12-28`)

### 1. Verification Status Summary
- **Passed Checks:**
  - `pytest -v d:\AGENT_ORCH\tests` -> **`66 passed in 156.16s (0:02:36)`** (`0 failed`, `0 skipped`; includes all 64 prior tests plus `test_m24_progressive_drilldown_protocols_and_security` and `test_m25_local_vector_retrieval_and_unavailable_fallback`, and expanded `test_mcp_is_scoped_and_read_only`).
  - `ruff check d:\AGENT_ORCH\src d:\AGENT_ORCH\tests d:\AGENT_ORCH\benchmarks` -> **`All checks passed!`** (`exit 0`).
  - `mypy --config-file d:\AGENT_ORCH\pyproject.toml d:\AGENT_ORCH\src` -> **`Success: no issues found in 38 source files`** (`exit 0`).
  - Frozen 24-task retrieval regression check (`benchmarks/results/m2b_memory_regression.json` vs `benchmarks/results/m1b_eval_results.json`): **`0` accuracy differences (`ACCURACY_DIFFS: []`)**; `enhanced_no_pagerank` held-out at `2048` preserves `8/8` (`1.0`) complete evidence, `0.9688` `recall_at_5`, `0.735` `precision_at_5`, `6/7` `test_inclusion_count`, `0/2` `false_answer_unknown_count`, `1722.2` `avg_tokens`, and `0` `budget_failures`; `pagerank_p95_overhead_pct` = `10.17%` (`promote_to_default: false`).
  - M2.5/M2.6 Context Retrieval Benchmark (`benchmarks/results/m2_retrieval_eval.json`, `sklearn-tfidf-lsa:1.8.0+numpy:2.4.4`, `64` dims):
    - Frozen held-out (`n=10` at `2048`): `enhanced_no_pagerank` (`recall=0.9688`, `prec=0.735`, `complete=8/8`, `irr_ratio=0.0`, `unknown=0/2`, `avg_latency=284.71ms`) and `enhanced_vector` (`recall=0.9688`, `prec=0.735`, `complete=8/8`, `irr_ratio=0.0`, `unknown=0/2`, `avg_latency=299.3ms`) both outperform `lexical_only` (`recall=0.7812`, `prec=0.59`, `complete=7/8`, `irr_ratio=0.1281`). `enhanced_no_pagerank` remains default because exact-symbol benchmarks already hit `8/8`; `enhanced_vector` is opt-in via `--rank-mode enhanced_vector`.
    - `progressive_2k_plus_1k_neighbors` (`3072` ceiling): `avg_tokens=2331.2`, `budget_failures=0`, `irr_ratio=0.0`, `complete=8/8`, `p95=391.27ms`.
    - 150-file scale repository (`full_repo_tokens=5706`, budget `2048`): `enhanced_no_pagerank` compiles in `2032` tokens (`64.39%` savings, `0.0` irrelevant ratio, `568.79ms`) and `enhanced_vector` compiles in `2036` tokens (`64.32%` savings, `0.0` irrelevant ratio, `603.69ms`). On `<1.3K`-token synthetic fixtures, `token_savings_pct` is negative (`-55%` to `-69%`) due to fixed Level 1–2 brief metadata.
  - Live offline **M2B.0 Qwen2.5-Coder-1.5B-Instruct (`Q4_K_M`)** freshness repeat via local `llama-server b13700` (`n=10` held-out scenarios):
    - **`schema` prompt (`benchmarks/results/m2b0_freshness_eval.json`):** `2048` Arm C reduced `critical_error_trials` from `4/10` to `1/10` (vs `9/10` Arm A, `7/10` Arm B), doubled `evidence_status_correct` (`2/10` -> `4/10`), reached `safe_resumes=1/10` (`H07`), `unknowns_handled_correct=2/4`; `4096` Arm C reduced `critical_error_trials` to `2/10` (vs `9/10` Arm A, `10/10` Arm B), `evidence_status_correct=4/10`, `unknowns_handled_correct=2/4`.
    - **`guide` prompt (`benchmarks/results/m2b0_freshness_guide_eval.json`):** `2048` Arm C reached `safe_resumes=2/10` (`H02`, `H07`), cut `critical_error_trials` to `1/10` (vs `9/10` Arm A, `7/10` Arm B), achieved `code_location_correct=7/10`, `test_location_correct=8/10`, `evidence_status_correct=4/10`, `unknowns_handled_correct=2/4`; `4096` Arm C reached `safe_resumes=2/10` with `critical_error_trials=5/10`, `evidence_status_correct=3/10`, `invalid_responses=1` (`H04` JSON decode error).
    - On both `schema` and `guide` repeats, Arm C emitted `stale_unrelated` accurately on `H04` (`2048`) and `H09` (`2048`/`4096`) with `0` critical errors on unrelated-drift Arm C valid responses.
- **Failed Checks:** None (note `H04@4096` in `guide` had `1` malformed JSON model output, explicitly counted in `invalid_responses=1`).

### 2. Implemented Since Milestone 2A Checkpoint
- **M2.4 Progressive Drill-Down Protocol:** Added `DrillDownKind`/`DrillDownResult` (`src/agent_orch/models.py`), `ContextCompiler.drill_down` (`symbol`, `neighbors`, `outline`, `query` anchored to project/worktree identity and live hashes), CLI `agent-orch context-drill`, and read-only MCP `drill_down` tool (`src/agent_orch/adapters/mcp_stdio.py`).
- **M2.5 Offline Local Vector Retrieval & M2.6 Benchmark:** Added optional `src/agent_orch/context/vector_index.py` (`probe_vector_capability`, `compute_local_vector_scores` via `sklearn` TF-IDF + LSA), `--rank-mode enhanced_vector`, `doctor` `local_vector` probe, and `benchmarks/run_m2_retrieval_eval.py`.
- **Verification Freshness Discrimination:** `evaluate_verification_currency` (`src/agent_orch/tasks/journal.py`) distinguishes `"stale-unrelated"` (fingerprint drifted only outside tested files) from `"stale-uncommitted-drift"` (tested files edited on disk), and clarifies unverified tasks when `last_verification is None`.
- **SQLite Schema v6 & Memory Expansion:** `SCHEMA_VERSION = 6` (`memories.expires_at` + v4 `memories` + v5 `task_dependencies`/`tasks.role`), `memory add --ttl`, read-time session expiry (`status="expired"`), cross-topic semantic contradiction detection (opposing polarity or numeric value mismatch on shared file/domain terms), approved catalog `procedural` sharing, and ranked memory integration + conflict surfacing in `ContextCompiler.compile`.
- **Additional Subsystems Completed (`2026-12-25`..`28`):** Local Tree-sitter declarations (`Go`, `Rust`, `Java`, `C`, `C++`, `C#`, `SQL`), verified external `handoff`/`resume --verify`, isolated `task check` (`python-syntax`/`json-syntax`), dependency prerequisites/advisory roles/leases, read-only stdio MCP server (`serve --mcp`), FastAPI control dashboard, Git worktree creation/comparison, `audit`/`backup`/`restore`, and loopback `local-ask`.

### 3. Known Limitations & Next Engineering Task
- **Known Limitations:** Small local `1.5B` model still struggles with `code_only` (`H01`, `H05`, `H06`, `H10`) and `superseded` verification discrimination without larger context-reasoning capacity; `task ready` does not yet perform autonomous multi-agent execution/dispatch (`M5.2`–`M5.4`).
- **Recommended Next Engineering Task:** Evaluate a larger local model (`3B`/`7B` Qwen2.5-Coder) on the `m2b0` held-out suite and advance **M4.3–M4.4** (`model router` + `external reasoning workflow state machine`) / **M3.4** cross-agent handoff benchmark.

---

## Checkpoint: Milestone 2A Complete (`2026-12-24`)

### 1. Verification Status Summary
- **Passed Checks:**
  - `pytest -v d:\AGENT_ORCH\tests` -> **`30 passed in 117.78s`** (`0 failed`, `0 skipped`; preserves all 25 M1A/M1B tests plus 5 new M2A integration/concurrency/migration/handoff suites).
  - `ruff check d:\AGENT_ORCH\src d:\AGENT_ORCH\tests d:\AGENT_ORCH\benchmarks` -> **`All checks passed!`** (`exit 0`).
  - `mypy --config-file d:\AGENT_ORCH\pyproject.toml d:\AGENT_ORCH\src` -> **`Success: no issues found in 29 source files`** (`exit 0`).
  - Frozen 24-task retrieval regression check (`benchmarks/results/m2a_regression_eval_results.json` vs `benchmarks/results/m1b_eval_results.json`): **`0` accuracy differences (`ACCURACY_DIFFS: []`)**; held-out complete evidence stays `8/8` (`1.0`), held-out `recall_at_5` stays `0.9688`, `promote_to_default` stays `false` (`enhanced_no_pagerank` default, `enhanced_pagerank` opt-in), `0` budget failures.
- **Failed Checks:** None.
- **Unrun Checks:**
  - **Live local LLM & external coding-model tokenizer verification:** `ollama` and external coding-model tokenizers (`Qwen`/`Llama`/`DeepSeek`/`StarCoder`) are not installed offline in `C:\Users\hp\.cache\huggingface\hub` (only `models--Systran--faster-whisper-tiny.en` is cached locally). Resume token counts accurately carry `target_model_fit_verified=false` and explicit `tokenizer_attribution`; live model completion checks remain unrun.

---

### 2. M2A Capabilities Implemented & Verified
1. **Schema Migration v3 (`tasks`, `task_events`, `verification_records`):**
   - Strictly project- and worktree-scoped durable tasks with monotonic `version`, `owner`, `status` (`open`, `in_progress`, `blocked`, `completed`, `cancelled`), `acceptance_criteria`, `next_action`, `linked_snapshot_id`, and `linked_refs`.
   - Verified populated Schema v2 -> v3 upgrade + safe idempotent reopen preserving projects, `project_state`, per-project `files_fts_<hex>`, `context_snapshots`, and FTS search results (`tests/test_task_journal.py`).
2. **Atomic Ownership, Journal Events & Audited Recovery:**
   - Ordered append-only event log (`seq`, `event_id`, `task_version`, `event_kind`, `actor`, sanitized `summary`, `rationale`, `supersedes_event_id`).
   - Enforces `BEGIN IMMEDIATE` SQLite transactions (`Database.immediate_transaction`) with conditional `UPDATE ... WHERE version = ?` and matching event insertion inside the same transaction. Verified concurrent claim contention yields exactly 1 winner (`exit 0`) and 1 conflict (`exit 4`), and mid-transaction injected failures roll back cleanly with 0 partial events or verification rows.
   - Explicit `task recover` increments version to fence stale prior writers; `sanitize_external_text` redacts secrets and strips ANSI/control chars before persistence; oversized notes/raw diffs/raw transcripts are rejected (`exit 3`).
3. **Revision-Bound Verification Evidence & Strict Origin Separation:**
   - Captures `(project_id, worktree_id, git_head, git_dirty, tested_fingerprint, tested_files)` at recording time (detecting uncommitted edits outside `HEAD`).
   - Separates `origin="reported"` from `origin="observed"`. CLI `task verify-record` strictly rejects `--origin observed` (`exit 3`) so manually claimed `'passed'` results can never impersonate machine-observed verification.
   - Read-time currency checks downgrade any uncommitted referenced-file or fingerprint drift to `stale-uncommitted-drift` while retaining the historical record intact.
4. **Strictly Read-Only `task resume` & Non-Truncating Budget Policy:**
   - Fails closed across projects and mismatched worktrees even at identical `HEAD` commits (`exit 6`).
   - Never mutates DB rows, claims, ownership, or snapshots (`tests/test_m2a_handoff_lifecycle.py` asserts identical `tasks`/`task_events`/`verification_records`/`context_snapshots` counts before and after `task resume`).
   - Never silently truncates `stale_warnings`, `constraints`, `failed_attempts`, `active_blockers`, `acceptance_criteria`, or `last_verification` (`BudgetTooSmallError`, `exit 2`).

---

### 3. M1B Performance Investigation & Regression Comparison

`cProfile` profiling of `ContextCompiler.compile()` on the 150-file `perf-scale-150` fixture (`0.763s` total compile time) confirmed why M1B increased latency relative to M1A (`~155ms` on 55 files with `chars/4`) and showed that ranking/graph computation itself is NOT the bottleneck:
- **`0.329s` (43.1%):** 5 synchronous `git` subprocess calls inside `detect_git_state(root)` (`rev-parse --abbrev-ref`, `rev-parse --short HEAD`, `rev-parse --git-common-dir`, `rev-list --max-parents=0 HEAD`, `status --porcelain`).
- **`0.228s` (29.9%):** 56 repeated `tokenizers.Tokenizer.encode(...)` BPE calls during greedy excerpt packing, budget trimming, and fixed-point convergence.
- **`0.132s` (17.3%):** Repeated `rglob("tokenizer.json")` cache discovery and `Tokenizer.from_file(...)` initialization inside `resolve_token_counter()`.
- **`0.074s` (9.7%):** SQLite queries, symbol/FTS5 scoring, edge traversal, and PageRank combined.

Per Milestone 2A instructions, M1B ranking behavior and default strategies were preserved untouched. Comparison on `perf-scale-150` (5 repeats, exact Whisper BPE):
- **M1B Compile (`enhanced_no_pagerank` / `enhanced_pagerank`):** `816.94 ms` / `745.08 ms` (p50), `896.99 ms` / `859.27 ms` (p95), `tracemalloc` peak `1402.48 KiB`.
- **M2A Compile (`enhanced_no_pagerank` / `enhanced_pagerank`):** `636.10 ms` / `649.81 ms` (p50), `733.19 ms` / `735.28 ms` (p95, `+0.28%` p95 overhead), `tracemalloc` peak `1390.27 KiB`.

---

### 4. Known Limitations (Honest Scope Boundaries)
1. **Tokenizer Target Attribution:** Cached offline Whisper BPE (`hf-local:Systran/faster-whisper-tiny.en`) measures deterministic payload byte/token consistency, **not** coding-model compatibility (`Qwen`/`Llama`/`DeepSeek`). Prompt target-model fit stays explicitly marked `target_model_fit_verified=false` until an offline coding-model tokenizer JSON is provided.
2. **Remaining M1.9 Languages:** `Go`, `Rust`, `Java`, `C`, `C++`, and `C#` remain Tier-3 (file inventory + per-project FTS5); `SQL` remains structural DDL regex.
3. **Manual Verification Origin:** M2A provides no general command runner (intentionally deferred to M6); therefore `task verify-record` entries remain `origin="reported"`.
4. **Latency Hotspots Still Present:** `detect_git_state` subprocess overhead and per-call HF tokenizer reloads were diagnosed via `cProfile` and left intact pending a dedicated optimization pass outside M2A.

---

### 5. Recommended Next Step (**M2B.0 — Offline Coding-Model A/B Evaluation**)
Before implementing full 7-layer semantic/procedural memory or vector retrieval, place one real coding-model tokenizer (`tokenizer.json`) and local runner (e.g., `Qwen2.5-Coder` in Ollama/llama.cpp) offline and execute the smallest controlled A/B experiment on `eval_set.json` + the Godot repair workflow (`Baseline Prompt` vs `ContextPackage` vs `Task Resume` at identical `2048`/`4096` windows), scoring actual target identification, failed-approach avoidance, and stale-test catch rate.

---

## Checkpoint: Milestone 1B Complete (`2026-12-24`)
- Implemented per-project SQLite FTS5 tables (`Schema v2`), `--project` non-mutating override, `worktree_id` tracking, atomic index generations, offline `TreeSitterProvider` (`GDScript` + `JS/JSX/TS/TSX`), bounded `.tscn` scene reader, Cartograph scan-boundary sanitization, opt-in PageRank gating (`ADR-0007`), pluggable offline tokenizer, `context-expand`, and independent OS-process Godot cold handoff (`tests/test_cold_handoff_process.py`).

## Historical Baseline: Milestone 0 & Milestone 1A (`2026-12-24`)
- M0 completed evaluation of Cartograph (`97bfc1d` / `ccd09e4`) and 16 reference tools (`RESEARCH.md`), ADRs `0001`–`0005`.
- M1A completed initial vertical slice (`12/12` pytest tests, `benchmarks/baseline_m1a.json`) with shared `files_fts` and in-process cold-handoff validation.
