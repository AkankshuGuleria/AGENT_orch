# Changelog

All notable changes to Agent_Orch are documented in this file.

## Unreleased 2026-12-28

- Added local declaration extraction for seven grammars (`Go`, `Rust`, `Java`, `C`, `C++`, `C#`, `SQL`), stricter discovery, freshness checks and tokenizer handling.
- Added checkout-scoped memory (`Schema v4`), role-filtered task prerequisites (`Schema v5`), memory TTL expiry (`expires_at`, `Schema v6`, `--ttl`), semantic contradiction detection, active-memory retrieval ranking integration in `ContextCompiler`, verified handoffs, isolated syntax checks, workspace backups, journal audits, worktree management, stdio MCP server, and FastAPI control dashboard.
- Fixed verification freshness conflation (`stale-unrelated` vs `stale-uncommitted-drift`) and repeated live Qwen2.5-Coder-1.5B-Instruct (`Q4_K_M`) M2B.0 evaluation (`m2b0_freshness_eval.json`, `m2b0_freshness_guide_eval.json`), reducing `2048` Arm C `critical_error_trials` from `4/10` to `1/10` on both prompt styles while keeping `0` accuracy regressions on the frozen 24-task retrieval suite (`m2b_memory_regression.json`).
- Added M2.4 progressive drill-down (`ContextCompiler.drill_down`, CLI `context-drill`, read-only MCP `drill_down`), M2.5 optional local TF-IDF+LSA vector ranking (`vector_index.py`, `--rank-mode enhanced_vector`, `doctor` probe), and M2.6 retrieval/token-efficiency benchmark (`run_m2_retrieval_eval.py`, `m2_retrieval_eval.json`: `0.0` irrelevant ratio and `64.39%` token savings on 150-file scale repository).
- Implemented Milestone 4 (`M4.1–M4.4`, `Schema v7`, `ADR-0010`): provider-independent `ModelAdapter` contract, loopback local/CLI/manual/opt-in remote adapters, zero-paid-API `ModelRouter` (`agent list|route`), and durable `ReasoningWorkflowEngine` (`UNDERSTAND -> LEARN`, `workflow start|list|status|approve`).
- Implemented Milestone 5 (`M5.1–M5.4`): `TaskOrchestrator` (`src/agent_orch/orchestration/scheduler.py`) for role-aware ready-queue dispatch, dependency-cycle/cancelled-task deadlock detection, duplicate objective detection, active file-lock collision avoidance, lease heartbeats (`task heartbeat|deadlocks|dispatch|cancel`), and non-destructive dirty-user-worktree/verification integration gates (`worktree gate`).
- Schema migrations 4, 5, 6, and 7 preserve older workspace data. Refresh existing indexes to apply stricter file exclusions.

## [0.1.0-m2a] - 2026-12-24

### Milestone 2A — Persistent Task Journal, Revision-Bound Verification & Safe Resume
- **Schema Migration v3 (`tasks`, `task_events`, `verification_records`):**
  - Added project- and worktree-scoped durable tasks with monotonic optimistic `version`, ownership locks, acceptance criteria, and initial next actions (`ADR-0008`), preserving existing v2 registry, per-project `files_fts_<hex>`, and snapshots cleanly across idempotent reopens.
  - Added append-only ordered journal events supporting decisions with rationales, failed attempts, blockers, corrections/superseding links (`supersedes_event_id`), evidence linking, and sanitization against secrets, ANSI escapes, raw diffs, and transcripts.
- **Atomic Ownership & Abandoned Claim Recovery:**
  - Added SQLite `BEGIN IMMEDIATE` multi-process write transactions (`Database.immediate_transaction`) with conditional `WHERE version = ?` updates and transactional rollbacks.
  - Added `agent-orch task create|list|show|claim|release|recover|note|update|evidence|verify-record|history|resume` CLI commands.
  - Added explicit audited `task recover` incrementing task version to fence stale prior writers.
- **Revision-Bound Verification Currency & Read-Only Resume:**
  - Bound `verification_records` to `(project_id, worktree_id, git_head, git_dirty, tested_fingerprint, tested_files)` while strictly separating `reported` claims from `observed` evidence (CLI rejects manual promotion to `observed`).
  - Implemented read-only `task resume` (`Markdown` + compact `JSON`) revalidating snapshots and historical test currency against uncommitted working-tree drift, enforcing cross-worktree isolation even at identical `HEAD` (`exit 6`), forbidding silent truncation of critical warnings (`exit 2`), and explicitly reporting tokenizer attribution (`target_model_fit_verified`).
  - Profiled M1B retrieval compile latency (`cProfile` breakdown on `perf-scale-150`: 5x `git` subprocess calls `329ms`, uncached HF tokenizer load `132ms`, 56x BPE encodes `228ms`) while leaving M1B ranking defaults untouched.

## [0.1.0-m1b] - 2026-12-24

### Milestone 1B — Isolation, Structural Coverage, Exact Budgeting & Cold-Handoff Validation
- **Project/Session Isolation & Atomic Indexing (`Schema v2`):**
  - Migrated shared `files_fts` to per-project `files_fts_<32hex>` FTS5 tables (`ADR-0006`) eliminating cross-project BM25 IDF poisoning.
  - Added immutable `repo_identity` + per-checkout `worktree_id` tracking and non-mutating `--project <slug|id>` CLI selectors.
  - Added single-transaction atomic generation commits (`commit_index_generation`) with failure rollback/recording (`last_index_status='failed'`) preserving prior generations.
  - Cache-keyed incremental indexing (`cache_meta`) by parser signatures, config fingerprints (`tsconfig.json`, `project.godot`, `.gitignore`), and Cartograph commit.
- **Offline Structural Intelligence (`M1.9` Partial):**
  - Added optional `TreeSitterProvider` (`tree-sitter==0.27.0`, `tree-sitter-javascript==0.25.0`, `tree-sitter-typescript==0.23.2`, bundled offline `tree-sitter-language-pack==0.13.0`) covering **GDScript** and **JS/JSX/TS/TSX** with syntax-error diagnostics and regex fallbacks. Deferred Go/Rust/Java/C/C++/C#/SQL Tree-sitter support explicitly.
  - Added bounded read-only `.tscn` scene reader linking `ExtResource` `res://` attachments to scripts (`attaches-script`), plus TS `@/*` alias resolution and `search_symbols` noise cleanup.
  - Added Cartograph scan-boundary filtering (`allowed_files`, `is_secret_path`, `ensure_within_root`) and ANSI/secret sanitization (`sanitize_external_text`).
- **3-Level Context Engine, Exact Tokenizer & Opt-In PageRank (`M1.10`):**
  - Structured packages into 3 levels with `user-supplied-notes` framing, `--explain` traces, compact JSON serialization (`serialized_json`), and `ev:...` `context-expand` CLI command hardened against path/hash tampering and stale refs.
  - Added pluggable offline HuggingFace `tokenizers` (`hf-local:...`) + `chars_div_4` counters, `--reserve-output`, and structured `budget-too-small` errors (`exit 2`).
  - Evaluated bounded deterministic Personalized PageRank (`enhanced_pagerank`) across 24 frozen tasks and 150-file latency runs; kept **`enhanced_no_pagerank`** default (`ADR-0007`) with `--rank-mode enhanced_pagerank` opt-in.
  - Verified fresh-process OS handoff lifecycle on an offline Godot repair fixture.

## [0.1.0-m1] - 2026-12-24

### Milestone 0 & Milestone 1A (Vertical Slice)
- Completed M0 research (`RESEARCH.md`), ADRs `0001`–`0005`, SQLite WAL+FTS5 store, multi-project registry, security discovery/redaction, versioned `CartographAdapter`, built-in Python AST/regex JS-TS/SQL extractors, baseline context compiler, and CLI.
