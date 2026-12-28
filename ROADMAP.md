# Agent_Orch — Development Roadmap

Each milestone is broken into numbered engineering tasks with explicit dependencies, acceptance criteria, and verification commands.

---

## Milestone 0 — Research and Architecture *(Complete)*

| ID | Task | Dependencies | Acceptance Criteria | Verification |
|---|---|---|---|---|
| M0.1 | Research Cartograph (`Rexy-5097/cartograph`) source, CLI, MCP, benchmarks, and license | None | Verified CLI flags, `--json` schema 1.3–1.5, `cartograph-mcp` boundaries, M08 calibration caveats, and `FSL-1.1-ALv2` constraints | `RESEARCH.md` §2 |
| M0.2 | Evaluate LangGraph, AutoGen, OpenHands, Aider, Continue, Cline, Claude Code, Codex, Serena, Mem0, Letta, Graphiti, Tree-sitter, LSP, MCP, Git worktrees | None | Comparative table with strengths, limits, licenses, and integrate/implement/avoid decisions | `RESEARCH.md` §3 |
| M0.3 | Select optimal initial technology stack & define modular monolith architecture | M0.1, M0.2 | `ARCHITECTURE.md` and `docs/adr/ADR-0001..0005` authored | `ARCHITECTURE.md`, `DECISIONS.md` |
| M0.4 | Establish repository structure, project rules, security policy, and agent documentation | M0.3 | Core root docs and `docs/` tree created | `PROJECT_RULES.md`, `SECURITY.md`, `AGENTS.md` |

---

## Milestone 1 — Project Registry and Code Intelligence *(Vertical Slice Active)*

### Phase 1A (Completed — Vertical Slice)
| ID | Task | Dependencies | Acceptance Criteria | Verification | Status |
|---|---|---|---|---|---|
| M1.1 | SQLite WAL + FTS5 persistent store with project-scoped schema and migrations | M0.3 | Foreign-key isolated `projects`, `files`, `symbols`, `edges`, `files_fts`, `context_snapshots` tables | `pytest tests/test_storage_and_registry.py` | Completed |
| M1.2 | Multi-project registry (`init`, `project add/list/use/inspect`, active state, Git metadata) | M1.1 | Immutable UUID project IDs; isolated switching across >=2 repos without data mixing | `pytest tests/test_storage_and_registry.py` | Completed |
| M1.3 | Security-filtered repository discovery & SHA-256 incremental indexing | M1.1 | Respects `.gitignore`, skips secrets/binaries, skips unchanged SHA-256 files, deletes removed files | `pytest tests/test_indexing_and_search.py` | Completed |
| M1.4 | Versioned `CartographAdapter` with capability detection & graceful fallback | M1.3 | Probes `cartograph version --json`, invokes summary/`trace`/`blast`/`match`, maps exit codes, degrades cleanly when missing | `pytest tests/test_cartograph_adapter.py` | Completed |
| M1.5 | Built-in Python AST, JS/TS structural, SQL DDL, and universal FTS5 text indexers + search | M1.3 | Symbol search, exact/FTS5 code search, and file inspection work offline across TS/JS/Py/SQL and unsupported languages | `pytest tests/test_indexing_and_search.py` | Completed |
| M1.6 | Compact Markdown + JSON Context Compiler with token budgets & staleness verification | M1.2–M1.5 | Produces budgeted context package with evidence, provenance, omitted accounting, and detects repo mutation staleness | `pytest tests/test_context_and_handoff.py` | Completed |
| M1.7 | Clean `agent-orch` CLI (`init`, `project`, `index`, `map`, `trace`, `impact`, `search`, `context`, `status`, `doctor`) | M1.1–M1.6 | End-to-end CLI execution with `--json` support and deterministic exit codes | `pytest tests/test_cli.py` | Completed |
| M1.8 | Cold-agent handoff demonstration & retrieval baseline benchmark on >=2 sample repos | M1.6, M1.7 | Unprimed consumer identifies target files, symbols, constraints, and next action; repo mutation invalidates snapshot | `pytest tests/test_context_and_handoff.py` | Completed |

### Phase 1B (Completed — Verification, Isolation & Progressive Retrieval Hardening)
| ID | Task | Dependencies | Acceptance Criteria | Verification | Status |
|---|---|---|---|---|---|
| M1B.1 | Multi-project/worktree session isolation (`--project` non-mutating override, per-project `files_fts_<hex>`, atomic index generations) | M1.1–M1.3 | Concurrent CLI processes isolated; FTS5 BM25 immune to cross-project IDF poisoning; mid-refresh failure leaves prior generation intact | `pytest tests/test_isolation_and_atomicity.py` | Completed |
| M1B.2 | Offline `TreeSitterProvider` (`GDScript`, `JS`/`JSX`, `TS`/`TSX`) + bounded read-only `.tscn` scene reader + Cartograph scan boundary & sanitization | M1.4, M1.5 | Tested GDScript + modern JS/TS/TSX edge cases; `.tscn` `ExtResource` script wiring; no runtime downloads; Cartograph denied paths filtered & ANSI/secrets redacted | `pytest tests/test_treesitter_and_godot.py` | Completed |
| M1.9 | Offline Tree-sitter declarations in Go, Rust, Java, C, C++, C# and SQL | M1.5, M1B.2 | Per-grammar capability checks, line evidence and fallback | `python -m pytest tests/test_treesitter_and_godot.py` | Implemented for declarations |
| M1.10 | Bounded deterministic Personalized PageRank (`enhanced_pagerank` opt-in vs `enhanced_no_pagerank` default) gated on frozen 24-task dev/heldout eval | M1.5, M1.6 | Evaluated across 2K/4K/8K rendered packages + 150-file latency; kept opt-in per Section 7 gate (`8/8` complete both, `-4.20%` p95 diff on final 5-run sample) | `python -m benchmarks.run_m1b_eval` | Completed (Opt-In) |
| M1B.3 | 3-level progressive context packages, pluggable offline HF/estimate token counting (`--reserve-output`, exact serialized count, `budget-too-small`), zero-trust `context-expand`, & fresh-process Godot handoff | M1.6–M1.8 | Fresh independent OS subprocess resolves target/test/risk/next action from 2K brief; rejects mutated cited files and reranks on unrelated drift | `pytest tests/test_tokenizer_and_progressive.py tests/test_cold_handoff_process.py` | Completed |

---

## Milestone 2 — Context Compiler and Persistent Memory

### Phase 2A (Completed — Persistent Task Journal & Safe Resume)
| ID | Task | Dependencies | Acceptance Criteria | Verification | Status |
|---|---|---|---|---|---|
| M2A.1 | SQLite Schema v3 (`tasks`, `task_events`, `verification_records`) with v2->v3 migration & safe reopen | M1B | Preserves existing registry, per-project FTS5 tables, & snapshots cleanly; idempotent reopen | `pytest tests/test_task_journal.py` | Completed |
| M2A.2 | Project/worktree-scoped task lifecycle, ordered journal (`decisions`, `failed-attempts`, `blockers`, `corrections` / `supersedes`), & atomic `BEGIN IMMEDIATE` optimistic concurrency | M2A.1 | Concurrent claims produce 1 winner; mid-transaction crash rolls back with 0 partial events; `recover` fences prior stale writers | `pytest tests/test_task_journal.py` | Completed |
| M2A.3 | Revision-bound verification evidence (`git_head`, `tested_fingerprint`, `tested_files`) & strict `reported` vs `observed` separation | M2A.2 | Uncommitted working-tree drift marks historical pass `stale-uncommitted-drift`; CLI rejects manual `observed` promotion | `pytest tests/test_task_journal.py tests/test_m2a_handoff_lifecycle.py` | Completed |
| M2A.4 | Strictly read-only `task resume` (`Markdown` + `JSON`), non-truncating budget checks, cross-worktree isolation (same `HEAD`), & tokenizer attribution | M2A.3 | Fresh process B safely resumes from Process A without mutating DB state; rejects cross-worktree/project (`exit 6`) and undersized windows (`exit 2`) | `pytest tests/test_m2a_handoff_lifecycle.py` | Completed |

### Phase 2B and memory expansion (in progress)

- M2B.0 verified Qwen2.5-Coder-1.5B-Instruct (`Q4_K_M`, `llama-server`) before and after the verification-freshness fix (`stale-unrelated` vs `stale-uncommitted-drift`). Separating unrelated drift reduced held-out Arm C `2048` `critical_error_trials` from `4/10` to `1/10` on both `schema` and `guide` prompts and doubled `evidence_status_correct` (`2/10` -> `4/10`).
- M2.1 and M2.2 implement seven persistent checkout layers, evidence binding (`file_sha256`, `git_head`), deduplication, read-time drift detection, TTL session expiry (`expires_at`, Schema v6 / `memory add --ttl`), single-topic & cross-topic semantic contradiction detection, and ranked retrieval integration in `ContextCompiler`.
- M2.3 supports approved catalog procedures with independent destination evidence (`memory share`). No free-form sharing.
- M2.4 (Completed): Progressive retrieval protocol — `ContextCompiler.drill_down`, CLI `context-drill` (`symbol`, `neighbors`, `outline`, `query`), and read-only MCP `drill_down` anchored to verified snapshots (`exit 6` mismatch/secret, `exit 7` stale, `exit 2` budget).
- M2.5 (Completed): Optional offline local vector similarity retrieval (`src/agent_orch/context/vector_index.py`, `--rank-mode enhanced_vector` via `sklearn` TF-IDF+LSA when installed) benchmarked cleanly against FTS5+graph (`enhanced_no_pagerank` remains default; `enhanced_vector` matches `8/8` held-out complete evidence with `0/2` unknown false positives).
- M2.6 (Completed): Reproducible Context Retrieval Benchmark (`benchmarks/run_m2_retrieval_eval.py`, `benchmarks/results/m2_retrieval_eval.json`) measuring recall@5, precision@5, irrelevant token ratio (`0.1281` `lexical_only` -> `0.0000` enhanced), and token savings (`64.39%` at `2048` on 150-file scale repository).

---

## Milestone 3 — Universal Context Export and Agent Handoff
- M3.1: Handoff bundle schema (objective, completed work, diffs, decisions, failed attempts, remaining steps, next action). **Implemented with reported progress and hash deltas relative to the last index. Raw patches are excluded.**
- M3.2: Target-specific formatters (`--to codex`, `--to claude`, `--to cline`, `--to generic-local`). **Implemented and tested with CLI fixtures.**
- M3.3: Receiving-agent repository validation check before resuming work (`agent-orch resume --verify`). **Implemented against the same local journal.**
- M3.4: Cross-agent handoff benchmark (Claude -> Codex -> local model continuity).

---

## Milestone 4 — Model Adapters and Reasoning Workflows
- M4.1 (Completed): Provider-independent `ModelAdapter` interface (`src/agent_orch/adapters/models.py`) with explicit context window, tools, structured output, tier, local/remote privacy, and pricing declarations.
- M4.2 (Completed): Local loopback adapters (`LlamaCppAdapter`, `Ollama`, `LM Studio`), coding-agent CLI probes (`codex`, `claude`), always-offline `ManualHandoffAdapter`, and explicit `--allow-remote` opt-in remote adapters (`OpenAI-compatible`, `OpenRouter`, `Anthropic`, `Gemini`) (`src/agent_orch/adapters/providers.py`).
- M4.3 (Completed): Cost/privacy/capability-aware `ModelRouter` supporting `100%` local zero-paid-API mode (`local_only=True` default) and escalation (`src/agent_orch/adapters/router.py`, `agent list|route`).
- M4.4 (Completed): Durable Schema v7 External Reasoning State Machine (`UNDERSTAND -> DECOMPOSE -> INVESTIGATE -> HYPOTHESIZE -> PLAN -> IMPLEMENT -> VERIFY -> REVIEW -> RECOVER -> LEARN -> COMPLETED`, `src/agent_orch/reasoning/workflow.py`) with human-approval gates, hypothesis/alternative tracking, bounded retry escalation, and observed-verification enforcement (`workflow start|list|status|approve`).

---

## Milestone 5 — Task Orchestration and Isolated Execution
- M5.1 (Completed): Durable SQLite DAG task scheduler with role contracts, ready queue, duplicate-objective detection, and automated dispatch (`src/agent_orch/orchestration/scheduler.py`, `task ready|dispatch`).
- M5.2 (Completed): Task leases, heartbeats, cancellation, dependency-cycle / cancelled-prerequisite deadlock detection, and crash recovery (`task heartbeat|deadlocks|cancel|recover`).
- M5.3 (Completed): Git worktree manager for parallel isolated agent edits + active task file-lock conflict detection (`worktree create|compare`, `detect_file_conflicts`).
- M5.4 (Completed): Uncommitted user work protection and non-destructive gated integration workflow (`worktree gate` with Cartograph `diff_trees` + isolated verification).

---

## Milestone 6 — Independent Verification and Recovery
- M6.1: Pluggable verification runner (syntax, compiler, unit/integration tests, typecheck, lint, formatting, dependency/architecture constraints). **Partial. Python and JSON syntax only.**
- M6.2: Strict result classification (`passed`, `failed`, `skipped`, `unavailable`, `inconclusive`) tied to exact commit/tree hash. **Implemented for built-in checks using the visible file fingerprint and Git HEAD when available.**
- M6.3: Failure classifier & bounded `RECOVER` loop with diagnostic evidence injection.

---

## Milestone 7 — MCP Integration and Developer Tools
- M7.1: Scoped `agent-orch serve --mcp` stdio server exposing authorized project context, search, memory, and verification readouts.
- M7.2: Launch-time authorization boundary and secret/path redaction enforcement.
- M7.3: End-to-end integration tests with Claude Code / Codex CLI / IDE clients.

---

## Milestone 8 — Control Dashboard
- M8.1: Local read/control API (`FastAPI` bound strictly to `127.0.0.1` with session token).
- M8.2: React + TypeScript engineering control center (multi-project switcher, architecture graph, task DAG, context inspector, memory explorer, verification & handoff history).
- M8.3: Optional Tauri desktop packaging once core engine is stable.

---

## Milestone 9 — Benchmarking, Optimization, and Hardening
- M9.1: Controlled A/B benchmark harness: Standard coding prompt vs Agent_Orch (identical tasks, models, revisions, budgets).
- M9.2: Small/free local model ablation benchmarks (token usage, pass rate, file identification accuracy, handoff recovery).
- M9.3: Profiling & selective Rust (`PyO3`) optimization only where hotspots are measured.
- M9.4: Backup/restore, audit log verification, and production hardening. **Partial. SQLite snapshots, restore to a new database and consistency checks are implemented.**
