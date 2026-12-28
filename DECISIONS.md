# Agent_Orch — Architecture Decision Ledger

All significant architectural decisions are recorded as immutable ADR documents under [`docs/adr/`](docs/adr/) and summarized below.

| ADR | Date | Status | Decision Summary |
|---|---|---|---|
| [ADR-0001](docs/adr/ADR-0001-modular-monolith-python.md) | 2026-12-24 | Accepted | Build core Agent_Orch as a Python 3.12+ modular monolith with typed interfaces and `asyncio`; defer Rust (`PyO3`) until profiling proves hotspots. |
| [ADR-0002](docs/adr/ADR-0002-sqlite-wal-fts5-storage.md) | 2026-12-24 | Accepted | Use embedded SQLite (WAL + FTS5 + foreign keys) for project registry, incremental file/symbol indices, and search; avoid heavy external DB daemons. |
| [ADR-0003](docs/adr/ADR-0003-cartograph-versioned-adapter.md) | 2026-12-24 | Accepted | Integrate Cartograph strictly through a replaceable, versioned CLI (`--json`) subprocess adapter with capability detection and fallback, isolating its `FSL-1.1-ALv2` license and TS/Python scope. |
| [ADR-0004](docs/adr/ADR-0004-tiered-code-intelligence-and-provenance.md) | 2026-12-24 | Accepted | Combine Cartograph cross-stack intelligence with built-in structural AST/lexer parsers and universal FTS5 file search, labeling every fact `verified`, `heuristic`, or `unknown`. |
| [ADR-0005](docs/adr/ADR-0005-local-first-security-and-untrusted-framing.md) | 2026-12-24 | Accepted | Enforce path confinement, secret-file/token exclusion, zero automatic code execution, and untrusted-data framing in all compiled context packages. |
| `ADR-0006` | Accepted | 2026-12-24 | Per-project FTS5 isolation (`Schema v2`), atomic generation commits, offline Tree-sitter (GDScript + JS/TS/TSX), read-only `.tscn` reader, & Cartograph boundary hardening | [`docs/adr/ADR-0006-per-project-fts5-atomic-generations-and-m1b-intelligence.md`](docs/adr/ADR-0006-per-project-fts5-atomic-generations-and-m1b-intelligence.md) |
| `ADR-0007` | Accepted | 2026-12-24 | Pluggable offline token accounting, exact serialized payload budgeting, and Personalized PageRank opt-in gating (`enhanced_no_pagerank` default) | [`docs/adr/ADR-0007-pagerank-opt-in-gating-and-pluggable-tokenizer.md`](docs/adr/ADR-0007-pagerank-opt-in-gating-and-pluggable-tokenizer.md) |
| `ADR-0008` | Accepted | 2026-12-24 | Project/worktree-scoped task journal (`Schema v3`), atomic `BEGIN IMMEDIATE` claim concurrency, revision-bound verification (`reported` vs `observed`), & read-only safe `task resume` | [`docs/adr/ADR-0008-persistent-task-journal-verification-and-safe-resume.md`](docs/adr/ADR-0008-persistent-task-journal-verification-and-safe-resume.md) |
| [ADR-0009](docs/adr/ADR-0009-evidence-memory-and-handoff.md) | 2026-12-28 | Accepted | Checkout-scoped memory, explicit procedure copies, immutable prerequisites and locally verified handoffs. |
| [ADR-0010](docs/adr/ADR-0010-model-adapters-router-and-reasoning-workflow.md) | 2026-12-28 | Accepted | Provider-independent model/CLI/manual adapters (`M4.1–M4.2`), local-first zero-paid router (`M4.3`), and Schema v7 external reasoning state machine (`M4.4`). |
