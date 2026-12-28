# Agent_Orch — Engineering Research Report (Milestone 0)

> **Status:** Complete for Milestone 0 baseline  
> **Scope:** Evaluation of reference agent frameworks, code-intelligence engines, memory systems, and foundational protocols prior to implementing Agent_Orch.  
> **Verification Standard:** All Cartograph findings below were verified directly against the cloned `Rexy-5097/cartograph` source repository (HEAD `97bfc1d`) and the locally installed `cartograph.exe` binary (`0.1.0`, spec `V3`, milestone `M17`, commit `ccd09e4`). All external framework findings reflect current official repositories and documentation.

---

## 1. Executive Summary

No single existing tool solves the core Agent_Orch problem: **maintaining persistent, evidence-backed, transferable engineering context across multiple projects, multiple coding agents, and varying model sizes—while running local-first on ordinary developer laptops.**

Existing ecosystems split into disconnected silos:
- **Orchestrators** (LangGraph, AutoGen) manage control flow or chat turns, not codebase architecture or cross-IDE context portability.
- **Coding agents** (OpenHands, Aider, Continue, Cline, Claude Code, Codex CLI) either couple context to a single session/IDE, require heavy Docker sandboxes, or rely on unverified Markdown memory banks without hash-based staleness invalidation.
- **Memory layers** (Mem0, Letta, Graphiti) focus on conversational personalization or require LLM extraction pipelines and external graph/vector servers, rather than binding engineering knowledge to exact repository revisions and static evidence.
- **Architectural intelligence** (Cartograph) delivers exceptional, proof-backed cross-stack static analysis for TypeScript/Python, but intentionally restricts itself to static architectural graphs without multi-project memory, task orchestration, model routing, or non-TS/Python languages.

**Core Architectural Conclusion:** Build **Agent_Orch** as a lean, local-first **modular monolith in Python 3.12 + SQLite (WAL + FTS5)** that integrates **Cartograph** via a replaceable versioned adapter, combines **Aider-style token-budgeted symbol compression** with **hash/commit-verified memory & context invalidation**, and exposes portable Markdown/JSON context packages (plus future MCP/CLI/API surfaces) usable by any model or autonomous coding agent.

---

## 2. Primary Reference Analysis: Cartograph

**Repository:** `https://github.com/Rexy-5097/cartograph`  
**Verified Binary:** `cartograph 0.1.0` (`specification V3`, `milestone M17`, commit `ccd09e4`, target `x86_64-pc-windows-msvc`)  
**Repo HEAD Inspected:** `97bfc1d`  
**License:** `FSL-1.1-ALv2` (Functional Source License 1.1; free for internal work/home use, modification, and non-competing redistribution; converts to `Apache-2.0` 2 years after each version's release). Note: vendored `agentos/` process folder is `MIT`.

### 2.1 Architecture & Crate Topology
Cartograph enforces strict core/client separation (`ADR-0001`):
- `cartograph-core`: Domain model (`Node`, `Edge`, `Evidence`, `Provenance`, `Confidence`, `Secret`). Has zero Cartograph dependencies. Every `Edge` requires `source`, `target`, `kind`, `confidence`, `provenance`, `evidence`, `file`, and `line`.
- `cartograph-graph`: `petgraph::StableDiGraph` wrapper (hidden behind Cartograph's own API), traversal (`trace`), reverse bottleneck reachability (`blast`), and cross-tree structural `diff` using stable `(kind, name, file)` identity.
- `cartograph-parser`: `tree-sitter` extractors (`tree-sitter-typescript` v0.23 and `tree-sitter-python` v0.25) producing syntactic observations (`Import`, `Symbol`, `CallSite`, `HttpObservation`, `RouteObservation`), never resolved edges.
- `cartograph-resolver`: Cross-language join engine: URL canonicalization, restricted symbolic string evaluation (imported constants, templates, client `baseURL` tracking), route matching (FastAPI, Flask, Django `urlpatterns`), and ORM resolution (SQLAlchemy, Django ORM).
- `cartograph-pipeline`: Shared orchestration sequence (`discovery -> parse -> normalize -> resolve -> graph -> map`) used identically by CLI, Desktop, and MCP.
- Clients: `cartograph-cli` (`cartograph.exe`), `cartograph-mcp` (stdio MCP server using `rmcp` + `tokio`), and `desktop/` (Tauri v2 + React + Graphology + Sigma.js v3).

### 2.2 Verified CLI & MCP Interfaces
Observed directly via `cartograph --help`, `crates/cartograph-cli/src/main.rs`, `crates/cartograph-mcp/src/server.rs`, and `docs/architecture/cartograph-output-1.5.schema.json`:

| Surface | Commands / Tools | Notes |
|---|---|---|
| CLI (`cartograph.exe`) | `<PATH>` (summary), `trace <SYMBOL>`, `blast <SYMBOL>`, `diff <BEFORE> <AFTER>`, `parse <PATH>`, `normalize <PATH>`, `match <PATH>`, `version` | Supports `--json` (schemas `1.3`, `1.4` with `--exclude-tests`, `1.5` with `trace` truncation/stops & `diff` parsing), `--strict`, `-v/-vv`. Exit codes: `0` success, `2` usage, `3` input/path, `4` analysis, `5` symbol not found, `6` ambiguous symbol, `7` partial (`--strict`). |
| MCP (`cartograph-mcp`) | `map`, `trace`, `blast`, `diff` | Separate binary (`crates/cartograph-mcp`, not compiled into `cartograph.exe`). Stdio transport only. Launch-time argv authorization (`--repository`, `--repository-identity`) cannot be widened at runtime. |

### 2.3 Strengths
1. **Epistemic Rigor:** Refuses to guess. Distinguishes *observed*, *resolved*, and *refused* (`ambiguous`, `no_match`, `unsupported`). Ambiguous matches produce **zero** edges and report candidates explicitly.
2. **Evidence & Provenance First:** Every edge carries structural evidence without leaking raw source snippets into the evidence string.
3. **Versioned Machine Contract:** `--json` schema `1.3`–`1.5` guarantees structured error envelopes even on failure (except usage errors exiting `2`).
4. **Local-First & Zero-LLM Graph Policy:** `ADR-0007` strictly bans LLMs from constructing or mutating the dependency graph.
5. **Governance & Checkpoints:** Clean ADR discipline, deterministic quality gates, and honest measurement reporting (`docs/benchmarks/m08-report.md`).

### 2.4 Verified Limitations & Constraints
1. **Narrow Language Coverage:** Parses **only TypeScript, TSX, and Python** (`.ts`, `.tsx`, `.mts`, `.cts`, `.py`, `.pyi`). Zero support for JavaScript backends (Express/Hono), Go, Rust, Java, C/C++, C#, GDScript, or SQL DDL/queries.
2. **Framework & Pattern Gaps:** No DRF routers (`router.register`), no `session.query(Model)` / `select(Model)` / raw SQL linking, no OpenAPI spec parsing yet, no class-based-view HTTP method dispatch, and runtime-configured `baseURL` clients (`import.meta.env.VITE_API_URL`) are refused.
3. **No Persistent Incremental CLI/MCP Caching:** M15 checkpoints note that Airflow analysis takes ~267.6s cold / ~31.7s warm, and CLI/MCP rebuild the graph per invocation without cross-process persistence.
4. **Uncalibrated Confidence Scores:** M08 calibration showed 7 discrete priors (`0.64`–`0.98`) with ECE `0.182` and **24.9% (3,711 / 14,932) of edges unverifiable** by independent static tooling. Confidence must never be treated as a probability.
5. **License Boundary (`FSL-1.1-ALv2`):** Cartograph cannot be resold inside a competing architecture-mapping product for 2 years per release, and should not be statically linked/forked into Agent_Orch's core. Invoking it as an **external, optional, replaceable adapter** keeps Agent_Orch cleanly decoupled and permissively licensable.
6. **Single-Repo Scope:** `cartograph-mcp` strictly authorizes one repository identity per process and holds no memory, tasks, model routing, or cross-session state.

### 2.5 Integration Decision for Cartograph
- **Integrate via Adapter:** Wrap `cartograph.exe` (`--json`) behind `CartographAdapter` with explicit version/capability probing (`cartograph version --json`) and graceful degradation when absent or when scanning unsupported languages.
- **Adopt Patterns:** Evidence/provenance discipline, explicit refusal/ambiguity reporting, repo-relative paths in serialized outputs, `ADR` + `CHECKPOINTS.md` governance.
- **Do Not Vendor `crates/` or `FSL-1.1-ALv2` Code:** Keep Cartograph strictly external and replaceable.

---

## 3. Comparative Evaluation of Reference Projects & Technologies

| Project / Tech | License | Core Architecture | Key Strengths | Key Limitations / Risks | Agent_Orch Decision |
|---|---|---|---|---|---|
| **Cartograph** (`Rexy-5097`) | `FSL-1.1-ALv2` (`agentos/`: `MIT`) | Rust core (`tree-sitter` + cross-stack resolver + `petgraph`), CLI `--json`, `cartograph-mcp`, Tauri desktop | Cross-language TS↔Py↔ORM proof-backed edges, explicit refusals, local-first, zero-LLM graph | TS/TSX/Python only; no JS backends/Go/Rust/SQL/etc.; cold latency on huge repos; no memory/orchestration | **Integrate** via versioned external CLI adapter + graceful fallback |
| **LangGraph** (`langchain-ai/langgraph`) | `MIT` | Stateful directed/cyclic graph engine with node checkpointing | Predictable control flow, cycles/retries, human-in-the-loop interrupts, resumable checkpoints | LangChain coupling, state dict bloat over long runs, steep boilerplate for dynamic task DAGs | **Independently implement** lightweight SQLite-backed workflow state machine in Python `asyncio` |
| **AutoGen / AG2** (`microsoft/autogen`) | `MIT` | Conversational actor message-passing & group chat managers | Rapid prototyping of multi-persona debates & emergent collaboration | Original MS AutoGen in maintenance mode (consolidating to MS Agent Framework); runaway token costs; non-deterministic loops | **Avoid** unstructured conversational loops; use deterministic task DAG & bounded review stages |
| **OpenHands** (`All-Hands-AI/OpenHands`) | `MIT` | Event-stream runtime + containerized Docker sandbox + browser/bash | Strong end-to-end autonomous SWE execution & safety isolation | Heavyweight Docker dependency; high token burn & latency; poor fit for lightweight local multi-repo laptop workflow | **Adopt pattern** (immutable event/audit stream + optional sandbox runner in M5/M6); **avoid** mandatory Docker |
| **Aider & Repomap** (`Aider-AI/aider`) | `Apache-2.0` | Git-native REPL + `tree-sitter` symbol graph + Personalized PageRank + binary-search token budget | Extraordinary token compression; surgical diffs; fast local CLI workflow | Single-repo pair programming only; no persistent episodic memory, multi-agent DAG, or cross-stack HTTP/ORM tracing | **Independently implement** PageRank/dependency-weighted context packing under strict token budgets (M1–M2) |
| **Continue** (`continuedev/continue`) | `Apache-2.0` | IDE extension + `@` context providers + `.continuerules` + LanceDB local RAG | Clean modular context-provider UX; provider-agnostic local/remote LLM support | IDE-coupled; embedding RAG misses structural edges & staleness tracking | **Integrate as client** (via portable packages / future MCP); adopt explicit context-provider interface |
| **Cline** (`cline/cline`) | `Apache-2.0` | IDE/CLI agent with Plan/Act modes, Markdown Memory Bank, MCP, shadow-Git checkpoints | Plan/Act safety separation; reversible shadow-Git snapshots; popularized project memory banks | Markdown Memory Bank lacks automated hash/commit staleness detection, conflict checks, or evidence provenance | **Adopt patterns** (Plan/Act separation, reversible checkpoints, portable context exports); upgrade memory with SQLite evidence |
| **Claude Code** (`anthropics/claude-code`) | Proprietary / Commercial | Terminal agent runtime with hierarchical `CLAUDE.md`, isolated subagents, auto-compaction, MCP | Strong subagent isolation & MCP adoption; hierarchical instruction layering | Closed-source; Anthropic vendor lock-in; lossy conversation compaction across limits | **Integrate as external agent** via portable Markdown/JSON handoffs & MCP; never couple core |
| **OpenAI Codex CLI** (`openai/codex`) | `Apache-2.0` | Rust core + thin TS launcher; OS-enforced `sandbox_mode` + orthogonal `approval_policy`; `AGENTS.md` | Cleanest separation of OS sandbox vs human approval policy; native headless `codex exec`; `AGENTS.md` | Stateless across conversations/limits without external memory/context system | **Integrate as external agent & CLI adapter** (M3/M4); adopt `AGENTS.md` & sandbox/approval split |
| **Serena** (`oraios/serena`) | App: `GPL-3.0-or-later`; `solidlsp`: `MIT` | MCP server exposing symbol-level operations backed by SolidLSP (40+ langs) or JetBrains | Fine-grained symbol lookup/edit saves tokens over raw `grep` | **GPL-3.0 copyleft** on main app; running multiple LSP servers per worktree consumes heavy RAM | **Avoid** GPL-3.0 app; later evaluate MIT `solidlsp` or on-demand LSP JSON-RPC clients (M2+) |
| **Mem0** (`mem0ai/mem0`) | `Apache-2.0` | Extraction-first hybrid vector + graph memory API | Easy personalization/preference extraction across chat turns | Relies on LLM extraction per turn; weak code-revision binding; vector sync staleness | **Avoid** LLM-extracted blobs as source of truth; repository evidence must outrank summaries |
| **Letta (MemGPT)** (`letta-ai/letta`) | `Apache-2.0` | OS-inspired virtual memory paging (Core RAM blocks + Recall/Archival disk) with self-editing tools | Principled tiered memory taxonomy | Self-editing memory tools add latency/tokens and fail reliably on small/free local models | **Adopt tiered taxonomy** (Working..Global), **avoid** delegating memory mutation to weak models |
| **Graphiti** (`getzep/graphiti`) | `Apache-2.0` | Bi-temporal knowledge graph (valid-time vs transaction-time) over Neo4j/FalkorDB | Clean resolution of contradicting/evolving facts over time | Expensive LLM entity extraction + mandatory external graph DB daemon (Neo4j/FalkorDB) | **Adopt bi-temporal & invalidation metadata** (`commit_sha`, `file_hash`, `verified_at`, `invalidated_at`) inside SQLite |
| **Tree-sitter** (`tree-sitter`) | `MIT` | Incremental, error-tolerant C/Rust AST parser with Python/Rust bindings | Sub-millisecond incremental parsing; survives syntax errors; 40+ language grammars | Syntactic only; no cross-file type inference or HTTP/ORM linking | **Integrate** via Cartograph now + direct Python `tree-sitter` language packs in M1b/M2 |
| **LSP** (Language Server Protocol) | `MIT` / Server-dependent | Standardized JSON-RPC protocol to language compilers (`pyright`, `tsserver`, `rust-analyzer`, `gopls`) | Ground-truth types, definitions, references, compiler diagnostics | Heavy RAM/CPU, slow cold start, tricky multi-worktree buffer sync | **Defer to M2+** as on-demand semantic verifier/enricher; never mandatory at startup |
| **MCP** (Model Context Protocol) | `MIT` (SDKs) | JSON-RPC stdio/HTTP client-server standard for AI tools & resources | Universal interop with Claude Code, Codex, Cline, Continue, Cursor | Tool proliferation bloats small-model context; requires strict session/path authorization | **Implement in M7** with small, tightly-scoped authorized toolset (modeled on Cartograph MCP) |
| **Git Worktrees** | `GPL-v2` (invoked via `git` CLI) | Multiple checked-out working trees sharing one `.git` object store | Zero-copy-ish repo isolation for parallel agent edits; preserves user working tree | Logical semantic conflicts still require verification & merge discipline | **Adopt in M5** for parallel task isolation + `cartograph diff` integration |

---

## 4. Key Architectural Principles Derived from Research

1. **Deterministic Context Before Agent Loops:** Small and free models fail primarily due to missing dependencies, noisy context, and stale instructions—not lack of chain-of-thought verbosity. Putting deterministic structural extraction, dependency traversal, and FTS5/exact search *outside* the LLM loop reduces token waste and improves reliability across all model tiers.
2. **Evidence Beats Summaries (Always):** Unlike Mem0 or Markdown Memory Banks, every indexed fact, memory entry, and context package in Agent_Orch must bind to repository paths, line ranges, content SHA-256 hashes, or Git commit SHAs—and automatically flag or invalidate when repository files change.
3. **Avoid Framework & Daemon Bloat:** Requiring Docker (OpenHands), Neo4j (Graphiti), or LangChain (LangGraph) violates local-first laptop efficiency. SQLite (WAL + FTS5) + Python 3.12 `asyncio` + subprocess adapters (`git`, `cartograph`) deliver a zero-daemon, zero-GPU, zero-paid-API foundation.
4. **License & Vendor Hygiene:** Keeping Cartograph (`FSL-1.1-ALv2`) behind a replaceable subprocess/JSON adapter and avoiding GPL-3.0 code (Serena app) keeps Agent_Orch clean, extensible, and safe for arbitrary internal or commercial integration.
5. **Progressive Retrieval & Token Budgets:** Rather than dumping whole repositories, compile structured packages sized to explicit budgets (`2K`, `4K`, `8K`, `16K`, `32K+`) with omitted-item accounting so models know *what was left out* and how to fetch more on demand.

---

## 5. Milestone 1B Architectural Reference Comparison

Evaluated nine reference designs before implementing M1B improvements, keeping Agent_Orch's SQLite + Python modular monolith without introducing extra orchestration frameworks:

| Reference | Core Idea Examined | What Agent_Orch Adopted / Adapted in M1B | What Agent_Orch Avoided |
|---|---|---|---|
| **[Agent OS](https://github.com/buildermethods/agent-os)** | Task-specific engineering rules & standards injected upfront | Level-1 `Constraints` extracted from repo rule docs (`PROJECT_RULES.md`, `AGENTS.md`) framed as untrusted project guidance alongside user-supplied `--prior-decision` notes | Heavy prompt-template chains overriding repo truth |
| **[Aider RepoMap](https://aider.chat/docs/repomap.html)** | Graph-ranked file/signature map (`PageRank` / PageRank-seeded structural inventory) bounded to token budgets | Built-in bounded `compute_personalized_pagerank` + compact Level-2 file inventory with function/class signatures (`RankedFileEntry`); kept PageRank opt-in per Section 7 benchmark gate | Treating PageRank as unconditionally superior without held-out proof |
| **[GitNexus](https://github.com/nxpatterns/gitnexus)** | Dependency tracing, reverse impact, and symbol-anchored call graphs | Preserved multi-hop edge tracing (`trace`/`impact`) combining Cartograph cross-stack edges, TS/JS imports/calls, `.tscn` scene->script edges, and Python AST edges | Cloud/hosted graph infra before profiling local SQLite |
| **[OpenViking L0/L1/L2 Layers](https://github.com/volcengine/OpenViking/blob/main/docs/en/concepts/03-context-layers.md)** | Progressive 3-layer context abstraction (brief summary -> structured index -> detailed excerpts) | Adopted 3-level `ContextPackage` (`Level 1` brief & state -> `Level 2` ranked paths/signatures/edges -> `Level 3` minimal excerpts + `ev:...` `context-expand` refs) | Requiring an external vector DB or daemon server |
| **[Entire Skills / Handoff](https://github.com/entireio/skills)** | Explicit handoff packets capturing decisions, failed attempts, and acceptance checks | Added explicit `TaskNotes` (`source="user-supplied-notes"`) + `context-verify` intersecting-vs-unrelated staleness checks for cross-agent cold handoff | Implicit unverified trust in historical agent summaries |
| **[Beads](https://github.com/gastownhall/beads)** | Deterministic issue/task ownership and identity boundaries | Informed non-mutating `--project` CLI overrides, immutable `repo_identity`, and per-checkout `worktree_id` tracking; full task ownership journal recommended for M2 | Full multi-agent issue scheduler prematurely in M1B |
| **[Agent Orchestrator](https://github.com/OrchestratorInc/agent-orchestrator)** | Worktree isolation across concurrent sessions/agents | Differentiated `repo_identity` vs `worktree_id` across concurrent Git checkouts sharing history (`test_two_worktrees_same_revision_different_uncommitted_changes`); concurrent CLI isolation verified | Autonomous agent spawning before M5 |
| **[SQLite FTS5 BM25](https://www.sqlite.org/fts5.html#the_bm25_function)** | Corpus-wide IDF computation inside a single FTS5 virtual table | Verified cross-project IDF poisoning in memory and migrated Schema v2 to strict per-project `files_fts_<32hex>` virtual tables | Keeping shared FTS5 table with post-match `project_id` filtering |
| **[Cartograph](https://github.com/Rexy-5097/cartograph)** | Versioned CLI analyzer (`spec V3`, `1.2`–`1.5`) for TS/TSX/Python cross-stack graphs | Retained versioned adapter; added strict output path confinement against `.gitignore`/secrets and ANSI/secret sanitization before storage | Trusting raw external CLI paths/strings or hardcoding Cartograph availability |
