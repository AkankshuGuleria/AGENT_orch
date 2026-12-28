# Agent_Orch — Architecture

> **Status** Core operational with selected M2B to M9 features  
> **Architectural Style:** Local-first modular monolith with strict interface boundaries  
> **Primary Runtime:** Python 3.12+ (`asyncio`, typed dataclasses / Pydantic v2) + SQLite (WAL + isolated per-project FTS5, Schema v5) + external adapters (`Cartograph`, `git`, offline `Tree-sitter`)

---

## 1. System Overview

Agent_Orch is an orchestration, memory, and context-intelligence operating system that decouples **project knowledge and verification** from **ephemeral AI chat sessions**.

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                           CLIENT & AGENT SURFACES                          │
│   CLI (agent-orch)  │  Portable Handoffs (MD/JSON)  │  MCP (M7) │ UI (M8)  │
└──────────┬──────────┴───────────────┬───────────────┴─────┬─────┴────┬─────┘
           │                          │                     │          │
           ▼                          ▼                     ▼          ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                         AGENT_ORCH CORE ENGINE                             │
│                                                                            │
│  ┌────────────────────┐  ┌────────────────────┐  ┌──────────────────────┐  │
│  │  Project Registry  │  │  Context Compiler  │  │  Security & Privacy  │  │
│  │  (Multi-repo UUID, │  │  (Token budgets,   │  │  (Path confinement,  │  │
│  │   isolation, state)│  │   ranking, fresh-  │  │   secret exclusion,  │  │
│  │                    │  │   ness & packing)  │  │   untrusted framing) │  │
│  └─────────┬──────────┘  └─────────┬──────────┘  └──────────┬───────────┘  │
│            │                       │                        │              │
│  ┌─────────▼───────────────────────▼────────────────────────▼───────────┐  │
│  │                    Code Intelligence & Provider Hub                  │  │
│  │   CartographAdapter (TS/TSX/Py cross-stack)                          │  │
│  │   Built-in Indexers (Py AST, JS/TS structural, SQL DDL, FTS5 fallback│  │
│  │   Future Providers (Tree-sitter polyglot M1b, LSP M2+)               │  │
│  └─────────────────────────────────┬────────────────────────────────────┘  │
│                                    │                                       │
│  ┌─────────────────────────────────▼────────────────────────────────────┐  │
│  │            Persistent State & Search Store (SQLite WAL + FTS5)       │  │
│  │   projects · files · symbols · edges · context_snapshots · (memory)  │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────────────────┘
           │                                             │
           ▼                                             ▼
  External Binaries (Optional/Isolated)         Local Project Worktrees
  · cartograph.exe (--json)                     · Repo A, Repo B, ...
  · git (status, diff, rev-parse, worktree)
```

---

## 2. Technology Stack Justification

| Layer | Choice | Engineering Justification | Upgrade / Escape Hatch |
|---|---|---|---|
| **Core Runtime** | Python 3.12+ (`asyncio`, `typing`, `pydantic` v2) | Rapid iteration across orchestration, AST/text parsing, subprocess management, and local model/ML ecosystems (`numpy`, `onnxruntime`). Zero build friction for contributors. | Extract hot indexing/graph loops to Rust (`PyO3`/`maturin`) *only* where profiling demonstrates a bottleneck. |
| **CLI & UX** | `typer` + `rich` | Strongly typed subcommands, crisp `--json` machine mode + clean plain/rich human rendering. | Same core service layer powers CLI, MCP, and future FastAPI/Tauri UI. |
| **Persistence & Full-Text Search** | SQLite 3.49 (`WAL` mode + `FTS5` + `foreign_keys=ON`) | Zero-daemon embedded storage; atomic transactions; fast incremental lookups; built-in BM25-ranked `FTS5` full-text search without external search servers. | Vector index (`sqlite-vec` / local `numpy` index) added optionally in M2 without replacing relational ground truth. |
| **Cross-Stack Static Intelligence** | `CartographAdapter` (`cartograph.exe --json`) | Reuses proven Rust cross-language HTTP/Route/ORM/Table analysis with explicit provenance and refusals (`FSL-1.1-ALv2` isolated behind subprocess boundary). | Replaceable by any provider implementing `IntelligenceProvider`. |
| **Fallback / Polyglot Indexing** | Built-in Python `ast` + JS/TS/SQL structural parsers + FTS5 file indexer | Ensures offline operation and immediate utility even when Cartograph is absent or when scanning unsupported languages. | Add `tree-sitter` language packs (Go, Rust, Java, C/C++, C#, GDScript, SQL) in M1b and on-demand LSP in M2+. |
| **Ignore & Secret Filtering** | `pathspec` + deterministic secret path/extension filters | Respects `.gitignore` semantics while unconditionally excluding private keys, `.env*`, credentials, and oversized/binary blobs. | Extend with configurable per-project ignore/allow policies. |

---

## 3. Workspace & Multi-Project Isolation

Agent_Orch maintains a **central workspace state directory** (default `~/.agent_orch/` or overridden via `AGENT_ORCH_HOME` / `--home` for isolated tests and workspaces).

Inside the central database (`workspace.db`), every project is isolated by an immutable `project_id` (UUID4) and canonical root path:
- **Never shares raw source files, symbol indices, or private memories across projects** unless explicitly tagged and authorized as cross-project procedural/global knowledge (Milestone 2).
- Tracks per-project metadata:
  - Immutable `project_id`, unique `slug`/`name`, `root_path`, `created_at`, `updated_at`
  - Technical stack & detected languages
  - Git state (`branch`, `head_commit`, `dirty` status when inside a Git repo)
  - Project instructions & conventions (`AGENTS.md`, `PROJECT_RULES.md`, custom constraints)
  - Indexed file inventory (repo-relative path, SHA-256 content hash, mtime, size, language, tier)
  - Extracted symbols & structural relationships with explicit provenance & confidence class (`verified`, `heuristic`, `unknown`)
  - Context compilation history / snapshots tied to exact repository state fingerprints

---

## 4. Intelligence Layer & Capability Boundary

Every intelligence signal carries an explicit **verification tier** and **provenance**:

| Relationship / Fact Class | Meaning | Examples |
|---|---|---|
| `verified` | Derived directly by deterministic syntax/AST/static resolution with line-level evidence | Python `ast` class/function definition; Cartograph `route-matcher` `0.98` or `orm-resolution` `0.80` edge |
| `heuristic` | Structural pattern match without full semantic/type proof | JS/TS structural regex/lexer export or Express route hint; SQL DDL table reference; filename/FTS5 lexical match |
| `unknown` / `refused` | Explicitly unresolved or ambiguous candidate preserved rather than guessed | Cartograph `ambiguous` / `ClientPrefixUnresolved` / `no_match`; unsupported language file indexed at file/FTS5 level only |

### Language coverage
- **Tier 1 (Cross-Stack / Structural AST):** Python (`ast` + Cartograph), TypeScript & TSX (offline Tree-sitter + Cartograph + `tsconfig.json` `@/*` resolution).
- **Tier 2 (Offline Tree-sitter / Scene Reader / Built-in Structural):** JavaScript & JSX (offline Tree-sitter + fallback), GDScript (offline Tree-sitter + regex fallback), Godot `.tscn` scenes (bounded read-only `ExtResource` script reader), SQL DDL (`create table`/`view`/FK regex).
- **Offline declarations** for Go, Rust, Java, C, C++, C# and SQL use the bundled language pack. Text search remains available without a grammar. SQL retains a structural fallback.

---

## 5. Context Compiler & Staleness Invalidation (M1 Vertical Slice)

The Context Compiler builds the smallest evidence-backed package for a task within a requested token budget (`2048`, `4096`, `8192`, `16384`, `32768`, etc.):

1. **Task Analysis:** Extracts identifiers, file paths, verbs/domain keywords, and query intents from the task prompt.
2. **Multi-Signal Retrieval:**
   - Exact symbol & qualified-name matches
   - SQLite FTS5 BM25 search across file contents & symbols
   - Structural dependency expansion (1–2 hop imports, calls, and Cartograph cross-stack `trace`/`blast` when relevant and available)
   - Project instructions/constraints (`AGENTS.md`, `PROJECT_RULES.md`) and Git dirty/recent context
3. **Deterministic Ranking & Budget Packing:**
   - Scores candidate files, symbols, and excerpts by relevance, dependency distance, evidence quality, and path signal.
   - Packs into sections (`Objective`, `Project State`, `Architecture & Cross-Stack Links`, `Relevant Symbols & Source Excerpts`, `Constraints`, `Verification Commands`, `Omitted / Progressive Retrieval Hints`) strictly respecting `token_budget`.
   - Tracks `estimated_tokens` (explicitly labeled as an estimate via `chars / 4` or tokenizer when configured) and records omitted candidates so a receiving model knows what was left out and what commands/queries fetch more.
4. **Repository State Fingerprint & Invalidation:**
   - Every compiled context package stores a `state_fingerprint` computed from the ordered `(rel_path, sha256)` pairs of indexed project files (plus Git HEAD if available) and the set of referenced file hashes.
   - Any file addition, modification, or deletion changes the repository fingerprint. `agent-orch context verify` / `compile` detects stale packages immediately, identifies which cited files drifted, and prevents an agent from acting on invalidated context.

---

## 6. Module Layout (`src/agent_orch/`)

```text
src/agent_orch/
  __init__.py
  models.py              # Typed domain schemas (Project, FileRecord, Symbol, Edge, ContextPackage, ...)
  storage/
    db.py                # SQLite connection manager (WAL, FTS5, migrations)
    repository.py        # Persistent CRUD & FTS5 queries isolated by project_id
  security/
    filters.py           # Path confinement, secret-file exclusion, untrusted-data framing, redaction
  registry/
    service.py           # Project registration, switching, inspection, git metadata capture
  indexing/
    discovery.py         # Gitignore-aware + security-filtered file discovery & SHA-256 hashing
    python_ast.py        # Stdlib AST symbol/import/call/route extractor
    jsts_structural.py   # Fallback regex JS/TS/JSX/TSX symbol/import/route extractor
    treesitter_provider.py # Offline Tree-sitter provider (GDScript, JS/JSX, TS/TSX) + capability probe
    gdscript_fallback.py # Regex fallback extractor for GDScript when Tree-sitter is absent
    godot_scene.py       # Bounded read-only `.tscn` scene -> `res://` script attachment reader
    sql_structural.py    # Structural SQL DDL extractor
    pipeline.py          # Atomic generation indexing orchestrator, alias/cache resolution, search
  adapters/
    cartograph.py        # Versioned Cartograph CLI adapter with boundary filter & text sanitization
  context/
    tokenizer.py         # Pluggable offline HuggingFace `tokenizers` + labeled `chars_div_4` counters
    pagerank.py          # Bounded deterministic Personalized PageRank (opt-in M1.10 evaluation)
    compiler.py          # 3-level progressive context compiler, zero-trust expand, & verifier
  tasks/
    journal.py           # Project/worktree-scoped task journal, currency checks, & read-only resume
  cli/
    app.py               # Typer CLI entrypoints (`agent-orch --project ...`, `task ...`, etc.)
```

---

## 7. Current extensions and open milestones

- `memory.py` evaluates scoped claims against the discovered inventory. See [ADR-0009](docs/adr/ADR-0009-evidence-memory-and-handoff.md).
- `storage/repository.py` enforces task dependencies in transactions. `storage/backup.py` copies committed SQLite state and checks integrity.
- `tasks/handoff.py` reconstructs portable handoffs. `tasks/verification.py` checks Python and JSON syntax without executing project code.
- `adapters/llama_cpp.py` provides the loopback runner shared by the CLI and offline benchmark.
- The [roadmap](ROADMAP.md) tracks outstanding integration, orchestration, verification, retrieval and dashboard work.
  