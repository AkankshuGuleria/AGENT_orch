# Agent_Orch

**A local-first Agent Operating System for software engineering.**

Agent_Orch preserves accurate, evidence-backed engineering context across multiple projects, AI models, IDE assistants, and autonomous CLI agents—so switching agents, hitting context limits, or returning weeks later never forces you to re-explain a codebase.

---

## Current status

Schema v7 adds durable external reasoning workflows (`reasoning_runs`) on top of v6 memory TTL expiry, v5 task dependencies/roles, and v4 evidence-bound checkout memory.
See [the current checkpoint](CHECKPOINTS.md) for measured results and open milestones.

### What Works Today
- **Multi-Project & Worktree Isolation (SQLite Schema v2):** Register multiple repositories with immutable `project_id`, Git `repo_identity`, and per-checkout `worktree_id`. Dedicated per-project SQLite FTS5 tables (`files_fts_<32hex>`) prevent cross-project BM25 IDF leakage, atomic single-transaction index generations (`commit_index_generation`) protect against mid-refresh corruption, and `--project <slug|id>` overrides target a project without mutating persistent `active_project` state.
- **Offline Structural & Cross-Stack Code Intelligence:**
  - **Python:** Stdlib `ast` (`verified` classes, functions, methods, imports, routes) + optional `CartographAdapter`.
  - **Web (`JS`, `JSX`, `TS`, `TSX`):** Offline `TreeSitterProvider` (multiline functions, imports/exports, aliases, duplicate overloads, syntax error diagnostics, `tsconfig.json` `@/*` alias resolution) + regex fallback + optional `CartographAdapter` (TS/TSX/Python).
  - **Godot (`GDScript`, `.tscn`):** Offline Tree-sitter GDScript extraction (`class_name`, `extends`, signals, functions, literal `res://` refs, fallback regex) + bounded read-only `.tscn` scene reader resolving `ExtResource` script attachments (`attaches-script`) without launching Godot.
  - **Go, Rust, Java, C, C++, C# and SQL** use locally bundled Tree-sitter grammars for declaration indexing. SQL references are heuristic. Missing grammars fall back to text search or structural SQL. Check installed capabilities with `agent-orch doctor --json`.
- **Security-Hardened External Boundaries:** Cartograph outputs and file inspections are filtered against `.gitignore`, secret paths (`.env`, `*.pem`, `*.key`, credentials), and root confinement; ANSI/control escapes and secret literals are sanitized before persistence.
- **3-Level Progressive Context Engine:** Produces `Level 1` brief & decision state (distinguishing `user-supplied-notes` from verified code evidence), `Level 2` ranked file inventory/signatures/dependency links, and `Level 3` minimal redacted excerpts plus stable `ev:...` `context-expand` references (`Markdown` and compact tool `JSON`).
- **Pluggable Offline Token Accounting:** Counts the **final serialized payload** using cached offline HuggingFace `tokenizers` (`hf-local:...`, exact) or labeled `chars_div_4` estimates, supports `--reserve-output`, and aborts cleanly with structured `budget-too-small` errors (`exit 2`) if Level-1 content cannot fit.
- **Zero-Trust Expansion & Staleness Verification:** `context-verify` distinguishes edits intersecting cited evidence/dependencies vs unrelated drift (`exit 7`), while `context-expand` validates project/worktree identity, cryptographic `ev:...` binding, local DB state, secrets, and live file hashes before returning bounded snippets.
- **Persistent Project/Worktree Task Journal & Safe Resume (`Schema v3`):** Durable task state (`objective`, `acceptance_criteria`, `next_action`, `status`, `owner`, monotonic `version`), ordered event journal (`decisions` with rationales, `failed-attempts`, `blockers`, `corrections` with `--supersedes`, sanitized notes), atomic `BEGIN IMMEDIATE` claim concurrency + audited `task recover`, revision-bound verification records separating `reported` vs `observed` results, and strictly read-only `task resume` briefs (`Markdown` / `JSON`).

---

## Quick Start & End-to-End CLI Examples

```bash
# 1. Initialize workspace store (~/.agent_orch or AGENT_ORCH_HOME / --home)
agent-orch init

# 2. Inspect Python, SQLite WAL+FTS5, local tokenizer, Tree-sitter, and Cartograph
agent-orch doctor

# 3. Register projects cleanly without mixing state
agent-orch project add /path/to/webapp-repo --name shop
agent-orch project add /path/to/godot-repo --name godot-repair
agent-orch --project shop index

# 4. Search, trace dependencies, and inspect impact strictly inside a project
agent-orch --project shop search "persist_checkout_order"
agent-orch --project shop trace submitCheckoutOrder
agent-orch --project shop impact OrderLedger

# 5. Compile a 3-level 2048-token brief with explanation & optional task notes
agent-orch --project shop context "Why does checkout fail to save an order?" --budget 2048 --explain --out brief.json

# Or with response token reservation & explicit handoff notes:
agent-orch --project godot-repair context "Apply only reviewed repair change" ^
  --budget 2048 --reserve-output 256 ^
  --prior-decision "Preview stays read-only inside RepairPreviewController" ^
  --failed-attempt "Direct write overwrote intervening user edits" ^
  --acceptance-check "Run test_repair_preview.gd" --out brief.json

# 6. Verify brief freshness before continuing (0=valid, 6=project mismatch, 7=stale)
agent-orch --project shop context-verify brief.json

# 7. Incrementally expand an omitted or ranked reference safely within budget
agent-orch --project shop context-expand brief.json --ref ev:<id> --budget 1024

# 8. Create, claim, journal decisions/failures, record test evidence, & safely resume a task across restarts
agent-orch --project godot-repair task create "Guard repair apply against intervening edits" ^
  --accept "Reject a changed scene without writing it" ^
  --next "Inspect the preview fingerprint"
agent-orch --project godot-repair task claim <task-id> --actor agent-a --expected-version 1
agent-orch --project godot-repair task note <task-id> --kind failed-attempt ^
  --text "Comparing HEAD alone missed an uncommitted working-tree edit" --actor agent-a --expected-version 2
agent-orch --project godot-repair task verify-record <task-id> ^
  --command "godot --headless -s tests/test_repair_preview.gd" --result passed ^
  --file scripts/repair_preview.gd --actor agent-a --expected-version 3
agent-orch --project godot-repair task release <task-id> --actor agent-a --expected-version 4
agent-orch --project godot-repair task resume <task-id> --budget 2048 --format markdown
```

Install the optional grammars, tokenizer and local inference dependencies together.

```bash
pip install -e ".[treesitter,tokenizer,local-model]"
```

---

## Memory and task workflows

Use a project slug registered in this workspace. Replace the example IDs, paths and versions with local values.

```bash
agent-orch --project shop memory add project entry "Start at create_order" --file api/routes.py --line 1
agent-orch --project shop memory list --history
agent-orch --project shop task create "Review the API" --role reviewer --after TASK_ID --json
agent-orch --project shop task ready --role reviewer
agent-orch --project shop task check TASK_ID python-syntax --file api/routes.py --version 1
agent-orch --project shop handoff TASK_ID --to codex --out ../handoff.json
agent-orch --project shop resume --verify ../handoff.json
```

- Memory layers are working, session, project, episodic, semantic, procedural and global. All persist privately in the checkout. Optional `--ttl <seconds>` sets session expiry (`expires_at`, Schema v6). Each topic represents a single claim per layer; different current statements for that topic conflict, and opposing-polarity or mismatched-value statements on shared files/terms are flagged as semantic contradictions. Ordinary listing hides stale/expired claims and conflicts. Use `--history` to inspect them.
- Cross-project sharing accepts only a matching catalog statement in the procedural layer. Run `memory share --help` for the allowlist. Supply the source memory ID, `--to` destination, exact `--approve` statement and a destination `--file` and `--line`. The new record has independent evidence.
- Repeat `--after` to require multiple existing tasks. Only completed prerequisites unlock dependents. A cancelled prerequisite leaves its dependents blocked. Roles filter the queue and confer no permissions.
- `task check` accepts `python-syntax` or `json-syntax`. It validates the discovered file bytes without executing the file. Each recorded check increments the task version. Exit 1 means the observed result did not pass. Manually entered results stay reported.
- Handoffs support `codex`, `claude`, `cline` and `generic-local`. Store the new bundle outside the checkout. File changes compare live hashes to the last index. The receiving agent needs the same local journal and project. Verification regenerates the prompt and rejects changed state. Read any stale evidence warnings before acting.
- Reindex existing projects after upgrading to remove files excluded by the stricter privacy rules. Keep backups private. They contain all indexed projects, source content and journal data.

```bash
agent-orch audit
agent-orch backup --out ../workspace-backup.db
agent-orch --home ../recovered restore ../workspace-backup.db
```

Restore only trusted backups of the current schema into an unused workspace. Audit checks SQLite consistency, foreign keys and event order. It cannot authenticate a backup or restore project files.

## Offline model

Use a trusted llama.cpp executable, Qwen2.5 ChatML GGUF and its matching tokenizer directory. The directory must include tokenizer.json and tokenizer_config.json.

```bash
agent-orch local-ask "Explain an atomic transaction" --server PATH_TO_LLAMA_SERVER --model PATH_TO_GGUF --tokenizer-dir PATH_TO_TOKENIZER_DIRECTORY
```

The command runs a temporary CPU server on loopback, checks template and token counts and returns untrusted text. Only the supplied prompt is sent. No model output is executed.

## Documentation Index

| Document | Purpose |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Canonical entrypoint and initialization protocol for AI coding agents |
| [`PROJECT_RULES.md`](PROJECT_RULES.md) | Non-negotiable engineering and security invariants |
| [`RESEARCH.md`](RESEARCH.md) | M0 Cartograph/tool audit + M1B comparison of 9 reference designs |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | System design, stack justification, language tiers, and module boundaries |
| [`ROADMAP.md`](ROADMAP.md) | Numbered milestone tasks (M0–M9) with verified M1A/M1B status |
| [`CHECKPOINTS.md`](CHECKPOINTS.md) | Verified milestone state, before/after benchmark numbers, and known limitations |
| [`DECISIONS.md`](DECISIONS.md) | Accepted Architecture Decision Records (`docs/adr/ADR-0001`..`ADR-0009`) |
| [`SECURITY.md`](SECURITY.md) | Threat model, secret exclusion, and untrusted-data controls |
| [`docs/specifications/cli-contract.md`](docs/specifications/cli-contract.md) | Full M1B CLI command, flag, and exit code reference |
