# CLI Contract Specification (`Schema v6`)

Every command accepts global options (`--home`, `--project <slug|id>`, `--json`) before subcommands; subcommands also accept `--project <slug|id>` directly without mutating the persistent `active_project` selection. Exit codes: `0` success, `2` budget too small (`budget-too-small`), `3` validation/boundary/filesystem failure, `4` task version/ownership/state conflict (`StaleVersionError`/`OwnershipConflictError`), `5` missing project/task/snapshot/reference, `6` project/worktree mismatch or tampered reference, `7` stale context package/reference.

## Workspace, Index & Context Commands (M1A + M1B)

| Command | Status | Behavior |
|---|---|---|
| `agent-orch init` | Operational | Initialize SQLite WAL store (Schema v6) & confirm FTS5 availability |
| `agent-orch doctor` | Operational | Probe Python, SQLite WAL+FTS5, Git, local tokenizer, Tree-sitter, & Cartograph |
| `agent-orch project add <path> [--name N]` | Operational | Register repo with immutable `project_id`, Git `repo_identity`, & `worktree_id` |
| `agent-orch project list` | Operational | List registered repos partitioned by project and checkout worktree |
| `agent-orch project use <name-or-id>` | Operational | Switch persistent active project selection |
| `agent-orch project inspect [<name-or-id>]` | Operational | Inspect metadata, `index_generation`, `last_index_status`, language breakdown, & diagnostics |
| `agent-orch index [--project P] [--no-cartograph] [--no-treesitter] [--force]` | Operational | Atomic generation incremental index (per-project `files_fts_<hex>`, Tree-sitter/AST/scene/Cartograph) |
| `agent-orch search "<query>" [--project P] [--kind all\|symbol\|text]` | Operational | Per-project isolated FTS5 BM25 + symbol search |
| `agent-orch trace <symbol> [--project P] [--no-cartograph]` | Operational | Trace outward dependencies via Cartograph or local graph |
| `agent-orch impact <symbol> [--project P] [--no-cartograph]` | Operational | Reverse blast radius via Cartograph or local graph |
| `agent-orch inspect <rel_path> [--project P] [--start N] [--end M]` | Operational | Read bounded secret-redacted lines confined to authorized root |
| `agent-orch map [--project P]` | Operational | Compact module & dependency summary |
| `agent-orch context "<task>" [--project P] [--budget N] [--reserve-output R] [--tokenizer ...] [--rank-mode ...] [--explain] [--out FILE]` | Operational | Compile 3-level progressive package sized to final serialized output (`exit 2` on `budget-too-small`) |
| `agent-orch context-verify <snapshot-or-file> [--project P]` | Operational | Verify project/worktree match (`exit 6`) and live SHA-256 freshness (`exit 7`) |
| `agent-orch context-expand <brief-or-snapshot> --ref <ev:...> [--project P] [--budget N]` | Operational | Cryptographically & locally bound bounded expansion (`exit 6` mismatch/tamper, `exit 7` stale, `exit 5` missing) |
| `agent-orch context-drill <brief-or-snapshot> --kind symbol\|neighbors\|outline\|query --target X [--project P] [--budget N]` | Operational | Progressive M2.4 follow-up drill-down anchored to verified project state (`exit 6` mismatch/secret, `exit 7` stale, `exit 2` budget) |
| `agent-orch status [--project P]` | Operational | Show workspace store path, Schema v6 version, active project, & index staleness |

## Task Journal, Memory, Verification & Tooling Commands (`Schema v4–v6`)

| Command | Status | Behavior |
|---|---|---|
| `agent-orch task create "<objective>" [--accept ...] [--next ...] [--actor A] [--role R] [--after TASK_ID] [--snapshot ID]` | Operational | Create project/worktree-scoped task (`v1`, `open`), optional advisory `--role`, & prerequisite links (`exit 6` on cross-project snapshot) |
| `agent-orch task list [--status S] [--project P]` | Operational | List tasks scoped strictly to `(project_id, worktree_id)` |
| `agent-orch task ready [--role R] [--project P]` | Operational | List open tasks whose prerequisites are completed (optional role filter) |
| `agent-orch task show <task_id> [--project P]` | Operational | Read-only task state, ordered events, dependencies, and verification records (`exit 5` missing, `exit 6` cross-project/worktree) |
| `agent-orch task claim <task_id> --actor A --expected-version V` | Operational | Atomic `BEGIN IMMEDIATE` ownership claim (`open`/`blocked` -> `in_progress`, `v -> v+1`, `exit 4` on conflict/stale) |
| `agent-orch task release <task_id> --actor A --expected-version V [--reason R]` | Operational | Owner releases lock back to `open` (`v -> v+1`, `exit 4` on owner/version mismatch) |
| `agent-orch task recover <task_id> --actor A --expected-version V --reason R [--claim]` | Operational | Audited abandoned-claim recovery incrementing version so prior writers fail stale checks |
| `agent-orch task note <task_id> --kind decision\|failed-attempt\|blocker\|note\|correction --text T [--reason R] [--supersedes EV_ID] [--snapshot ID] [--ref EV] --actor A --expected-version V` | Operational | Append sanitized decision, failed attempt, blocker, note, or superseding correction atomically (`exit 3` on raw diff/transcript) |
| `agent-orch task update <task_id> [--status S] [--next N] [--accept ...] [--snapshot ID] --actor A --expected-version V` | Operational | Update state/next-action/acceptance/snapshot cleanly with ownership & version checks |
| `agent-orch task evidence <task_id> [--snapshot ID] [--file P] [--ref EV] [--note N] --actor A --expected-version V` | Operational | Attach root-confined non-secret file/evidence refs to a task |
| `agent-orch task verify-record <task_id> --command C --result passed\|failed\|skipped\|inconclusive --actor A --expected-version V [--file P] [--ref EV] [--note N]` | Operational | Record revision-bound test evidence (`git_head`, `tested_fingerprint`, `tested_files`); rejects manual `observed` promotion (`exit 3`) |
| `agent-orch task check <task_id> python-syntax\|json-syntax --file P --version V [--actor A]` | Operational | Run isolated non-executing syntax check and record `observed` verification (`exit 1` on failed check) |
| `agent-orch task heartbeat\|deadlocks\|dispatch\|cancel` | Operational | Renew leases, inspect dependency cycles/cancelled blocks, dispatch non-conflicting ready tasks, or cancel cleanly (`M5.1–M5.3`) |
| `agent-orch task history <task_id> [--limit N]` | Operational | Read-only ordered append-only event log |
| `agent-orch task resume <task_id> [--budget N] [--reserve-output R] [--tokenizer ...] [--format auto\|markdown\|json] [--out FILE]` | Operational | Read-only revision-validated resume brief; distinguishes `stale-uncommitted-drift` vs `stale-unrelated` (`exit 6`/`exit 2`) |
| `agent-orch memory add <layer> <topic> <statement> --file P --line L [--rationale R] [--ttl SEC]` | Operational | Record checkout- and evidence-bound memory with optional `--ttl` expiry and conflict/contradiction checks |
| `agent-orch memory list [--layer L] [--history]` | Operational | List active memories (hiding stale/expired/conflicts unless `--history`) |
| `agent-orch memory share <memory_id> --to P --approve TEXT --file P --line L` | Operational | Share catalog-allowlisted `procedural` statement with independent destination evidence |
| `agent-orch handoff <task_id> --to codex\|claude\|cline\|generic-local --out FILE` | Operational | Export signed/verified handoff bundle outside the checkout |
| `agent-orch resume --verify FILE` | Operational | Verify handoff bundle hashes, prompt determinism, and live checkout state |
| `agent-orch worktree create\|compare\|gate` | Operational | Create/compare isolated Git checkouts and run non-destructive pre-integration verification & dirty-worktree gates (`M5.3–M5.4`) |
| `agent-orch local-ask "<prompt>" --server ... --model ... --tokenizer-dir ...` | Operational | Run local loopback llama.cpp inference over an untrusted text prompt |
| `agent-orch audit \| backup \| restore` | Operational | Integrity-check workspace DB, create snapshot backups, or restore to an empty workspace |
| `agent-orch agent list \| route` | Operational | Probe model/CLI/manual adapters and run zero-paid-API or opt-in remote routing (`M4.1–M4.3`) |
| `agent-orch workflow start \| list \| status \| approve` | Operational | Persist and gate M4.4 external reasoning runs (`UNDERSTAND -> LEARN`, `Schema v7`) |
| `agent-orch serve --mcp \| dashboard` | Operational | Start stdio MCP server or local FastAPI control dashboard |
