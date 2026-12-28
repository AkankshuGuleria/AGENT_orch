# Persistent Memory Architecture (`Schema v6`)

> **Status:** Persistent Task Journal (`tasks`, `task_events`, `verification_records`) and seven-layer checkout memory (`MemoryStore`, `memories` table) operational (`Schema v6`).

## Operational in Task Journal (`src/agent_orch/tasks/`)
- **Project- & Worktree-Scoped Task Journal (`tasks` + `task_events` + `task_dependencies`):** Stores active objective, acceptance criteria, next concrete action, monotonic optimistic `version`, ownership (`owner`), advisory `role`, directed prerequisites, ordered decisions with rationales, failed attempts, blockers, corrections/superseding links (`supersedes_event_id`), and evidence refs cleanly partitioned by `(project_id, worktree_id)`.
- **Revision-Bound Verification Currency (`verification_records`):** Binds commands and outcomes (`passed`/`failed`/`skipped`/`inconclusive`) strictly to `(project_id, worktree_id, git_head, git_dirty, tested_fingerprint, tested_files)` while separating `reported` results from machine `observed` results (`task check` for `python-syntax` / `json-syntax`). Live drift distinguishes `stale-uncommitted-drift` (tested files edited) from `stale-unrelated` (unrelated workspace files changed while tested files match disk).

## Operational in `MemoryStore` (`src/agent_orch/memory.py`)
1. **Seven Persistent Checkout Layers:** `working`, `session`, `project`, `episodic`, `semantic`, `procedural`, and `global` persisted privately per `(project_id, worktree_id)` with exact `rel_path`, `line`, `file_sha256`, and `git_head` evidence.
2. **TTL Expiry & Semantic Contradiction Detection:** Optional `--ttl` (`expires_at`, Schema v6) expires transient `session`/`working` memories at read time (`status="expired"`). Read-time checks detect single-topic conflicts, opposing-polarity/numeric semantic contradictions across topics sharing a file or domain terms, and evidence drift (`stale`), excluding non-current claims from ordinary recall (`--history` reveals all states).
3. **Catalog Procedural Sharing & Retrieval Integration:** `memory share` accepts only approved catalog statements in `procedural` with independent destination `--file` and `--line` evidence. `ContextCompiler` elevates matching `current` memories and surfaces active memory conflicts inside `missing_information`.

## Remaining Future Expansion
- **Optional Vector / Cross-Session Synthesis (M2.5+):** Optional local embedding retrieval benchmarked strictly against the FTS5 + graph + evidence baseline.
