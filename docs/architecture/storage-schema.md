# SQLite Storage Schema (Schema v7)

Engine: SQLite 3.x with `PRAGMA journal_mode=WAL`, `PRAGMA foreign_keys=ON`, `PRAGMA busy_timeout=5000`, `PRAGMA synchronous=NORMAL` (`isolation_level=None` + `BEGIN IMMEDIATE` for atomic multi-process task transactions).

## Tables

1. **`schema_migrations`**: Tracks applied integer schema version (`7`) and timestamp.
2. **`projects`**: Immutable `project_id` (UUID), unique `slug`, `name`, `root_path`, `repo_identity`, `worktree_id`, `stack_json`, `git_branch`, `git_head`, `git_dirty`, `state_fingerprint`, `index_generation`, `last_index_status`, `last_index_error`, `cache_meta_json`, `last_indexed_at`, `created_at`, `updated_at`.
3. **`project_state`**: Active project pointer (`singleton` key) and workspace metadata (never mutated by per-command `--project` overrides).
4. **`files`**: `(project_id, rel_path)` PK/unique, `sha256`, `size_bytes`, `mtime_ns`, `language`, `indexer_tier`, `line_count`, `indexed_at`.
5. **`symbols`**: `symbol_id`, `project_id`, `rel_path`, `name`, `qualified_name`, `kind`, `line_start`, `line_end`, `signature`, `confidence_kind`, `provenance`.
6. **`edges`**: `edge_id`, `project_id`, `source_symbol`, `source_file`, `target_symbol`, `target_file`, `kind`, `confidence_kind`, `confidence_score`, `provenance`, `evidence`, `line`, `calibrated`.
7. **`diagnostics`**: `diag_id`, `project_id`, `provider`, `rel_path`, `severity`, `kind`, `message`, `line`.
8. **`files_fts_<32hex>`** (`FTS5` virtual table per project): Isolated `rel_path`, `language UNINDEXED`, `content` (`tokenize='unicode61'`), ensuring per-project BM25 IDF statistics cannot leak across projects. Schema v1 -> v2 migration copies rows and drops legacy `files_fts`.
9. **`context_snapshots`**: `snapshot_id`, `project_id`, `task`, `token_budget`, `estimated_tokens`, `state_fingerprint`, `referenced_files_json`, `package_json`, `package_markdown`, `created_at`.
10. **`tasks`** *(Added in Schema v3; `role` added in Schema v5)*: Project- and worktree-scoped tasks (`task_id`, `project_id`, `worktree_id`, `objective`, `acceptance_criteria_json`, `next_action`, `status`, `owner`, `role`, monotonic `version`, `linked_snapshot_id`, `linked_refs_json`, `created_at`, `updated_at`, `claimed_at`, `closed_at`).
11. **`task_events`** *(Added in Schema v3)*: Ordered append-only journal (`seq`, `event_id`, `task_id`, `project_id`, `worktree_id`, `task_version`, `event_kind`, `actor`, sanitized `summary`, `rationale`, `supersedes_event_id`, `payload_json`, `created_at`).
12. **`verification_records`** *(Added in Schema v3)*: Revision-bound test evidence (`verification_id`, `task_id`, `project_id`, `worktree_id`, `command`, `result`, `origin` [`reported` | `observed`], `actor`, `git_head`, `git_dirty`, `tested_fingerprint`, `tested_files_json`, `evidence_ids_json`, `note`, `recorded_at`).
13. **`memories`** *(Added in Schema v4; `expires_at` added in Schema v6)*: Checkout-scoped seven-layer memory (`memory_id`, `project_id`, `worktree_id`, `layer`, `topic`, `statement`, `rationale`, `rel_path`, `line`, `file_sha256`, `git_head`, `expires_at`, `source_memory_id`, `status`, `conflict_with`, `created_at`, `updated_at`).
14. **`task_dependencies`** *(Added in Schema v5)*: Directed prerequisite edges `(task_id, depends_on_task_id, project_id, worktree_id, created_at)` gating `agent-orch task ready`.
15. **`reasoning_runs`** *(Added in Schema v7)*: Durable M4.4 workflow checkpoints (`run_id`, `project_id`, `worktree_id`, `task_id`, `objective`, `phase`, `status`, `state_json`, `created_at`, `updated_at`) recording subtasks, hypotheses, human approvals, failure classifications, bounded retries, and escalation state.

Schema migrations `v1 -> v2 -> v3 -> v4 -> v5 -> v6 -> v7` preserve existing workspace records across idempotent database reopens.
