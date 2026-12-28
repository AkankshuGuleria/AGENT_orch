# ADR-0008: Persistent Task Journal, Revision-Bound Verification, and Safe Session Resume

- **Status:** Accepted
- **Date:** 2026-12-24
- **Milestone:** Milestone 2A

## Context

Milestone 1B proved that a fresh subprocess could consume a 2K `ContextPackage`, link evidence, and verify live file hashes. However, engineers switching across agents or restarting after crashes lacked a durable project- and worktree-scoped record of task ownership, concise architectural decisions, failed approaches to avoid, active blockers, or whether a prior test pass remained valid against uncommitted working-tree changes.

## Decision

1. **SQLite Schema Migration v3 (`tasks`, `task_events`, `verification_records`):**
   - Add project- and checkout-worktree-scoped `tasks` with UUID `task_id`, `objective`, `acceptance_criteria_json`, `next_action`, `status` (`open`, `in_progress`, `blocked`, `completed`, `cancelled`), `owner`, monotonic `version`, `linked_snapshot_id`, and `linked_refs_json`.
   - Maintain an ordered append-only `task_events` journal (`seq`, `event_id`, `task_version`, `event_kind`, `actor`, sanitized `summary`, `rationale`, `supersedes_event_id`) and enforce explicit `correction` / superseding events so incoming agents trace what changed without mutating history.
   - Reject arbitrary raw diffs, chat transcripts, oversized blobs, and unredacted secrets (`sanitize_external_text`) prior to persistence.

2. **Atomic Ownership & Optimistic Concurrency (`BEGIN IMMEDIATE`):**
   - Acquire SQLite write locks immediately via `Database.immediate_transaction()` (`isolation_level=None`, explicit `BEGIN IMMEDIATE` / `COMMIT` / `ROLLBACK`) paired with conditional `UPDATE tasks ... WHERE version = ?` and matching event insertion inside the same transaction.
   - Require matching `--expected-version` on mutating writes and enforce current `owner` locks cleanly (`exit 4` on stale version or ownership conflicts).
   - Provide an explicit audited `task recover --reason ...` transition that bumps `version`, clears or re-assigns abandoned ownership, records `claim-recovered`, and fences stale earlier writers.

3. **Revision-Bound Verification & Honest Origin Separation:**
   - Persist `verification_records` bound to `(project_id, worktree_id, git_head, git_dirty, tested_fingerprint, tested_files_json)`.
   - Strictly separate `origin="reported"` from `origin="observed"`. CLI `task verify-record` forces `origin="reported"` and explicitly rejects manual promotion to `observed`, ensuring no command runner is exposed and manually claimed passes never masquerade as machine-verified checks.
   - Re-evaluate verification currency on read against live repository fingerprints (`discover_repository_files`) and Git `HEAD` so even uncommitted working-tree edits immediately downgrade a historical pass to `stale-uncommitted-drift`.

4. **Strictly Read-Only, Non-Truncating `task resume` & Tokenizer Attribution:**
   - Enforce closed cross-project and cross-worktree lookups (including distinct `worktree_id` checkouts sharing identical Git `HEAD` commits -> `exit 6`).
   - Revalidate linked snapshots via M1B `ContextCompiler.verify_package` without mutating DB tables, acquiring claims, re-indexing implicitly, or writing new snapshots.
   - Pack `ResumePackage` (`Markdown` and compact `JSON`) under exact final-payload token budgets (`--budget`, `--reserve-output`) while forbidding silent truncation of critical `stale_warnings`, `constraints`, `failed_attempts`, `active_blockers`, `acceptance_criteria`, or `last_verification` (`BudgetTooSmallError`, `exit 2`).
   - Explicitly record `tokenizer_id`, `token_count_exact`, `target_model_fit_verified`, and `tokenizer_attribution` so non-coding local tokenizers (such as Whisper BPE) are never represented as verified coding-model fit.

## Consequences

- Agents and developers can safely restart across interrupted CLI sessions without copying chat transcripts or trusting stale tests.
- All non-task M1A/M1B commands and M1B ranking behavior (`enhanced_no_pagerank` default, opt-in `enhanced_pagerank`) remain unchanged.
