# Persistent Memory Architecture (Milestone 2A Active · Full M2B Memory Deferred)

> **Status:** Milestone 2A **Persistent Task Journal & Revision-Bound Verification** operational (`Schema v3`); remaining 7-layer episodic/semantic synthesis, conflict deduplication, and cross-project lesson sharing scheduled for M2B+.

## Operational in Milestone 2A (`src/agent_orch/tasks/`)
- **Project- & Worktree-Scoped Task Journal (`tasks` + `task_events`):** Stores active objective, acceptance criteria, next concrete action, monotonic optimistic `version`, ownership (`owner`), ordered decisions with rationales, failed attempts, blockers, corrections/superseding links (`supersedes_event_id`), and evidence refs cleanly partitioned by `(project_id, worktree_id)`.
- **Revision-Bound Verification Currency (`verification_records`):** Binds commands and outcomes (`passed`/`failed`/`skipped`/`inconclusive`) strictly to `(project_id, worktree_id, git_head, git_dirty, tested_fingerprint, tested_files)` while separating `reported` results from machine `observed` results. Live drift (even uncommitted working-tree edits) immediately marks historical results stale on `task resume`.

## Planned for Milestone 2B & Later
1. **Working / Session Memory Expansion:** Automated working-step buffers and cross-session synthesis.
2. **Project & Semantic Memory:** Indexed architectural notes, deduplication, and contradiction/conflict detection.
3. **Procedural & Global Memory:** Explicitly authorized reusable workflows and developer preferences shared across projects while isolating private source code.
