# Multi-Agent Orchestration & Handoff Architecture (Scheduled for Milestones 3–6)

> **Status:** Design specification for Milestones 3–6 (not yet implemented in M1).

- **Task Dependency DAG:** SQLite-backed task scheduler with leases, heartbeats, bounded retries, deadlock detection, and checkpoint recovery.
- **Role Separation:** Orchestrator, Architect, Researcher, Planner, Developer, Debugger, Reviewer, Test Engineer, Documentation Engineer, Integration Engineer (roles map to responsibilities and may share one local or remote model).
- **Git Worktree Isolation:** Concurrent modification tasks run in isolated Git worktrees rather than mutating the user's uncommitted working tree.
- **Universal Agent Handoff:** Portable Markdown + JSON bundles capturing objective, completed work, diffs, decisions, failed attempts, constraints, and exact next action—validated against live repo hashes before the receiving agent executes.
- **Independent Verification:** Objective syntax, type, lint, test, and architectural checks returning `passed`, `failed`, `skipped`, `unavailable`, or `inconclusive`.
