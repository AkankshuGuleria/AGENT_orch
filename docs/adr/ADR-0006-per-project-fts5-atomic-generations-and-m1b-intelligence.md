# ADR-0006: Per-Project FTS5 Isolation, Atomic Index Generations, and M1B Structural Intelligence

- **Status:** Accepted
- **Date:** 2026-12-24
- **Milestone:** Milestone 1B

## Context

Milestone 1B testing and independent audit revealed three structural correctness gaps in Milestone 1A:
1. **Cross-Project FTS5 BM25 Leakage:** A single shared SQLite `files_fts` virtual table (`project_id UNINDEXED`) shares term-frequency / inverse-document-frequency statistics across all registered projects. When Project B indexes many documents containing a query term (e.g. `repair`), Project A's BM25 scores for that term collapse and flip local search rankings.
2. **Mid-Refresh Consistency:** Incremental indexing wrote file, symbol, edge, and diagnostic updates across multiple operations without a single atomic generation boundary.
3. **Offline Structural Coverage for Web & Godot:** Built-in regex JS/TS scanning missed multiline signatures, aliases, and syntax-error diagnostics, while GDScript and Godot `.tscn` scene-script attachments relied exclusively on unparsed text search. Meanwhile, newer `tree-sitter-language-pack==2.2.0` attempts GitHub runtime downloads in offline sandboxes and fails without network access.

## Decision

1. **SQLite Schema Migration v2 (Per-Project FTS5 & Worktree/Generation Metadata):**
   - Replace the global `files_fts` table with deterministic per-project FTS5 virtual tables (`files_fts_<32hex>`), automatically migrating existing `files_fts` rows during v1 -> v2 upgrade and dropping the legacy table.
   - Track immutable `repo_identity` (derived from Git common dir / root commit, or canonical path outside Git), per-checkout `worktree_id`, `index_generation`, `last_index_status`, `last_index_error`, and JSON `cache_meta` (`parser_signature`, `config_fingerprint`, `cartograph_commit`).
   - Apply index mutations, deletions, diagnostics, Cartograph replacement edges, and generation bumps inside a single SQLite transaction (`commit_index_generation`); record failed refreshes via `record_index_failure` without altering the last complete generation.
   - Support non-mutating `--project <slug|id>` CLI overrides at root and command scope without mutating the persistent `active_project` pointer.

2. **Offline Tree-Sitter Provider (Scoped to M1.9 GDScript + JS/JSX/TS/TSX) & Read-Only Scene Reader:**
   - Pin offline-compatible MIT / Apache-2.0 wheels in optional dependency group `treesitter`: `tree-sitter>=0.25,<1.0`, `tree-sitter-javascript>=0.23,<1.0`, `tree-sitter-typescript>=0.23,<1.0`, and `tree-sitter-language-pack>=0.13.0,<0.14.0` (verified `0.13.0`, `MIT OR Apache-2.0`, bundled offline grammars with zero network downloads; `2.2.0` rejected due to runtime downloads).
   - Provide `TreeSitterProvider` (`src/agent_orch/indexing/treesitter_provider.py`) with an explicit capability probe (`status`, versions, `remaining_m19_languages = ["go", "rust", "java", "c", "cpp", "csharp", "sql"]`). Keep remaining M1.9 languages explicitly incomplete/deferred; fall back cleanly to Python `ast`, regex JS/TS, regex GDScript, SQL DDL, and FTS5 when Tree-sitter is disabled or uninstalled.
   - Add bounded read-only `.tscn` parser (`src/agent_orch/indexing/godot_scene.py`) resolving `ExtResource` `res://` script attachments within the project root without launching Godot or executing scene scripts.
   - Resolve intra-repo TS/JS imports against `tsconfig.json` `paths` aliases (`@/*`) and relative paths, and invalidate cached parses when parser signatures or config files (`tsconfig.json`, `project.godot`, `.gitignore`, etc.) change.

3. **Cartograph Boundary & Expansion Security Hardening:**
   - Filter all Cartograph nodes, edges, and diagnostics against current authorized repository paths (`allowed_files`, `is_secret_path`, `ensure_within_root`) and sanitize ANSI escape sequences and inline secret tokens (`sanitize_external_text`) before storage or display.
   - Harden `ContextCompiler.expand_reference` as zero-trust against untrusted context packages by checking project/worktree identity, `make_evidence_id(project_id, rel_path, line_start, line_end, sha256)` binding, local SQLite snapshot/index membership, live secret/gitignore discovery, and disk SHA-256 freshness.

## Consequences

- Cross-project BM25 interference is eliminated by storage design without sacrificing single-project FTS5 speed.
- Existing v1 databases upgrade seamlessly while retaining indexed metadata.
- Unsupported M1.9 languages (`go`, `rust`, `java`, `c`, `cpp`, `csharp`, `sql` via Tree-sitter) remain clearly documented as pending future milestones.
