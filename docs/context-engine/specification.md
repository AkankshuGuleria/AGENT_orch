# Context Intelligence Engine Specification (Milestone 1B)

## 1. Objective

Compile the **smallest, highest-signal, evidence-backed 3-level context package** (`schema_version="1.1"`) for an engineering task and exact effective token budget—never dumping an entire repository into an LLM prompt.

## 2. Three-Level Progressive Package (`Markdown` & `JSON`)

1. **Level 1 — Brief & Decision State:** `objective`, `project_state`, `constraints` (repo rule files framed as untrusted data), `verification_commands` (`Success Check`), `missing_information` (`Known Unknowns / Gaps`, including weak-match warnings when multi-term domain coverage is absent), `next_actions`, and optional `task_notes` explicitly tagged `source="user-supplied-notes"` so supplied handoff context is never confused with verified repository code.
2. **Level 2 — Structural Inventory & Dependencies:** `ranked_files` (`evidence_id`, `rel_path`, score, compact signatures, `why_included`), bounded `architecture_links` (cross-stack, Tree-sitter import/call, `.tscn` `attaches-script`, Python AST edges), `relevant_symbols`, and optional `--explain` `ranking_explanation`.
3. **Level 3 — Focused Excerpts & Progressive Expansion:** Line-numbered, secret-redacted excerpts with `[line truncated; expand ref]` long-line safety, plus stable `expandable_refs` (`ev:<sha256_prefix>`) for follow-up retrieval via `agent-orch context-expand <brief> --ref <id> --budget <N>`.

## 3. Pluggable Token Accounting & Exact Budget Safety

- `resolve_token_counter(spec)` supports offline HuggingFace `tokenizer.json` models (`hf-local:...`, `is_exact=True`) and `chars_div_4` (`is_exact=False`, labeled estimate) with zero network downloads.
- Every package counts its **final serialized output payload** (`serialized_markdown` for Markdown briefs; compact single-line `serialized_json` for JSON briefs/stdout) and embeds `tokenizer_id`, `token_count_exact`, `counted_target`, `token_budget`, `reserve_output_tokens`, and `effective_budget`.
- If required Level-1 content exceeds `effective_budget`, `BudgetTooSmallError` aborts cleanly (emitting structured JSON `{"error": "budget-too-small", ...}`, exit code `2`) instead of breaking JSON or dropping safety/objective fields.

## 4. Ranking Strategies & Section 7 Gate

Selectable via `--rank-mode`: `lexical_only`, `m1_baseline`, `enhanced_no_pagerank` (default), `enhanced_pagerank` (opt-in bounded Personalized PageRank: max 400 nodes, 20 iters, hub damping, empty/disconnected fallback).

## 5. Zero-Trust Expansion & Staleness Contract

- `context-expand` verifies project/worktree identity, recomputes `make_evidence_id(project_id, rel_path, line_start, line_end, sha256)`, verifies local snapshot & SQLite index membership, enforces `.gitignore`/secret/root bounds, and rejects stale modified refs (`exit 7`) or tampered/mismatched packages (`exit 6`).
- `context-verify` classifies repo drift into `intersects_cited_evidence=True` (intersecting files/1-hop dependencies changed -> `exit 7`) vs `unrelated_changes` (`rerank_recommended=True`, advising explicit `agent-orch index` + `context` refresh -> `exit 7`).
