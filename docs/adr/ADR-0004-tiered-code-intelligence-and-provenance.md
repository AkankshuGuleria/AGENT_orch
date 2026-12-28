# ADR-0004: Tiered Multi-Language Code Intelligence and Explicit Provenance

- **Status:** Accepted
- **Date:** 2026-12-24
- **Context:** Cartograph only parses TypeScript, TSX, and Python. Software projects routinely contain JavaScript backends, SQL schemas, Go, Rust, Java, C/C++, C#, GDScript, configs, and docs. Meanwhile, heuristic extraction must never impersonate compiler-verified semantics.
- **Decision:** Every extracted symbol and edge carries `provenance` and `confidence_kind` (`verified`, `heuristic`, `unknown`) plus `evidence`. In Milestone 1, provide:
  1. Tier 1: Cartograph cross-stack TS/TSX/Python analysis (when binary is present) + Python stdlib `ast` extraction (`verified` syntactic facts).
  2. Tier 2: Built-in JS/TS structural and SQL DDL parsers (`heuristic` structural facts).
  3. Tier 3: Universal file-level inventory, SHA-256 tracking, and FTS5 BM25 search for all remaining text languages.
  Expand Tier 1/2 language parsers via `tree-sitter` and on-demand LSP in M1b/M2+.
- **Consequences:**
  - Zero dead ends on polyglot repositories or machines without `cartograph` installed.
  - Agents clearly see which relationships are proven vs heuristic vs unparsed.
