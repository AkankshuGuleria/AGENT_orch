# ADR-0002: SQLite WAL + FTS5 as Initial Embedded Persistence and Search Engine

- **Status:** Accepted
- **Date:** 2026-12-24
- **Context:** Agent_Orch requires persistent multi-project metadata, incremental file/symbol indices, fast lexical code search, and future multi-layer memory and task DAGs without requiring PostgreSQL, Neo4j, Redis, or Qdrant on a developer's laptop.
- **Decision:** Use Python's embedded SQLite (`3.49.1` verified with `FTS5` enabled) configured with `journal_mode=WAL`, `synchronous=NORMAL`, `foreign_keys=ON`, and `busy_timeout=5000`. Store project-scoped files, symbols, architectural edges, and context snapshots relationally, backed by `FTS5` (`unicode61` tokenizer) for BM25 full-text search.
- **Consequences:**
  - Zero external server processes, atomic multi-table updates, trivial local backups (single file + WAL), and concurrent read safety.
  - Vector semantic search can be layered later as an optional sidecar/extension without sacrificing relational ground truth or staleness checks.
