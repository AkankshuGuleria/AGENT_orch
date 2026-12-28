# ADR-0001: Python 3.12 Modular Monolith with Selective Rust Boundary

- **Status:** Accepted
- **Date:** 2026-12-24
- **Context:** Agent_Orch must run on ordinary developer laptops without Docker, cloud services, or microservice operational complexity, while orchestrating CLI subprocesses, SQLite persistence, AST/text parsing, MCP JSON-RPC, and future LLM model routing.
- **Decision:** Build the core engine as a strictly typed Python 3.12+ modular monolith (`asyncio`, `pydantic` v2, `typer`) with clean package boundaries (`storage`, `registry`, `security`, `indexing`, `adapters`, `context`, `cli`). Keep heavy static analysis in external Rust binaries (`cartograph`) via subprocess boundaries, and introduce `PyO3`/Rust extensions only when profiling demonstrates a concrete hotspot.
- **Consequences:**
  - Rapid vertical-slice velocity and trivial cross-platform installation.
  - Zero daemon/container startup tax.
  - Requires strict module boundary discipline (`mypy`, interface abstractions) so the monolith does not turn into a tangled script collection.
