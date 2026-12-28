# AGENTS.md — AI Coding Agent Guide for Agent_Orch

> **Canonical Entrypoint** for Claude Code, OpenAI Codex CLI, Gemini, Cursor, Cline, Continue, or local models operating on `Agent_Orch`.

---

## 1. What This Repository Is

`Agent_Orch` is a local-first Agent Operating System for software engineering. Its goal is to keep accurate, evidence-backed project context across multiple repositories, tools, and AI models—especially helping smaller/cheaper/local models perform reliably.

---

## 2. Session Initialization Protocol

Before editing code in this repository, read in order:
1. `PROJECT_RULES.md` — non-negotiable engineering invariants
2. `CHECKPOINTS.md` — current milestone state, verified capabilities, and known limitations
3. `ARCHITECTURE.md` — module boundaries and storage/intelligence design
4. `ROADMAP.md` — active milestone tasks and acceptance criteria

If `agent-orch` is installed in the environment, you can inspect `Agent_Orch` itself:
```bash
agent-orch status
agent-orch context "<your task description>" --budget 8192
```

---

## 3. Repository Layout

- `src/agent_orch/` — Core Python package (`models`, `storage`, `security`, `registry`, `indexing`, `adapters`, `context`, `cli`)
- `tests/` — Pytest unit, integration, adversarial security, and cold-handoff demonstration suites
- `docs/` — Architecture specs, ADRs (`docs/adr/`), integration notes, benchmarks
- `RESEARCH.md` — Milestone 0 evaluation of Cartograph and 16 reference tools/technologies
- `DECISIONS.md` — Summary ledger of accepted ADRs

---

## 4. Coding & Verification Standards

- **Language:** Python 3.12+ with strict type hints (`mypy`), `ruff` linting/formatting, and `pydantic` v2 schemas.
- **No Fake Integrations:** Never hardcode success paths, mock away missing features in production code, or claim support for unimplemented languages.
- **Evidence First:** Every architectural relationship, symbol reference, and context citation must reference exact `file`, `line`, `provenance`, and `confidence_kind` (`verified`, `heuristic`, `unknown`).
- **Verification Commands:**
  ```bash
  pytest -q
  ruff check src tests
  mypy src
  ```

---

## 5. Rules for AI Agents Editing Code

- Keep functions small, single-purpose, and cleanly separated from CLI presentation.
- Preserve existing documentation and ADR history; record new architectural choices as ADRs under `docs/adr/` and index them in `DECISIONS.md`.
- Never commit `.env` files, API keys, or local `~/.agent_orch/` state directories.
