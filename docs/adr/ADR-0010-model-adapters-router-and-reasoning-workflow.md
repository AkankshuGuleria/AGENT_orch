# ADR-0010: Provider-Independent Model Adapters, Zero-Paid Router, and External Reasoning State Machine

- **Status:** Accepted
- **Date:** 2026-12-28
- **Milestones:** M4.1, M4.2, M4.3, M4.4

## Context

Small and local coding models lose track of multi-step debugging, invent verification claims, and get locked into vendor-specific APIs when adapters mix model transport, CLI agents, and reasoning prompts. Remote cloud APIs also must remain strictly opt-in under local-first `RULE 001`.

## Decision

1. **Provider-Independent `ModelAdapter` Contract (`src/agent_orch/adapters/models.py`, `providers.py`):**
   - Separate `model-api` runtimes (`llama.cpp`, `ollama`, `lmstudio`, opt-in remote OpenAI-compatible/OpenRouter/Anthropic/Gemini), `coding-agent-cli` tools (`codex`, `claude`), and always-offline `manual-handoff` exporters.
   - Enforce loopback-only checks for local runtimes and explicit `--allow-remote` + env key gating for remote APIs without ever fabricating outputs or bypassing credentials/quotas.
2. **Cost/Privacy/Capability Router (`src/agent_orch/adapters/router.py`):**
   - Default `RoutingPolicy(local_only=True, allow_remote=False, max_cost_per_1k_usd=0.0)` enforces zero-paid-API execution unless explicitly overridden, with `select_escalation` for bounded-retry fallback.
3. **Durable External Reasoning State Machine (`Schema v7` `reasoning_runs`, `src/agent_orch/reasoning/workflow.py`):**
   - Enforce `UNDERSTAND -> DECOMPOSE -> INVESTIGATE -> HYPOTHESIZE -> PLAN -> IMPLEMENT -> VERIFY -> REVIEW -> LEARN -> COMPLETED` with human-approval gates (`awaiting_approval`), `RECOVER` failure classification, bounded retries, escalation when retries exhaust, and mandatory observed-verification proof before advancing past `VERIFY`.

## Consequences

- `Schema v7` adds `reasoning_runs` cleanly via idempotent migration `v6 -> v7` without altering v1–v6 workspace data.
- Workflows recover cleanly across process restarts without storing raw model chain-of-thought.
