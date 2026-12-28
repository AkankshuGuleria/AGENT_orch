# ADR-0003: Versioned Subprocess Adapter for Cartograph

- **Status:** Accepted
- **Date:** 2026-12-24
- **Context:** `Rexy-5097/cartograph` provides verified, evidence-backed cross-language TypeScript/Python/ORM dependency graphs, but is written in Rust, covers only TS/TSX/Python, has no persistent CLI cache across runs, and is licensed under `FSL-1.1-ALv2`.
- **Decision:** Integrate Cartograph strictly as an external, optional, replaceable `IntelligenceProvider` (`CartographAdapter`) invoking `cartograph --json` (schemas `1.3`–`1.5`) as a subprocess with explicit capability probing (`cartograph version --json`), schema-version inspection, exit-code mapping (`0, 2, 3, 4, 5, 6, 7`), and automatic graceful fallback when unavailable or when analyzing unsupported languages.
- **Consequences:**
  - Agent_Orch preserves Cartograph's distinction between resolved edges, refused candidates, and parse diagnostics without copying `FSL-1.1-ALv2` Rust source into Agent_Orch.
  - Cartograph can be upgraded independently or swapped without modifying downstream context compilation or registry code.
