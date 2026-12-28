# Cartograph Integration Specification (Milestone 1B)

## 1. Boundary & Role

Cartograph (`Rexy-5097/cartograph`, `FSL-1.1-ALv2`) acts as an optional, replaceable **Cross-Stack Architectural Intelligence Provider** inside `Agent_Orch`.

- **Adapter Implementation:** [`src/agent_orch/adapters/cartograph.py`](../../src/agent_orch/adapters/cartograph.py)
- **Contract:** Invokes `cartograph` CLI with `--json` over subprocess; validates `schema_version` (`1.2`–`1.5`, tested with installed `0.1.0` `spec V3` `M17` commit `ccd09e4` emitting `1.2`) and maps exit codes `0, 2, 3, 4, 5, 6, 7`.
- **Fallback Guarantee:** When `cartograph` is absent, disabled (`--no-cartograph`), or analyzing unsupported languages (e.g. GDScript `.gd`/`.tscn`, JS `.js`/`.jsx`), `Agent_Orch` logs a clear diagnostic and executes offline Tree-sitter, Python `ast`, scene reader, SQL DDL, and FTS5 indexers seamlessly.

## 2. Scan Boundary & Sanitization Controls (M1B)

- **Strict Path Confinement:** All nodes, edges, trace/blast hops, and diagnostics emitted by Cartograph are filtered against `allowed_files` (repository discovery respecting `.gitignore`), `is_secret_path`, and `ensure_within_root`. Denied/secret or escaping records are dropped and counted via `DeniedPathsFiltered` diagnostics so secrets cannot leak into SQLite, logs, or exports.
- **External Text Sanitization:** `sanitize_external_text` strips ANSI escape sequences and control characters and runs `redact_secrets` over external provider evidence/messages before persistence.
- **Cache Invalidations:** Stored Cartograph edges are keyed in `cache_meta` (`cartograph_commit`, `state_fingerprint`) alongside local parser signatures.

## 3. Supported Cartograph Commands

| Cartograph Command / Flag | Agent_Orch Usage | Notes |
|---|---|---|
| `cartograph version --json` | Capability & contract probe | Extracts `version`, `spec_version`, `milestone`, `commit`, `target`. |
| `cartograph <path> --json` | Cross-stack edges & diagnostics | TS/TSX/Python `http-call`, `orm-access`, `queries`, `call`, `import` with uncalibrated priors (`calibrated=False`). |
| `cartograph trace <symbol> --path <repo> --json` | Forward cross-stack tracing | Preserves stop reasons and boundary-filters returned files. |
| `cartograph blast <symbol> --path <repo> --json` | Reverse impact analysis | Preserves weakest-link heuristic confidence and filters denied files. |
| `cartograph match <path> --json` | Match/refusal inspection | Surfaces `ambiguous`, `no_match`, `unsupported` diagnostics. |
| `cartograph diff <before> <after> --json` | Architectural diffing | Sanitized boundary-checked structural diff wrapper. |
