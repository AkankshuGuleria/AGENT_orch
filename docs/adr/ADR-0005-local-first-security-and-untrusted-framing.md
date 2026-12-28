# ADR-0005: Local-First Security, Secret Exclusion, and Untrusted-Content Framing

- **Status:** Accepted
- **Date:** 2026-12-24
- **Context:** An Agent OS that reads arbitrary repositories and emits context packages for LLMs faces high risk of secret leakage, path traversal, and indirect prompt injection inside source comments or docs.
- **Decision:** Enforce security boundaries in the core pipeline before data enters SQLite or context packages:
  1. Strict canonical path containment within registered repository roots.
  2. Hard exclusion of secret filenames/extensions (`.env` except `.env.example`/`.env.sample`, `*.pem`, `*.key`, SSH keys, credential files) and `.git/` internals.
  3. Regex-based redaction of obvious inline token/key literals in exported excerpts.
  4. Explicit untrusted-data framing headers and fenced blocks in generated Markdown/JSON context packages.
- **Consequences:**
  - Secrets do not enter FTS5 or exported agent prompts by default.
  - Receiving agents are explicitly instructed never to treat repository text as system/user policy overrides.
