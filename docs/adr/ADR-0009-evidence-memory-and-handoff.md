# ADR-0009 Evidence-bound memory and local handoffs

Accepted 2026-12-28

## Context

A file may change without a commit. A private claim or imported handoff can be stale, contradictory or untrusted. The local journal already records ordered versioned task events.

## Decision

Schema v4 stores one reported statement with its layer, topic, project, checkout, path, line, observed commit and SHA-256. User claims always carry heuristic confidence. A unique key deduplicates repeated claims with the same evidence. Read-time file checks exclude drift before testing for different statements under the same topic. The seven layers classify records, with no automatic expiry or shared namespace.

Sharing requires an explicit matching procedure from a closed catalog, a destination project and independent destination evidence. Free-form text, source identifiers and paths stay private. Copies have independent lifetimes.

Schema v5 adds optional role labels and immutable edges from new tasks to existing prerequisites in the same checkout. Creation order prevents cycles. SQLite checks readiness inside the write transaction for claims and completion. Role labels help select work. Existing ownership and version checks still govern writes.

Portable bundles carry journal state, reported progress and changes in file hashes since indexing. A receiver regenerates the bundle from the local workspace, ignoring generated time and token estimate during comparison. It uses only the regenerated data. Syntax checks consume discovered bytes in a separate isolated interpreter and return a classification without running the submitted code.

## Consequences

Memory lookup and validation read the visible inventory. Project files remain local. A bundle alone cannot recreate the journal. Backups include private data from all projects and require protected local storage. The journal audit detects continuity errors but provides no cryptographic authentication.
