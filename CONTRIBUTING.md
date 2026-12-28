# Contributing to Agent_Orch

## Development Environment

Requirements:
- Python 3.12+
- Git 2.40+
- Optional: `cartograph` binary in `PATH` (for cross-stack TypeScript/Python resolution)

Install in editable mode:
```bash
pip install --no-build-isolation -e .
```
Or run directly with `PYTHONPATH=src`:
```bash
python -m agent_orch.cli.app --help
```

## Verification Before Submitting Changes

```bash
pytest -q
ruff check src tests
mypy src
```

## Engineering Standards

1. Add or update unit and negative/adversarial tests for every behavior change.
2. Never add a language, adapter, or feature claim to `README.md` or CLI output unless it is implemented and verified by tests.
3. Preserve explicit `verified` / `heuristic` / `unknown` provenance distinctions.
4. Record architectural changes in `docs/adr/` and update `DECISIONS.md`, `CHANGELOG.md`, and `CHECKPOINTS.md`.
