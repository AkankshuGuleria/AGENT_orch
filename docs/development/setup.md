# Developer Setup & Verification

## Installation

```bash
pip install --no-build-isolation -e ".[dev]"
```
Or run without installation:
```bash
PYTHONPATH=src python -m agent_orch.cli.app doctor
```

## Running Tests & Static Checks

```bash
pytest -q
ruff check src tests
mypy src
```

## Optional Cartograph Integration

Install `cartograph` (`https://github.com/Rexy-5097/cartograph`) and ensure `cartograph` is in `PATH`, or configure `CARTOGRAPH_BIN`. Run `agent-orch doctor` to verify version and capabilities.
