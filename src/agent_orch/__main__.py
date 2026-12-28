"""Allow `python -m agent_orch` execution without runpy import warnings."""

from agent_orch.cli.app import main

if __name__ == "__main__":
    main()
