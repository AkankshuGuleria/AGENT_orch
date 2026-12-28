"""Project registry exports."""

from agent_orch.registry.service import ProjectRegistry, detect_git_state, detect_tech_stack

__all__ = ["ProjectRegistry", "detect_git_state", "detect_tech_stack"]
