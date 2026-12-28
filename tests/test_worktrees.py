import subprocess
from pathlib import Path

import pytest

from agent_orch.cli.app import RuntimeServices
from agent_orch.registry.worktrees import compare_worktrees, create_worktree
from agent_orch.security.filters import ProjectMismatchError


def test_isolated_checkout_preserves_edits_and_detects_overlap(
    tmp_path: Path, workspace_home: Path
) -> None:
    root = tmp_path / "source"
    root.mkdir()

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)

    git("init")
    path = root / "entry point.py"
    path.write_text("original")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "seed")
    path.write_text("private local edits")
    svc = RuntimeServices(workspace_home)
    project = svc.registry.add_project(root)
    dest = tmp_path / "candidate"
    with pytest.raises(ValueError):
        create_worktree(svc.registry, project, root / "nested", "bad")
    with pytest.raises(ValueError):
        create_worktree(svc.registry, project, dest, "--force")
    candidate = create_worktree(svc.registry, project, dest, "review/first")
    assert svc.registry.resolve_project().project_id == project.project_id
    assert (dest / path.name).read_text() == "original"
    (dest / path.name).write_text("candidate")
    for repo in (root, dest):
        (repo / ".env").write_text("excluded")
    overlap = compare_worktrees(project, candidate)
    assert overlap.overlapping_paths == [path.name]
    assert overlap.excluded_overlap_count == 1
    assert overlap.source_dirty and overlap.candidate_dirty
    with pytest.raises(ProjectMismatchError):
        compare_worktrees(project, project)
    with pytest.raises(ValueError):
        create_worktree(svc.registry, project, dest, "another")
    assert path.read_text() == "private local edits"
