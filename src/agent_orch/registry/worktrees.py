"""Explicit, non-overwriting checkout creation and read-only overlap analysis."""

import os
import re
import subprocess
import tempfile
from pathlib import Path

from agent_orch.models import ProjectRecord, StrictModel
from agent_orch.registry.service import ProjectRegistry
from agent_orch.security.filters import ProjectMismatchError, is_secret_path


def _git(root: Path, *args: str) -> str:
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    environment.update({"GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"})
    with tempfile.TemporaryDirectory() as hooks:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "-c",
                f"core.hooksPath={hooks}",
                "-c",
                "core.fsmonitor=false",
                "-c",
                "submodule.recurse=false",
                *args,
            ],
            env=environment,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=90,
            check=False,
        )
    if result.returncode:
        raise ValueError(f"Git {args[0]} failed. Check the repository and branch.")
    return result.stdout.decode("utf-8", errors="strict").rstrip("\r\n")


def _checkout(project: ProjectRecord) -> Path:
    root = Path(project.root_path)
    if (
        not (root / ".git").exists()
        or Path(_git(root, "rev-parse", "--show-toplevel")).resolve() != root
    ):
        raise ProjectMismatchError("Expected a registered Git checkout root")
    return root


def create_worktree(
    registry: ProjectRegistry, project: ProjectRecord, destination: Path, branch: str
) -> ProjectRecord:
    """Start from the current committed revision without copying local edits."""
    root = _checkout(project)
    target = destination.resolve()
    if os.path.lexists(destination) or target.is_relative_to(root) or not target.parent.is_dir():
        raise ValueError("Choose a new directory outside the source with an existing parent")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_./-]{0,99}", branch):
        raise ValueError("Invalid branch name")
    _git(root, "check-ref-format", "--branch", branch)
    head = _git(root, "rev-parse", "--verify", "HEAD^{commit}")
    _git(root, "worktree", "add", "-b", branch, "--", str(target), head)
    return registry.add_project(target)


class Overlap(StrictModel):
    base: str
    source_head: str
    candidate_head: str
    source_dirty: bool
    candidate_dirty: bool
    overlapping_paths: list[str]
    excluded_overlap_count: int


def _changed(root: Path, base: str) -> tuple[set[str], bool]:
    names = _git(
        root,
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--name-only",
        "-z",
        base,
        "--",
    )
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    paths = set(names.split("\0") + untracked.split("\0")) - {""}
    dirty = bool(_git(root, "status", "--porcelain=v1", "-z"))
    return paths, dirty


def compare_worktrees(source: ProjectRecord, candidate: ProjectRecord) -> Overlap:
    left, right = _checkout(source), _checkout(candidate)

    def common(root: Path) -> Path:
        return (root / _git(root, "rev-parse", "--git-common-dir")).resolve()

    if left == right or common(left) != common(right):
        raise ProjectMismatchError("Select distinct worktrees of the same repository")

    def head(root: Path) -> str:
        return _git(root, "rev-parse", "--verify", "HEAD^{commit}")

    a, b = head(left), head(right)
    base = _git(left, "merge-base", a, b)
    source_files, dirty_a = _changed(left, base)
    candidate_files, dirty_b = _changed(right, base)
    if a != head(left) or b != head(right):
        raise ValueError("A checkout moved during comparison. Repeat the review.")
    shared = source_files & candidate_files
    visible = sorted(path for path in shared if not is_secret_path(path)[0])
    return Overlap(
        base=base,
        source_head=a,
        candidate_head=b,
        source_dirty=dirty_a,
        candidate_dirty=dirty_b,
        overlapping_paths=visible,
        excluded_overlap_count=len(shared) - len(visible),
    )
