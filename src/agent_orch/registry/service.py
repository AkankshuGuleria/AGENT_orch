"""Multi-project workspace registry with immutable project and worktree identities."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import uuid
from pathlib import Path
from typing import Any

from agent_orch.models import GitState, ProjectRecord, utc_now_iso
from agent_orch.storage.repository import WorkspaceRepository


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "project"


def detect_git_state(root_path: Path) -> GitState:
    """Inspect branch, HEAD commit, common-dir, root commit, and dirty files read-only via git."""
    git_marker = root_path / ".git"
    if not git_marker.exists():
        return GitState(is_git_repo=False)

    def _run_git(*args: str) -> tuple[int, str]:
        try:
            proc = subprocess.run(
                ["git", "-C", str(root_path), *args],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                check=False,
            )
            return proc.returncode, proc.stdout.rstrip("\r\n")
        except (OSError, subprocess.SubprocessError):
            return 1, ""

    rc_branch, branch = _run_git("rev-parse", "--abbrev-ref", "HEAD")
    rc_head, head = _run_git("rev-parse", "--short", "HEAD")
    rc_common, common_dir_raw = _run_git("rev-parse", "--git-common-dir")
    rc_roots, roots_raw = _run_git("rev-list", "--max-parents=0", "HEAD")
    rc_status, status_out = _run_git("--no-optional-locks", "status", "--porcelain=v1", "-z")

    common_dir: str | None = None
    if rc_common == 0 and common_dir_raw:
        common_path = Path(common_dir_raw)
        if not common_path.is_absolute():
            common_path = root_path / common_path
        common_dir = os.path.realpath(common_path)

    root_commit = roots_raw.splitlines()[0].strip() if rc_roots == 0 and roots_raw else None

    changed: list[str] = []
    if rc_status == 0 and status_out:
        entries = iter(status_out.split("\0"))
        for entry in entries:
            if len(entry) > 3:
                changed.append(entry[3:])
                if "R" in entry[:2] or "C" in entry[:2]:
                    next(entries, None)  # The old path follows a rename/copy record.

    return GitState(
        is_git_repo=True,
        branch=branch if rc_branch == 0 and branch else None,
        head_commit=head if rc_head == 0 and head else None,
        common_dir=common_dir,
        root_commit=root_commit,
        dirty=bool(changed),
        changed_files=changed[:50],
    )


def compute_repo_and_worktree_identity(
    canonical_root: Path, git_state: GitState
) -> tuple[str, str]:
    """Derive deterministic logical `repo_identity` and distinct checkout `worktree_id`."""
    if git_state.is_git_repo and (git_state.common_dir or git_state.root_commit):
        seed = git_state.root_commit or git_state.common_dir or str(canonical_root)
        repo_id = "repo:" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    else:
        repo_id = "path:" + hashlib.sha256(str(canonical_root).encode("utf-8")).hexdigest()[:16]
    wt_id = "wt:" + hashlib.sha256(str(canonical_root).encode("utf-8")).hexdigest()[:16]
    return repo_id, wt_id


def detect_tech_stack(root_path: Path) -> list[str]:
    """Infer technical stack markers from top-level project files without executing code."""
    markers: list[tuple[str, str]] = [
        ("pyproject.toml", "python"),
        ("setup.py", "python"),
        ("requirements.txt", "python"),
        ("package.json", "javascript/node"),
        ("tsconfig.json", "typescript"),
        ("Cargo.toml", "rust"),
        ("go.mod", "go"),
        ("pom.xml", "java"),
        ("build.gradle", "java"),
        ("CMakeLists.txt", "c/c++"),
        ("project.godot", "gdscript/godot"),
    ]
    detected: list[str] = []
    for filename, label in markers:
        if (root_path / filename).is_file() and label not in detected:
            detected.append(label)

    for item in root_path.iterdir():
        if item.is_file() and item.suffix.lower() == ".csproj" and "csharp" not in detected:
            detected.append("csharp")
        elif item.is_file() and item.suffix.lower() == ".sql" and "sql" not in detected:
            detected.append("sql")
    return detected


class ProjectRegistry:
    """Manages isolated multi-project and multi-worktree registration, switching, and inspection."""

    def __init__(self, repo: WorkspaceRepository) -> None:
        self.repo = repo

    def add_project(self, path: Path, name: str | None = None) -> ProjectRecord:
        canonical_root = Path(os.path.realpath(path))
        if not canonical_root.is_dir():
            raise FileNotFoundError(f"Project directory does not exist: {path}")

        existing = self.repo.get_project(str(canonical_root))
        git_state = detect_git_state(canonical_root)
        repo_identity, worktree_id = compute_repo_and_worktree_identity(canonical_root, git_state)
        stack = detect_tech_stack(canonical_root)
        now = utc_now_iso()

        if existing is not None:
            updated = existing.model_copy(
                update={
                    "repo_identity": repo_identity,
                    "worktree_id": worktree_id,
                    "stack": stack or existing.stack,
                    "git_branch": git_state.branch,
                    "git_head": git_state.head_commit,
                    "git_dirty": git_state.dirty,
                    "updated_at": now,
                }
            )
            self.repo.upsert_project(updated)
            if self.repo.get_active_project_id() is None:
                self.repo.set_active_project(updated.project_id)
            return updated

        display_name = name.strip() if name else canonical_root.name
        base_slug = _slugify(display_name)
        slug = base_slug
        suffix = 2
        while self.repo.get_project(slug) is not None:
            slug = f"{base_slug}-{suffix}"
            suffix += 1

        record = ProjectRecord(
            project_id=str(uuid.uuid4()),
            slug=slug,
            name=display_name,
            root_path=str(canonical_root),
            repo_identity=repo_identity,
            worktree_id=worktree_id,
            stack=stack,
            git_branch=git_state.branch,
            git_head=git_state.head_commit,
            git_dirty=git_state.dirty,
            state_fingerprint="",
            index_generation=0,
            last_index_status="never",
            last_index_error=None,
            last_indexed_at=None,
            created_at=now,
            updated_at=now,
        )
        self.repo.upsert_project(record)
        if self.repo.get_active_project_id() is None:
            self.repo.set_active_project(record.project_id)
        return record

    def list_projects(self) -> tuple[list[ProjectRecord], str | None]:
        return self.repo.list_projects(), self.repo.get_active_project_id()

    def use_project(self, identifier: str) -> ProjectRecord:
        project = self.repo.get_project(identifier)
        if project is None:
            raise KeyError(f"Unknown project '{identifier}'")
        self.repo.set_active_project(project.project_id)
        return project

    def resolve_project(self, identifier: str | None = None) -> ProjectRecord:
        """Resolve an explicit project override or the active project without mutating state."""
        if identifier is not None:
            project = self.repo.get_project(identifier)
            if project is None:
                raise KeyError(f"Unknown project '{identifier}'")
            return project
        active = self.repo.get_active_project()
        if active is None:
            raise KeyError("No active project selected. Run `agent-orch project add <path>` first.")
        return active

    def inspect_project(self, identifier: str | None = None) -> dict[str, Any]:
        project = self.resolve_project(identifier)
        root = Path(project.root_path)
        git_state = detect_git_state(root) if root.is_dir() else GitState()
        stats = self.repo.get_project_stats(project.project_id)
        snapshots = self.repo.list_context_snapshots(project.project_id, limit=5)
        return {
            "project": project.model_dump(),
            "git": git_state.model_dump(),
            "index_stats": stats,
            "recent_snapshots": snapshots,
        }
