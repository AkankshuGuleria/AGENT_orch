"""Portable handoffs reconstructed from local state before use."""

from enum import StrEnum
from pathlib import Path
from typing import Literal

from agent_orch.indexing.discovery import compute_state_fingerprint, discover_repository_files
from agent_orch.models import ProjectRecord, ResumePackage, StrictModel, TaskEventKind
from agent_orch.security.filters import ProjectMismatchError, is_secret_path
from agent_orch.tasks.journal import TaskJournalService


class Audience(StrEnum):
    CODEX = "codex"
    CLAUDE = "claude"
    CLINE = "cline"
    LOCAL = "generic-local"


class FileChange(StrictModel):
    path: str
    indexed_sha256: str | None
    live_sha256: str | None


class Handoff(StrictModel):
    version: Literal[1] = 1
    target: Audience
    resume: ResumePackage
    changes_since_index: list[FileChange] | None
    progress_notes: list[str]

    def render(self) -> str:
        """Keep repository data in JSON even inside a target-specific prompt."""
        data = self.model_dump_json()
        match self.target:
            case Audience.CODEX:
                return "Check AGENTS.md and the worktree before applying the next action.\n" + data
            case Audience.CLAUDE:
                return "<handoff>\n" + data.replace("<", r"\u003c") + "\n</handoff>"
            case Audience.CLINE:
                return "Review acceptance criteria in Plan mode before switching to Act.\n" + data
            case Audience.LOCAL:
                return data


def build_handoff(
    journal: TaskJournalService, project: ProjectRecord, task_id: str, target: Audience
) -> Handoff:
    """Export local task state and content deltas without copying raw patches."""
    root = Path(project.root_path)
    if not root.is_dir():
        raise ProjectMismatchError("Checkout unavailable")
    resume, _ = journal.resume_task(
        project,
        task_id,
        token_budget=65536,
        tokenizer_spec="estimate",
        counted_target="serialized_json",
    )
    files = discover_repository_files(root).files
    live = {f.rel_path: f.sha256 for f in files}
    if compute_state_fingerprint(live) != resume.live_fingerprint:
        raise ValueError("Checkout changed during handoff")
    changes = None
    if project.last_indexed_at:
        indexed = journal.repo.get_file_hashes(project.project_id)
        changes = [
            FileChange(path=path, indexed_sha256=indexed.get(path), live_sha256=live.get(path))
            for path in sorted(indexed.keys() | live.keys())
            if indexed.get(path) != live.get(path) and not is_secret_path(path)[0]
        ]
    events = journal.repo.list_task_events(
        resume.task.task_id, project_id=project.project_id, worktree_id=resume.worktree_id, limit=-1
    )
    superseded = {e.supersedes_event_id for e in events}
    notes = [
        e.summary
        for e in events
        if e.event_kind == TaskEventKind.NOTE and e.event_id not in superseded
    ]
    if not events or events[-1].task_version != resume.task.version:
        raise ValueError("Task changed during handoff")
    return Handoff(target=target, resume=resume, changes_since_index=changes, progress_notes=notes)


def verify_handoff(journal: TaskJournalService, project: ProjectRecord, bundle: Handoff) -> Handoff:
    """Never trust an imported prompt, path, or verification claim."""
    if (project.project_id, project.worktree_id) != (
        bundle.resume.project_id,
        bundle.resume.worktree_id,
    ):
        raise ProjectMismatchError("Handoff belongs to another checkout")
    fresh = build_handoff(journal, project, bundle.resume.task.task_id, bundle.target)
    exclude = {"resume": {"generated_at", "estimated_tokens"}}
    if fresh.model_dump(exclude=exclude) != bundle.model_dump(exclude=exclude):
        raise ValueError("Stale or modified handoff. Export a new bundle.")
    return fresh
