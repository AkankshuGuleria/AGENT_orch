"""Task DAG scheduling, deadlock/conflict detection, and gated integration (M5.1-M5.4)."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import Field

from agent_orch.adapters.cartograph import CartographAdapter
from agent_orch.indexing.discovery import discover_repository_files
from agent_orch.models import (
    ProjectRecord,
    StrictModel,
    TaskEventRecord,
    TaskRecord,
    TaskRole,
    TaskStatus,
    ToolAvailability,
)
from agent_orch.registry.worktrees import Overlap, compare_worktrees
from agent_orch.security.filters import ProjectMismatchError, sanitize_external_text
from agent_orch.tasks.journal import TaskJournalService
from agent_orch.tasks.verification import Check, observe

_ACTIVE_TASK_STATUSES = frozenset({TaskStatus.OPEN, TaskStatus.IN_PROGRESS, TaskStatus.BLOCKED})


class DeadlockReport(StrictModel):
    """Cycles or permanently blocked prerequisites inside a checkout's task graph."""

    project_id: str
    worktree_id: str
    deadlocked_task_ids: list[str] = Field(default_factory=list)
    blocked_on_cancelled: dict[str, list[str]] = Field(default_factory=dict)
    cycle_paths: list[list[str]] = Field(default_factory=list)


class FileLockConflict(StrictModel):
    """Overlapping repository file ownership claimed across active tasks."""

    rel_path: str
    conflicting_task_ids: list[str] = Field(default_factory=list)
    owners: list[str] = Field(default_factory=list)


class DispatchPlan(StrictModel):
    """Outcome of role- and conflict-aware task scheduling."""

    project_id: str
    worktree_id: str
    ready_tasks: list[TaskRecord] = Field(default_factory=list)
    dispatched: list[TaskRecord] = Field(default_factory=list)
    skipped_file_conflict: dict[str, list[str]] = Field(default_factory=dict)
    deadlocks: DeadlockReport
    duplicate_objectives: list[list[str]] = Field(default_factory=list)


class IntegrationGateResult(StrictModel):
    """Non-destructive pre-integration verification and conflict report (M5.3-M5.4)."""

    source_project_id: str
    candidate_project_id: str
    source_dirty: bool
    candidate_dirty: bool
    overlapping_paths: list[str] = Field(default_factory=list)
    excluded_overlap_count: int = 0
    cartograph_diff_status: Literal["available", "unavailable", "error"]
    cartograph_diff_summary: str | None = None
    candidate_verification_passed: bool
    verified_files: list[str] = Field(default_factory=list)
    failed_files: list[str] = Field(default_factory=list)
    approved_for_integration: bool
    blocking_reasons: list[str] = Field(default_factory=list)


def _normalize_objective(raw: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", raw.lower()))


def _task_file_refs(task: TaskRecord) -> list[str]:
    return [
        ref.replace("\\", "/").lstrip("/")
        for ref in task.linked_refs
        if not ref.startswith("ev:")
    ]


class TaskOrchestrator:
    """Coordinate ready-queue dispatch, deadlock checks, file locks, and worktree gates."""

    def __init__(
        self,
        journal: TaskJournalService,
        cartograph: CartographAdapter | None = None,
    ) -> None:
        self.journal = journal
        self.repo = journal.repo
        self.cartograph = cartograph or CartographAdapter()

    def _edges_for_checkout(self, project: ProjectRecord) -> list[tuple[str, str]]:
        with self.repo.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT d.task_id, d.prerequisite
                FROM task_dependencies d
                JOIN tasks t ON t.task_id = d.task_id
                WHERE t.project_id = ? AND t.worktree_id = ?
                """,
                (project.project_id, project.worktree_id),
            ).fetchall()
        return [(str(r["task_id"]), str(r["prerequisite"])) for r in rows]

    def detect_deadlocks(self, project: ProjectRecord) -> DeadlockReport:
        """Detect dependency cycles and tasks permanently blocked on cancelled prerequisites."""
        tasks = self.repo.list_tasks(
            project_id=project.project_id, worktree_id=project.worktree_id, limit=5000
        )
        by_id = {t.task_id: t for t in tasks}
        deps: dict[str, list[str]] = defaultdict(list)
        for tid, prereq in self._edges_for_checkout(project):
            deps[tid].append(prereq)

        # 1. Dependency cycle detection (3-color DFS over task -> prerequisite edges)
        color: dict[str, int] = {}
        stack: list[str] = []
        cycles: list[list[str]] = []
        cycle_nodes: set[str] = set()

        def dfs(node: str) -> None:
            color[node] = 1
            stack.append(node)
            for nxt in deps.get(node, ()):
                st = color.get(nxt, 0)
                if st == 1:
                    idx = stack.index(nxt)
                    cyc = [*stack[idx:], nxt]
                    cycles.append(cyc)
                    cycle_nodes.update(cyc)
                elif st == 0 and nxt in by_id:
                    dfs(nxt)
            stack.pop()
            color[node] = 2

        for tid in sorted(by_id):
            if color.get(tid, 0) == 0:
                dfs(tid)

        # 2. Transitive dependency on cancelled tasks
        cancelled_cache: dict[str, list[str]] = {}

        def cancelled_roots(tid: str, visiting: set[str]) -> list[str]:
            if tid in cancelled_cache:
                return cancelled_cache[tid]
            if tid in visiting:
                return []
            task = by_id.get(tid)
            if task is not None and task.status == TaskStatus.CANCELLED:
                return [tid]
            visiting.add(tid)
            found: list[str] = []
            for pre in deps.get(tid, ()):
                for c_id in cancelled_roots(pre, visiting):
                    if c_id not in found:
                        found.append(c_id)
            visiting.remove(tid)
            cancelled_cache[tid] = found
            return found

        blocked_cancelled: dict[str, list[str]] = {}
        for tid, task in sorted(by_id.items()):
            if task.status in _ACTIVE_TASK_STATUSES:
                roots = cancelled_roots(tid, set())
                if roots:
                    blocked_cancelled[tid] = roots

        deadlocked = sorted(cycle_nodes | set(blocked_cancelled))
        return DeadlockReport(
            project_id=project.project_id,
            worktree_id=project.worktree_id,
            deadlocked_task_ids=deadlocked,
            blocked_on_cancelled=blocked_cancelled,
            cycle_paths=cycles,
        )

    def detect_duplicate_tasks(self, project: ProjectRecord) -> list[list[str]]:
        """Group active tasks sharing identical normalized objectives."""
        tasks = self.repo.list_tasks(
            project_id=project.project_id, worktree_id=project.worktree_id, limit=1000
        )
        groups: dict[str, list[str]] = defaultdict(list)
        for task in tasks:
            if task.status in _ACTIVE_TASK_STATUSES:
                norm = _normalize_objective(task.objective)
                if norm:
                    groups[norm].append(task.task_id)
        return [sorted(ids) for ids in groups.values() if len(ids) > 1]

    def detect_file_conflicts(self, project: ProjectRecord) -> list[FileLockConflict]:
        """Detect file paths locked concurrently across multiple in-progress tasks."""
        in_prog = self.repo.list_tasks(
            project_id=project.project_id,
            worktree_id=project.worktree_id,
            status=TaskStatus.IN_PROGRESS,
            limit=500,
        )
        by_path: dict[str, list[TaskRecord]] = defaultdict(list)
        for task in in_prog:
            for rp in _task_file_refs(task):
                by_path[rp].append(task)
        conflicts: list[FileLockConflict] = []
        for rp, holders in sorted(by_path.items()):
            if len(holders) > 1:
                conflicts.append(
                    FileLockConflict(
                        rel_path=rp,
                        conflicting_task_ids=[h.task_id for h in holders],
                        owners=[h.owner or "unowned" for h in holders],
                    )
                )
        return conflicts

    def dispatch_ready(
        self,
        project: ProjectRecord,
        *,
        actor: str,
        role: TaskRole | None = None,
        limit: int = 1,
        lease_seconds: int = 300,
        dry_run: bool = False,
    ) -> DispatchPlan:
        """Select and atomically claim non-conflicting ready tasks up to `limit`."""
        if limit < 1:
            raise ValueError("Dispatch limit must be >= 1.")
        deadlocks = self.detect_deadlocks(project)
        duplicates = self.detect_duplicate_tasks(project)
        ready = self.repo.ready_tasks(project, role=role)

        in_prog = self.repo.list_tasks(
            project_id=project.project_id,
            worktree_id=project.worktree_id,
            status=TaskStatus.IN_PROGRESS,
            limit=500,
        )
        held_paths: set[str] = set()
        for active in in_prog:
            held_paths.update(_task_file_refs(active))

        dispatched: list[TaskRecord] = []
        skipped_conflicts: dict[str, list[str]] = {}
        deadlocked_set = set(deadlocks.deadlocked_task_ids)

        for candidate in ready:
            if candidate.task_id in deadlocked_set:
                continue
            cand_refs = set(_task_file_refs(candidate))
            overlap = sorted(cand_refs & held_paths)
            if overlap:
                skipped_conflicts[candidate.task_id] = overlap
                continue
            if len(dispatched) >= limit:
                continue
            if not dry_run:
                claimed, _ = self.journal.claim_task(
                    project,
                    candidate.task_id,
                    actor=actor,
                    expected_version=candidate.version,
                    lease_seconds=lease_seconds,
                )
                dispatched.append(claimed)
            else:
                dispatched.append(candidate)
            held_paths.update(cand_refs)

        return DispatchPlan(
            project_id=project.project_id,
            worktree_id=project.worktree_id,
            ready_tasks=ready,
            dispatched=dispatched,
            skipped_file_conflict=skipped_conflicts,
            deadlocks=deadlocks,
            duplicate_objectives=duplicates,
        )

    def cancel_task(
        self,
        project: ProjectRecord,
        task_id: str,
        *,
        actor: str,
        expected_version: int,
        reason: str,
    ) -> tuple[TaskRecord, TaskEventRecord]:
        """Cancel a task cleanly while keeping its dependency impact auditable."""
        clean_reason = sanitize_external_text(reason).strip()
        if not clean_reason:
            raise ValueError("Cancellation requires a non-empty reason.")
        return self.journal.update_task(
            project,
            task_id,
            actor=actor,
            expected_version=expected_version,
            status=TaskStatus.CANCELLED,
            next_action=f"Cancelled: {clean_reason}",
        )

    def gate_worktree_integration(
        self,
        source: ProjectRecord,
        candidate: ProjectRecord,
        *,
        candidate_task_id: str | None = None,
        use_cartograph: bool = True,
        run_syntax_checks: bool = True,
    ) -> IntegrationGateResult:
        """Evaluate uncommitted user work, overlap, Cartograph diff, and verification gates."""
        overlap: Overlap = compare_worktrees(source, candidate)
        blocking: list[str] = []

        if overlap.source_dirty:
            blocking.append(
                "Target checkout has uncommitted local changes; "
                "never overwrite uncommitted user work."
            )

        cand_root = Path(candidate.root_path)
        discovered = {f.rel_path: f for f in discover_repository_files(cand_root).files}

        # Verify candidate checkout via linked observed verification or isolated syntax checks
        verified_files: list[str] = []
        failed_files: list[str] = []
        cand_passed = False

        if candidate_task_id is not None:
            pkg, _ = self.journal.resume_task(
                candidate, candidate_task_id, token_budget=65536, tokenizer_spec="estimate"
            )
            last_v = pkg.last_verification
            if (
                last_v is not None
                and last_v.is_current
                and last_v.is_machine_verified
                and last_v.result == "passed"
            ):
                cand_passed = True
                ver_recs = self.repo.list_verifications(
                    candidate_task_id,
                    project_id=candidate.project_id,
                    worktree_id=candidate.worktree_id,
                    limit=20,
                )
                matched_ver = next(
                    (vr for vr in ver_recs if vr.verification_id == last_v.verification_id),
                    None,
                )
                verified_files = sorted(matched_ver.tested_files) if matched_ver else []
            else:
                blocking.append(
                    f"Candidate task '{candidate_task_id}' lacks current observed passing "
                    "verification."
                )
        elif run_syntax_checks:
            py_json_files = [
                f for f in discovered.values() if f.language in {"python", "json"}
            ]
            if not py_json_files:
                blocking.append("No Python/JSON files verified and no passing --task supplied.")
            else:
                all_ok = True
                for dfile in py_json_files:
                    chk = Check.PYTHON if dfile.language == "python" else Check.JSON
                    status, _ = observe(chk, dfile)
                    if status == "passed":
                        verified_files.append(dfile.rel_path)
                    else:
                        all_ok = False
                        failed_files.append(dfile.rel_path)
                cand_passed = all_ok and bool(verified_files)
                if not cand_passed:
                    blocking.append(
                        f"Candidate isolated syntax verification failed: {', '.join(failed_files)}"
                    )
        else:
            blocking.append("Integration verification required before approving merge.")

        # Optional Cartograph architectural diff
        diff_status: Literal["available", "unavailable", "error"] = "unavailable"
        diff_summary: str | None = None
        if use_cartograph:
            cap = self.cartograph.probe_capabilities()
            if cap.status == ToolAvailability.AVAILABLE:
                diff_res = self.cartograph.diff_trees(
                    Path(source.root_path), cand_root, allowed_files=set(discovered)
                )
                if diff_res.get("ok"):
                    diff_status = "available"
                    diff_summary = sanitize_external_text(str(diff_res.get("data", {})))[:400]
                elif diff_res.get("available"):
                    diff_status = "error"
                    diff_summary = sanitize_external_text(str(diff_res.get("error") or ""))[:200]

        if (
            source.project_id == candidate.project_id
            and source.worktree_id == candidate.worktree_id
        ):
            raise ProjectMismatchError("Candidate must differ from target checkout.")

        return IntegrationGateResult(
            source_project_id=source.project_id,
            candidate_project_id=candidate.project_id,
            source_dirty=overlap.source_dirty,
            candidate_dirty=overlap.candidate_dirty,
            overlapping_paths=overlap.overlapping_paths,
            excluded_overlap_count=overlap.excluded_overlap_count,
            cartograph_diff_status=diff_status,
            cartograph_diff_summary=diff_summary,
            candidate_verification_passed=cand_passed,
            verified_files=sorted(verified_files),
            failed_files=sorted(failed_files),
            approved_for_integration=(cand_passed and not blocking),
            blocking_reasons=blocking,
        )
