"""Deterministic External Reasoning State Machine persisted in SQLite (M4.4)."""

from __future__ import annotations

import json
import uuid
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field

from agent_orch.adapters.models import AdapterProbeResult
from agent_orch.adapters.providers import build_default_adapters
from agent_orch.adapters.router import ModelRouter, RoutingPolicy
from agent_orch.memory import Layer, MemoryStore
from agent_orch.models import ProjectRecord, StrictModel, utc_now_iso
from agent_orch.security.filters import ProjectMismatchError, sanitize_external_text
from agent_orch.storage.db import Database
from agent_orch.storage.repository import WorkspaceRepository

FailureClass = Literal[
    "syntax",
    "test_failure",
    "stale_context",
    "budget_exceeded",
    "model_error",
    "security_policy",
    "unknown",
]


class WorkflowPhase(StrEnum):
    UNDERSTAND = "UNDERSTAND"
    DECOMPOSE = "DECOMPOSE"
    INVESTIGATE = "INVESTIGATE"
    HYPOTHESIZE = "HYPOTHESIZE"
    PLAN = "PLAN"
    IMPLEMENT = "IMPLEMENT"
    VERIFY = "VERIFY"
    REVIEW = "REVIEW"
    RECOVER = "RECOVER"
    LEARN = "LEARN"
    COMPLETED = "COMPLETED"
    ESCALATED = "ESCALATED"


class WorkflowError(ValueError):
    """Raised when a reasoning workflow transition violates phase or safety invariants."""


class SubTaskItem(StrictModel):
    subtask_id: str
    description: str
    status: Literal["pending", "in_progress", "done", "failed"] = "pending"
    verification_cmd: str = ""


class HypothesisRecord(StrictModel):
    hypothesis_id: str
    summary: str
    assumptions: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    complexity: Literal["low", "medium", "high"] = "medium"
    risk: Literal["low", "medium", "high"] = "medium"
    status: Literal["candidate", "selected", "rejected", "validated", "falsified"] = "candidate"


class FailureRecord(StrictModel):
    phase: WorkflowPhase
    failure_class: FailureClass
    summary: str
    retry_attempt: int
    recorded_at: str


class PhaseTransition(StrictModel):
    from_phase: WorkflowPhase
    to_phase: WorkflowPhase
    reason: str
    timestamp: str


class ReasoningRun(StrictModel):
    run_id: str
    project_id: str
    worktree_id: str
    task_id: str | None = None
    objective: str
    phase: WorkflowPhase
    status: Literal["active", "awaiting_approval", "completed", "escalated", "failed"] = "active"
    subtasks: list[SubTaskItem] = Field(default_factory=list)
    investigated_files: list[str] = Field(default_factory=list)
    investigation_notes: list[str] = Field(default_factory=list)
    hypotheses: list[HypothesisRecord] = Field(default_factory=list)
    selected_hypothesis_id: str | None = None
    alternatives_compared: list[str] = Field(default_factory=list)
    plan_summary: str = ""
    verification_evidence: list[str] = Field(default_factory=list)
    review_notes: str = ""
    learned_lessons: list[str] = Field(default_factory=list)
    failure_records: list[FailureRecord] = Field(default_factory=list)
    retry_count: int = 0
    max_retries: int = 2
    current_adapter_id: str | None = None
    escalated_from: str | None = None
    escalation_target: AdapterProbeResult | None = None
    requires_human_approval: bool = False
    approval_granted: bool | None = None
    approval_actor: str | None = None
    approval_reason: str | None = None
    phase_history: list[PhaseTransition] = Field(default_factory=list)
    created_at: str
    updated_at: str


class ReasoningWorkflowEngine:
    """Persist, guard, and advance structured engineering reasoning runs."""

    def __init__(
        self,
        db: Database,
        repo: WorkspaceRepository,
        router: ModelRouter | None = None,
    ) -> None:
        self.db = db
        self.repo = repo
        self.router = router

    def _router_for(self, project: ProjectRecord) -> ModelRouter:
        if self.router is not None:
            return self.router
        return ModelRouter(build_default_adapters(repo_root=Path(project.root_path)))

    def _save(self, run: ReasoningRun) -> ReasoningRun:
        updated = run.model_copy(update={"updated_at": utc_now_iso()})
        with self.db.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO reasoning_runs(
                    run_id, project_id, worktree_id, task_id, objective,
                    phase, status, state_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    phase = excluded.phase,
                    status = excluded.status,
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (
                    updated.run_id,
                    updated.project_id,
                    updated.worktree_id,
                    updated.task_id,
                    updated.objective,
                    updated.phase.value,
                    updated.status,
                    updated.model_dump_json(),
                    updated.created_at,
                    updated.updated_at,
                ),
            )
        return updated

    def get_run(self, project: ProjectRecord, run_id: str) -> ReasoningRun:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT state_json FROM reasoning_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown reasoning run '{run_id}'")
        run = ReasoningRun.model_validate(json.loads(str(row["state_json"])))
        if run.project_id != project.project_id or run.worktree_id != project.worktree_id:
            raise ProjectMismatchError(
                f"Reasoning run '{run_id}' belongs to another checkout."
            )
        return run

    def list_runs(self, project: ProjectRecord, *, limit: int = 20) -> list[ReasoningRun]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT state_json FROM reasoning_runs
                WHERE project_id = ? AND worktree_id = ?
                ORDER BY updated_at DESC LIMIT ?
                """,
                (project.project_id, project.worktree_id, limit),
            ).fetchall()
        return [ReasoningRun.model_validate(json.loads(str(r["state_json"]))) for r in rows]

    def start(
        self,
        project: ProjectRecord,
        objective: str,
        *,
        task_id: str | None = None,
        high_impact: bool = False,
        max_retries: int = 2,
        routing_policy: RoutingPolicy | None = None,
    ) -> ReasoningRun:
        clean_obj = sanitize_external_text(objective).strip()
        if not clean_obj:
            raise ValueError("Workflow objective cannot be empty.")
        if max_retries < 0 or max_retries > 10:
            raise ValueError("max_retries must be between 0 and 10.")
        if task_id is not None:
            self.repo.get_task(
                task_id, project_id=project.project_id, worktree_id=project.worktree_id
            )
        decision = self._router_for(project).select(routing_policy)
        adapter_id = decision.selected.capabilities.adapter_id if decision.selected else None
        now = utc_now_iso()
        run = ReasoningRun(
            run_id=str(uuid.uuid4()),
            project_id=project.project_id,
            worktree_id=project.worktree_id,
            task_id=task_id,
            objective=clean_obj,
            phase=WorkflowPhase.UNDERSTAND,
            status="active",
            max_retries=max_retries,
            current_adapter_id=adapter_id,
            requires_human_approval=high_impact,
            phase_history=[
                PhaseTransition(
                    from_phase=WorkflowPhase.UNDERSTAND,
                    to_phase=WorkflowPhase.UNDERSTAND,
                    reason=f"Started workflow ({decision.rationale})",
                    timestamp=now,
                )
            ],
            created_at=now,
            updated_at=now,
        )
        return self._save(run)

    def _require_active(self, run: ReasoningRun, expected: set[WorkflowPhase]) -> None:
        if run.status in {"completed", "escalated", "failed"}:
            raise WorkflowError(f"Run '{run.run_id}' is already terminal ({run.status}).")
        if run.status == "awaiting_approval":
            raise WorkflowError(
                f"Run '{run.run_id}' is awaiting human approval before advancing."
            )
        if run.phase not in expected:
            allowed = ", ".join(p.value for p in sorted(expected, key=lambda x: x.value))
            raise WorkflowError(
                f"Invalid transition from {run.phase.value}; expected {allowed}."
            )

    def _advance(self, run: ReasoningRun, to_phase: WorkflowPhase, reason: str) -> ReasoningRun:
        history = list(run.phase_history)
        history.append(
            PhaseTransition(
                from_phase=run.phase,
                to_phase=to_phase,
                reason=sanitize_external_text(reason).strip(),
                timestamp=utc_now_iso(),
            )
        )
        return run.model_copy(update={"phase": to_phase, "phase_history": history})

    def decompose(
        self, project: ProjectRecord, run_id: str, subtasks: list[SubTaskItem]
    ) -> ReasoningRun:
        run = self.get_run(project, run_id)
        self._require_active(run, {WorkflowPhase.UNDERSTAND})
        if not subtasks:
            raise ValueError("DECOMPOSE requires at least one verifiable subtask.")
        updated = self._advance(
            run.model_copy(update={"subtasks": subtasks}),
            WorkflowPhase.DECOMPOSE,
            f"Decomposed objective into {len(subtasks)} subtask(s).",
        )
        return self._save(updated)

    def investigate(
        self,
        project: ProjectRecord,
        run_id: str,
        *,
        files: list[str],
        notes: list[str],
    ) -> ReasoningRun:
        run = self.get_run(project, run_id)
        self._require_active(run, {WorkflowPhase.DECOMPOSE})
        if not files and not notes:
            raise ValueError("INVESTIGATE requires cited files or investigation notes.")
        clean_notes = [sanitize_external_text(n).strip() for n in notes if n.strip()]
        updated = self._advance(
            run.model_copy(
                update={"investigated_files": files, "investigation_notes": clean_notes}
            ),
            WorkflowPhase.INVESTIGATE,
            f"Inspected {len(files)} file(s) with {len(clean_notes)} note(s).",
        )
        return self._save(updated)

    def hypothesize(
        self,
        project: ProjectRecord,
        run_id: str,
        *,
        hypotheses: list[HypothesisRecord],
        selected_id: str,
        alternatives_compared: list[str] | None = None,
    ) -> ReasoningRun:
        run = self.get_run(project, run_id)
        self._require_active(run, {WorkflowPhase.INVESTIGATE, WorkflowPhase.RECOVER})
        if not hypotheses:
            raise ValueError("HYPOTHESIZE requires at least one hypothesis.")
        marked: list[HypothesisRecord] = []
        found = False
        for hyp in hypotheses:
            if hyp.hypothesis_id == selected_id:
                found = True
                marked.append(hyp.model_copy(update={"status": "selected"}))
            elif hyp.status == "candidate":
                marked.append(hyp.model_copy(update={"status": "rejected"}))
            else:
                marked.append(hyp)
        if not found:
            raise ValueError(f"Selected hypothesis '{selected_id}' not found in candidates.")
        updated = self._advance(
            run.model_copy(
                update={
                    "hypotheses": marked,
                    "selected_hypothesis_id": selected_id,
                    "alternatives_compared": alternatives_compared or [],
                }
            ),
            WorkflowPhase.HYPOTHESIZE,
            f"Selected hypothesis '{selected_id}'.",
        )
        return self._save(updated)

    def plan(
        self, project: ProjectRecord, run_id: str, plan_summary: str
    ) -> ReasoningRun:
        run = self.get_run(project, run_id)
        self._require_active(run, {WorkflowPhase.HYPOTHESIZE, WorkflowPhase.RECOVER})
        clean_plan = sanitize_external_text(plan_summary).strip()
        if not clean_plan:
            raise ValueError("PLAN requires a non-empty plan_summary.")
        next_status: Literal["active", "awaiting_approval"] = (
            "awaiting_approval"
            if (run.requires_human_approval and run.approval_granted is not True)
            else "active"
        )
        updated = self._advance(
            run.model_copy(update={"plan_summary": clean_plan, "status": next_status}),
            WorkflowPhase.PLAN,
            clean_plan,
        )
        return self._save(updated)

    def approve(
        self,
        project: ProjectRecord,
        run_id: str,
        *,
        approved: bool,
        actor: str,
        reason: str,
    ) -> ReasoningRun:
        run = self.get_run(project, run_id)
        clean_actor = sanitize_external_text(actor).strip()
        clean_reason = sanitize_external_text(reason).strip()
        if not clean_actor or not clean_reason:
            raise ValueError("Approval requires non-empty actor and reason.")
        if not approved:
            updated = self._advance(
                run.model_copy(
                    update={
                        "approval_granted": False,
                        "approval_actor": clean_actor,
                        "approval_reason": clean_reason,
                        "status": "failed",
                    }
                ),
                run.phase,
                f"Human approval denied by {clean_actor}: {clean_reason}",
            )
            return self._save(updated)
        updated = self._advance(
            run.model_copy(
                update={
                    "approval_granted": True,
                    "approval_actor": clean_actor,
                    "approval_reason": clean_reason,
                    "status": "active",
                }
            ),
            run.phase,
            f"Human approval granted by {clean_actor}: {clean_reason}",
        )
        return self._save(updated)

    def implement(self, project: ProjectRecord, run_id: str, summary: str) -> ReasoningRun:
        run = self.get_run(project, run_id)
        if run.requires_human_approval and run.approval_granted is not True:
            raise WorkflowError(
                f"Run '{run_id}' requires explicit human approval before IMPLEMENT."
            )
        self._require_active(run, {WorkflowPhase.PLAN, WorkflowPhase.RECOVER})
        clean_summary = sanitize_external_text(summary).strip()
        if not clean_summary:
            raise ValueError("IMPLEMENT summary cannot be empty.")
        updated = self._advance(run, WorkflowPhase.IMPLEMENT, clean_summary)
        return self._save(updated)

    def verify(
        self,
        project: ProjectRecord,
        run_id: str,
        *,
        command: str,
        observed_passed: bool,
        evidence: str,
        failure_class: FailureClass = "test_failure",
    ) -> ReasoningRun:
        """Advance to VERIFY -> REVIEW only on observed pass; otherwise route to RECOVER."""
        run = self.get_run(project, run_id)
        self._require_active(run, {WorkflowPhase.IMPLEMENT})
        clean_ev = sanitize_external_text(evidence).strip()
        clean_cmd = sanitize_external_text(command).strip()
        if not clean_cmd or not clean_ev:
            raise ValueError("VERIFY requires explicit command and deterministic evidence.")

        at_verify = self._advance(
            run.model_copy(
                update={
                    "verification_evidence": [
                        *run.verification_evidence,
                        f"[{clean_cmd}] passed={observed_passed}: {clean_ev}",
                    ]
                }
            ),
            WorkflowPhase.VERIFY,
            f"Executed '{clean_cmd}' (observed_passed={observed_passed})",
        )
        if observed_passed:
            at_review = self._advance(at_verify, WorkflowPhase.REVIEW, clean_ev)
            return self._save(at_review)

        return self._record_failure_and_recover(
            project,
            at_verify,
            failure_class=failure_class,
            summary=f"Verification failed ({clean_cmd}): {clean_ev}",
        )

    def _record_failure_and_recover(
        self,
        project: ProjectRecord,
        run: ReasoningRun,
        *,
        failure_class: FailureClass,
        summary: str,
        routing_policy: RoutingPolicy | None = None,
    ) -> ReasoningRun:
        next_retry = run.retry_count + 1
        rec = FailureRecord(
            phase=run.phase,
            failure_class=failure_class,
            summary=sanitize_external_text(summary).strip(),
            retry_attempt=next_retry,
            recorded_at=utc_now_iso(),
        )
        marked_hyps = [
            (
                h.model_copy(update={"status": "falsified"})
                if h.hypothesis_id == run.selected_hypothesis_id
                else h
            )
            for h in run.hypotheses
        ]
        failures = [*run.failure_records, rec]

        if next_retry > run.max_retries:
            esc = self._router_for(project).select_escalation(
                run.current_adapter_id, policy=routing_policy
            )
            esc_msg = (
                f"Bounded retry budget ({run.max_retries}) exhausted; {esc.rationale}"
            )
            escalated = self._advance(
                run.model_copy(
                    update={
                        "retry_count": next_retry,
                        "failure_records": failures,
                        "hypotheses": marked_hyps,
                        "escalated_from": run.current_adapter_id,
                        "escalation_target": esc.selected,
                        "status": "escalated",
                    }
                ),
                WorkflowPhase.ESCALATED,
                esc_msg,
            )
            return self._save(escalated)

        recovered = self._advance(
            run.model_copy(
                update={
                    "retry_count": next_retry,
                    "failure_records": failures,
                    "hypotheses": marked_hyps,
                    "status": "active",
                }
            ),
            WorkflowPhase.RECOVER,
            f"Retry {next_retry}/{run.max_retries} [{failure_class}]: {summary}",
        )
        return self._save(recovered)

    def recover(
        self,
        project: ProjectRecord,
        run_id: str,
        *,
        failure_class: FailureClass,
        summary: str,
        routing_policy: RoutingPolicy | None = None,
    ) -> ReasoningRun:
        run = self.get_run(project, run_id)
        self._require_active(
            run,
            {
                WorkflowPhase.INVESTIGATE,
                WorkflowPhase.PLAN,
                WorkflowPhase.IMPLEMENT,
                WorkflowPhase.VERIFY,
                WorkflowPhase.REVIEW,
            },
        )
        return self._record_failure_and_recover(
            project,
            run,
            failure_class=failure_class,
            summary=summary,
            routing_policy=routing_policy,
        )

    def complete(
        self,
        project: ProjectRecord,
        run_id: str,
        *,
        review_notes: str,
        lesson: str,
        memory_rel_path: str | None = None,
        memory_line: int = 1,
    ) -> ReasoningRun:
        """Finalize REVIEW -> LEARN -> COMPLETED and optionally persist episodic memory."""
        run = self.get_run(project, run_id)
        self._require_active(run, {WorkflowPhase.REVIEW})
        clean_review = sanitize_external_text(review_notes).strip()
        clean_lesson = sanitize_external_text(lesson).strip()
        if not clean_review or not clean_lesson:
            raise ValueError("LEARN/COMPLETED require non-empty review_notes and lesson.")

        if memory_rel_path is not None:
            MemoryStore(self.db).remember(
                project,
                Layer.EPISODIC,
                f"lesson:{run.run_id[:8]}",
                clean_lesson,
                memory_rel_path,
                memory_line,
            )

        marked_hyps = [
            (
                h.model_copy(update={"status": "validated"})
                if h.hypothesis_id == run.selected_hypothesis_id
                else h
            )
            for h in run.hypotheses
        ]
        done_tasks = [st.model_copy(update={"status": "done"}) for st in run.subtasks]
        at_learn = self._advance(
            run.model_copy(
                update={
                    "review_notes": clean_review,
                    "learned_lessons": [*run.learned_lessons, clean_lesson],
                    "hypotheses": marked_hyps,
                    "subtasks": done_tasks,
                }
            ),
            WorkflowPhase.LEARN,
            clean_lesson,
        )
        completed = self._advance(
            at_learn.model_copy(update={"status": "completed"}),
            WorkflowPhase.COMPLETED,
            "Verified review and recorded validated lesson.",
        )
        return self._save(completed)
