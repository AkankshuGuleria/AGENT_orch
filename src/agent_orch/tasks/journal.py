"""Project- and worktree-scoped Task Journal, revision-bound verification & safe resume."""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Literal

from agent_orch.context.compiler import (
    BudgetTooSmallError,
    ContextCompiler,
    CountTarget,
    _extract_constraints,
    _is_test_path,
)
from agent_orch.context.tokenizer import resolve_token_counter
from agent_orch.indexing.discovery import compute_state_fingerprint, discover_repository_files
from agent_orch.models import (
    ProjectRecord,
    ResumePackage,
    SnapshotCurrency,
    TaskEventKind,
    TaskEventRecord,
    TaskRecord,
    TaskResumeReference,
    TaskRole,
    TaskStatus,
    VerificationCurrency,
    VerificationOrigin,
    VerificationRecord,
    VerificationResultStatus,
    utc_now_iso,
)
from agent_orch.registry.service import compute_repo_and_worktree_identity, detect_git_state
from agent_orch.security.filters import (
    UNTRUSTED_DATA_NOTICE,
    ProjectMismatchError,
    SecurityBoundaryError,
    sanitize_external_text,
)
from agent_orch.storage.repository import WorkspaceRepository
from agent_orch.tasks.verification import Check, observe

_NOTE_EVENT_KINDS = frozenset(
    {
        TaskEventKind.DECISION,
        TaskEventKind.FAILED_ATTEMPT,
        TaskEventKind.BLOCKER,
        TaskEventKind.NOTE,
        TaskEventKind.CORRECTION,
    }
)

_RAW_DIFF_HUNK_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@", re.MULTILINE)
_RAW_TRANSCRIPT_RE = re.compile(
    r"(<\|im_start\|>|<\|assistant\|>|\n(?:Human|User):\s[\s\S]{120,}\nAssistant:)"
)
_KNOWN_CODING_TOKENIZER_HINTS = (
    "qwen",
    "coder",
    "codellama",
    "deepseek",
    "starcoder",
    "llama",
    "mistral",
    "gemma",
    "phi",
    "granite",
    "gpt",
    "claude",
)


def _clean_concise_text(
    raw: str, *, field_name: str, max_len: int = 1600, allow_empty: bool = False
) -> str:
    cleaned = sanitize_external_text(raw).strip()
    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError(f"{field_name} cannot be empty.")
    if "diff --git " in cleaned or _RAW_DIFF_HUNK_RE.search(cleaned):
        raise ValueError(
            f"{field_name} rejected raw unified diff text; store concise summaries and "
            "verified file/evidence references instead."
        )
    if _RAW_TRANSCRIPT_RE.search(cleaned):
        raise ValueError(
            f"{field_name} rejected raw chat transcript text; store concise decisions and "
            "evidence references instead."
        )
    if len(cleaned) > max_len:
        raise ValueError(
            f"{field_name} ({len(cleaned)} chars) exceeds concise limit ({max_len} chars); "
            "summarize rather than storing full logs, transcripts, or diffs."
        )
    return cleaned


def _clean_actor(actor: str) -> str:
    cleaned = sanitize_external_text(actor).strip()
    if not cleaned:
        raise ValueError("Actor label cannot be empty.")
    if len(cleaned) > 80:
        raise ValueError("Actor label must be <= 80 characters.")
    return cleaned


def _tokenizer_fit_info(tokenizer_id: str, is_exact: bool) -> tuple[bool, str]:
    low = tokenizer_id.lower()
    if low == "chars_div_4":
        return (
            False,
            "Counted with chars_div_4 heuristic estimate; exact coding-model token fit unverified.",
        )
    coding_match = any(hint in low for hint in _KNOWN_CODING_TOKENIZER_HINTS) and (
        "whisper" not in low
    )
    if coding_match and is_exact:
        return (
            True,
            f"Counted with local exact tokenizer {tokenizer_id}.",
        )
    return (
        False,
        f"Counted with {tokenizer_id} ({'exact' if is_exact else 'estimate'}); "
        "target coding-model compatibility not verified by this tokenizer.",
    )


def _render_resume_json(pkg: ResumePackage) -> str:
    return pkg.model_dump_json()


def render_resume_markdown(pkg: ResumePackage) -> str:
    """Render a consistent, read-only session resume package leading with safety & state."""
    tok_kind = "exact" if pkg.token_count_exact else "estimate"
    fit_flag = "verified" if pkg.target_model_fit_verified else "unverified-target-fit"
    t = pkg.task
    lines: list[str] = [
        f"# Agent_Orch Task Resume — {pkg.project_slug}",
        "",
        (
            f"> **Task:** `{t.task_id}` | **State:** `{t.status.value}` | "
            f"**Version:** `v{t.version}` | **Owner:** `{t.owner or 'unclaimed'}`"
        ),
        (
            f"> **Project:** `{pkg.project_slug}` (`{pkg.project_id}`) | "
            f"**Worktree:** `{pkg.worktree_id}` | **HEAD:** `{pkg.live_git_head or 'n/a'}` "
            f"(dirty=`{pkg.live_git_dirty}`)"
        ),
        (
            f"> **Budget:** {pkg.token_budget} (reserve {pkg.reserve_output_tokens}, "
            f"effective {pkg.effective_budget}) | **Counted ({pkg.counted_target}):** "
            f"{pkg.estimated_tokens} [{pkg.tokenizer_id}, {tok_kind}, {fit_flag}]"
        ),
        (
            f"> **Live Fingerprint:** `{pkg.live_fingerprint[:16]}...` | "
            f"**Index Stale:** `{pkg.index_is_stale}` | "
            f"**Snapshot:** `{pkg.snapshot_currency.status}`"
        ),
        "",
        f"**SECURITY NOTICE:** {pkg.untrusted_data_notice}",
        f"**TOKENIZER ATTRIBUTION:** {pkg.tokenizer_attribution}",
        "",
    ]

    if pkg.stale_warnings:
        lines.append("## CRITICAL WARNINGS & STALENESS (Action Required Before Relying on Cache)")
        for w in pkg.stale_warnings:
            lines.append(f"- **WARNING:** {w}")
        lines.append("")

    lines.append("## Objective & Acceptance Criteria *(Task Journal — Untrusted User Note Data)*")
    lines.append(f"**Objective:** {t.objective}")
    if t.acceptance_criteria:
        lines.append("**Acceptance Criteria:**")
        for ac in t.acceptance_criteria:
            lines.append(f"- [ ] {ac}")
    else:
        lines.append("**Acceptance Criteria:** *(none recorded)*")
    lines.append("")

    lines.append("## Last Reliable Checkpoint & Verification Currency")
    if pkg.last_verification is None:
        lines.append(
            "- *No verification records attached to this task yet "
            "(unverified — do NOT claim current_observed).*"
        )
    else:
        lv = pkg.last_verification
        trust = (
            "MACHINE-OBSERVED"
            if lv.is_machine_verified
            else "AGENT-REPORTED (NOT machine-verified)"
        )
        if lv.is_current:
            curr = "CURRENT"
        elif lv.currency_status == "stale-unrelated":
            curr = "STALE-UNRELATED (unrelated drift; test did NOT fail)"
        else:
            curr = f"STALE ({lv.currency_status})"
        lines.append(
            f"- **Last Verification (`{lv.verification_id[:8]}`):** "
            f"`{lv.result}` via `{lv.command}` "
            f"| **{curr}** | Origin: `{trust}` | Actor: `{lv.actor}` | {lv.reason}"
        )
        if lv.stale_files:
            lines.append(f"  - Drifted files: `{', '.join(lv.stale_files[:6])}`")
    if pkg.verification_history[1:]:
        lines.append("**Prior Historical Verifications:**")
        for hv in pkg.verification_history[1:]:
            lines.append(
                f"- `{hv.verification_id[:8]}` `{hv.command}` -> `{hv.result}` "
                f"({hv.origin}, {hv.currency_status}, recorded {hv.recorded_at})"
            )
    lines.append("")

    lines.append("## Decisions, Failed Approaches & Blockers *(Supplied Task Journal)*")
    if pkg.failed_attempts:
        lines.append("### Failed Approaches (Do Not Repeat Blindly)")
        for fa in pkg.failed_attempts:
            lines.append(f"- `[v{fa.task_version} {fa.actor}]` {fa.summary}")
    if pkg.active_blockers:
        lines.append("### Active Blockers")
        for bl in pkg.active_blockers:
            lines.append(f"- `[v{bl.task_version} {bl.actor} {bl.event_id[:8]}]` {bl.summary}")
    if pkg.active_decisions:
        lines.append("### Active Decisions")
        for dec in pkg.active_decisions:
            why = f" *(Reason: {dec.rationale})*" if dec.rationale else ""
            lines.append(
                f"- `[v{dec.task_version} {dec.actor} {dec.event_id[:8]}]` {dec.summary}{why}"
            )
    if not (pkg.failed_attempts or pkg.active_blockers or pkg.active_decisions):
        lines.append("- *No decisions, failed approaches, or blockers recorded yet.*")
    lines.append("")

    lines.append("## Next Action & Verification Checks")
    lines.append(f"- **Task Next Action:** {t.next_action}")
    for chk in pkg.next_checks:
        lines.append(f"- {chk}")
    lines.append("")

    lines.append("## Repository Rules & Constraints *(Repo Evidence Overrides Stale Notes)*")
    for c in pkg.constraints:
        lines.append(f"- {c}")
    lines.append("")

    if pkg.code_and_test_refs:
        lines.append("## Code & Test References (On-Demand Expansion)")
        for ref in pkg.code_and_test_refs:
            tag = " [test]" if ref.is_test else ""
            ev = f"`{ref.evidence_id}` " if ref.evidence_id else ""
            exp = f" | expand: `{ref.expand_command}`" if ref.expand_command else ""
            lines.append(f"- {ev}`{ref.rel_path}`{tag} [**{ref.freshness}**] ({ref.reason}){exp}")
        lines.append("")

    if pkg.missing_evidence:
        lines.append("## Missing Evidence / Gaps")
        for gap in pkg.missing_evidence:
            lines.append(f"- {gap}")
        lines.append("")

    if pkg.recent_events:
        lines.append("## Recent Task Journal History")
        for hist_ev in pkg.recent_events:
            sup = (
                f" (supersedes `{hist_ev.supersedes_event_id[:8]}`)"
                if hist_ev.supersedes_event_id
                else ""
            )
            lines.append(
                f"- `v{hist_ev.task_version}` `{hist_ev.event_kind.value}` by `{hist_ev.actor}` "
                f"(`{hist_ev.event_id[:8]}`){sup}: {hist_ev.summary}"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _serialize_resume(pkg: ResumePackage, target: CountTarget) -> str:
    if target == "serialized_json":
        return _render_resume_json(pkg)
    return render_resume_markdown(pkg)


class TaskJournalService:
    """Project/worktree-isolated task state, journal events, and safe read-only resume."""

    def __init__(self, repo: WorkspaceRepository, compiler: ContextCompiler) -> None:
        self.repo = repo
        self.compiler = compiler

    def _assert_project_worktree_live(self, project: ProjectRecord) -> str:
        """Verify live directory still resolves to the registered checkout worktree."""
        root = Path(project.root_path)
        expected_wt = project.worktree_id or project.project_id
        if root.is_dir():
            git_state = detect_git_state(root)
            _repo_id, live_wt = compute_repo_and_worktree_identity(root, git_state)
            if project.worktree_id.startswith("wt:") and live_wt != project.worktree_id:
                raise ProjectMismatchError(
                    f"Registered project '{project.slug}' expected worktree "
                    f"'{project.worktree_id}', but live root resolves to '{live_wt}'."
                )
            return project.worktree_id or live_wt
        return expected_wt

    def _validate_snapshot_link(
        self, project: ProjectRecord, worktree_id: str, snapshot_id: str | None
    ) -> str | None:
        if snapshot_id is None:
            return None
        clean = snapshot_id.strip()
        if not clean:
            return None
        snap = self.repo.get_context_snapshot(clean)
        if snap is None:
            raise KeyError(f"Context snapshot '{clean}' not found in local workspace store.")
        if snap.project_id != project.project_id or (
            snap.worktree_id and snap.worktree_id != worktree_id
        ):
            raise ProjectMismatchError(
                f"Context snapshot '{clean}' belongs to project '{snap.project_id}' "
                f"(worktree '{snap.worktree_id}'), not '{project.project_id}' ('{worktree_id}')."
            )
        return clean

    def create_task(
        self,
        project: ProjectRecord,
        *,
        objective: str,
        acceptance_criteria: list[str],
        next_action: str,
        actor: str = "developer",
        linked_snapshot_id: str | None = None,
        after: list[str] | None = None,
        role: TaskRole | None = None,
        before_event_hook: Callable[[], None] | None = None,
    ) -> tuple[TaskRecord, TaskEventRecord]:
        worktree_id = self._assert_project_worktree_live(project)
        clean_actor = _clean_actor(actor)
        clean_obj = _clean_concise_text(objective, field_name="objective", max_len=600)
        clean_next = _clean_concise_text(next_action, field_name="next_action", max_len=600)
        clean_acc = [
            _clean_concise_text(item, field_name="acceptance_criterion", max_len=500)
            for item in acceptance_criteria
            if item.strip()
        ]
        snap_id = self._validate_snapshot_link(project, worktree_id, linked_snapshot_id)

        task_id = str(uuid.uuid4())
        now = utc_now_iso()
        task = TaskRecord(
            task_id=task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            objective=clean_obj,
            role=role,
            acceptance_criteria=clean_acc,
            next_action=clean_next,
            status=TaskStatus.OPEN,
            owner=None,
            version=1,
            linked_snapshot_id=snap_id,
            linked_refs=[],
            created_at=now,
            updated_at=now,
        )
        init_event = TaskEventRecord(
            event_id=str(uuid.uuid4()),
            task_id=task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            task_version=1,
            event_kind=TaskEventKind.CREATED,
            actor=clean_actor,
            summary=f"Created task: {clean_obj}",
            rationale=None,
            payload={
                "acceptance_count": len(clean_acc),
                "linked_snapshot_id": snap_id,
            },
            created_at=now,
        )
        return self.repo.create_task_atomic(
            task, init_event, before_event_hook=before_event_hook, after=after
        )

    def get_task(self, project: ProjectRecord, task_id: str) -> TaskRecord:
        worktree_id = self._assert_project_worktree_live(project)
        return self.repo.get_task(task_id, project_id=project.project_id, worktree_id=worktree_id)

    def list_tasks(
        self, project: ProjectRecord, *, status: TaskStatus | None = None
    ) -> list[TaskRecord]:
        worktree_id = self._assert_project_worktree_live(project)
        return self.repo.list_tasks(
            project_id=project.project_id, worktree_id=worktree_id, status=status
        )

    def list_history(
        self, project: ProjectRecord, task_id: str, *, limit: int = 200
    ) -> list[TaskEventRecord]:
        worktree_id = self._assert_project_worktree_live(project)
        return self.repo.list_task_events(
            task_id, project_id=project.project_id, worktree_id=worktree_id, limit=limit
        )

    def claim_task(
        self,
        project: ProjectRecord,
        task_id: str,
        *,
        actor: str,
        expected_version: int,
        lease_seconds: int | None = None,
        before_event_hook: Callable[[], None] | None = None,
    ) -> tuple[TaskRecord, TaskEventRecord]:
        worktree_id = self._assert_project_worktree_live(project)
        clean_actor = _clean_actor(actor)
        now = utc_now_iso()
        ev = TaskEventRecord(
            event_id=str(uuid.uuid4()),
            task_id=task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            task_version=expected_version + 1,
            event_kind=TaskEventKind.CLAIMED,
            actor=clean_actor,
            summary=f"Claimed by {clean_actor}.",
            payload={"lease_seconds": lease_seconds} if lease_seconds is not None else {},
            created_at=now,
        )
        return self.repo.claim_task_atomic(
            task_id=task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            actor=clean_actor,
            expected_version=expected_version,
            event=ev,
            now=now,
            before_event_hook=before_event_hook,
        )

    def heartbeat(
        self,
        project: ProjectRecord,
        task_id: str,
        *,
        actor: str,
        expected_version: int,
        lease_seconds: int,
    ) -> tuple[TaskRecord, TaskEventRecord]:
        worktree_id = self._assert_project_worktree_live(project)
        now = utc_now_iso()
        actor = _clean_actor(actor)
        event = TaskEventRecord(
            event_id=str(uuid.uuid4()),
            task_id=task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            task_version=expected_version + 1,
            event_kind=TaskEventKind.HEARTBEAT,
            actor=actor,
            summary=f"Renewed lease for {lease_seconds} seconds.",
            payload={"lease_seconds": lease_seconds},
            created_at=now,
        )
        return self.repo.mutate_task_atomic(
            task_id=task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            actor=actor,
            expected_version=expected_version,
            mode="heartbeat",
            event=event,
            now=now,
        )

    def release_task(
        self,
        project: ProjectRecord,
        task_id: str,
        *,
        actor: str,
        expected_version: int,
        reason: str | None = None,
        before_event_hook: Callable[[], None] | None = None,
    ) -> tuple[TaskRecord, TaskEventRecord]:
        worktree_id = self._assert_project_worktree_live(project)
        clean_actor = _clean_actor(actor)
        clean_reason = (
            _clean_concise_text(reason, field_name="reason", max_len=600) if reason else None
        )
        now = utc_now_iso()
        ev = TaskEventRecord(
            event_id=str(uuid.uuid4()),
            task_id=task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            task_version=expected_version + 1,
            event_kind=TaskEventKind.RELEASED,
            actor=clean_actor,
            summary=f"Released ownership by {clean_actor}.",
            rationale=clean_reason,
            created_at=now,
        )
        return self.repo.mutate_task_atomic(
            task_id=task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            actor=clean_actor,
            expected_version=expected_version,
            mode="release",
            event=ev,
            now=now,
            before_event_hook=before_event_hook,
        )

    def recover_claim(
        self,
        project: ProjectRecord,
        task_id: str,
        *,
        actor: str,
        expected_version: int,
        reason: str,
        claim: bool = False,
        before_event_hook: Callable[[], None] | None = None,
    ) -> tuple[TaskRecord, TaskEventRecord]:
        worktree_id = self._assert_project_worktree_live(project)
        clean_actor = _clean_actor(actor)
        clean_reason = _clean_concise_text(reason, field_name="reason", max_len=600)
        current = self.repo.get_task(
            task_id, project_id=project.project_id, worktree_id=worktree_id
        )
        now = utc_now_iso()
        prev_owner = current.owner or "unknown"
        ev = TaskEventRecord(
            event_id=str(uuid.uuid4()),
            task_id=current.task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            task_version=expected_version + 1,
            event_kind=TaskEventKind.CLAIM_RECOVERED,
            actor=clean_actor,
            summary=(
                f"Recovered abandoned claim from '{prev_owner}'"
                + (f" and claimed by '{clean_actor}'." if claim else ".")
            ),
            rationale=clean_reason,
            payload={"previous_owner": prev_owner, "reclaimed": claim},
            created_at=now,
        )
        return self.repo.mutate_task_atomic(
            task_id=current.task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            actor=clean_actor,
            expected_version=expected_version,
            mode="recover",
            event=ev,
            now=now,
            claim_after_recover=claim,
            before_event_hook=before_event_hook,
        )

    def add_note(
        self,
        project: ProjectRecord,
        task_id: str,
        *,
        kind: TaskEventKind,
        text: str,
        actor: str,
        expected_version: int,
        rationale: str | None = None,
        supersedes_event_id: str | None = None,
        snapshot_id: str | None = None,
        evidence_refs: list[str] | None = None,
        before_event_hook: Callable[[], None] | None = None,
    ) -> tuple[TaskRecord, TaskEventRecord]:
        if kind not in _NOTE_EVENT_KINDS:
            allowed = ", ".join(sorted(k.value for k in _NOTE_EVENT_KINDS))
            raise ValueError(f"Unsupported note kind '{kind.value}'. Choose one of: {allowed}")
        worktree_id = self._assert_project_worktree_live(project)
        clean_actor = _clean_actor(actor)
        clean_txt = _clean_concise_text(text, field_name="text", max_len=1600)
        clean_why = (
            _clean_concise_text(rationale, field_name="rationale", max_len=800)
            if rationale
            else None
        )
        if kind == TaskEventKind.CORRECTION and not supersedes_event_id:
            raise ValueError("A `correction` event must specify `--supersedes <event_id>`.")
        snap_id = self._validate_snapshot_link(project, worktree_id, snapshot_id)
        clean_refs = [sanitize_external_text(r).strip() for r in (evidence_refs or []) if r.strip()]
        now = utc_now_iso()
        ev = TaskEventRecord(
            event_id=str(uuid.uuid4()),
            task_id=task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            task_version=expected_version + 1,
            event_kind=kind,
            actor=clean_actor,
            summary=clean_txt,
            rationale=clean_why,
            supersedes_event_id=supersedes_event_id,
            payload={"refs": clean_refs, "snapshot_id": snap_id} if (clean_refs or snap_id) else {},
            created_at=now,
        )
        return self.repo.mutate_task_atomic(
            task_id=task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            actor=clean_actor,
            expected_version=expected_version,
            mode="note",
            event=ev,
            now=now,
            linked_snapshot_id=snap_id,
            add_refs=clean_refs or None,
            before_event_hook=before_event_hook,
        )

    def update_task(
        self,
        project: ProjectRecord,
        task_id: str,
        *,
        actor: str,
        expected_version: int,
        status: TaskStatus | None = None,
        next_action: str | None = None,
        acceptance_criteria: list[str] | None = None,
        snapshot_id: str | None = None,
        before_event_hook: Callable[[], None] | None = None,
    ) -> tuple[TaskRecord, TaskEventRecord]:
        worktree_id = self._assert_project_worktree_live(project)
        clean_actor = _clean_actor(actor)
        clean_next = (
            _clean_concise_text(next_action, field_name="next_action", max_len=600)
            if next_action is not None
            else None
        )
        clean_acc = (
            [
                _clean_concise_text(a, field_name="acceptance_criterion", max_len=500)
                for a in acceptance_criteria
                if a.strip()
            ]
            if acceptance_criteria is not None
            else None
        )
        snap_id = self._validate_snapshot_link(project, worktree_id, snapshot_id)
        if status is None and clean_next is None and clean_acc is None and snap_id is None:
            raise ValueError(
                "Specify at least one update: --status, --next, --accept, or --snapshot."
            )

        changes: list[str] = []
        if status is not None:
            changes.append(f"status={status.value}")
        if clean_next is not None:
            changes.append(f"next_action={clean_next}")
        if clean_acc is not None:
            changes.append(f"acceptance_criteria={len(clean_acc)} items")
        if snap_id is not None:
            changes.append(f"snapshot={snap_id}")

        ev_kind = (
            TaskEventKind.NEXT_ACTION_CHANGED
            if (clean_next is not None and status is None and clean_acc is None)
            else (
                TaskEventKind.ACCEPTANCE_CHANGED
                if (clean_acc is not None and status is None and clean_next is None)
                else TaskEventKind.STATUS_CHANGED
            )
        )
        now = utc_now_iso()
        ev = TaskEventRecord(
            event_id=str(uuid.uuid4()),
            task_id=task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            task_version=expected_version + 1,
            event_kind=ev_kind,
            actor=clean_actor,
            summary="Updated task: " + "; ".join(changes),
            created_at=now,
        )
        return self.repo.mutate_task_atomic(
            task_id=task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            actor=clean_actor,
            expected_version=expected_version,
            mode="update",
            event=ev,
            now=now,
            new_status=status,
            new_next_action=clean_next,
            new_acceptance=clean_acc,
            linked_snapshot_id=snap_id,
            before_event_hook=before_event_hook,
        )

    def attach_evidence(
        self,
        project: ProjectRecord,
        task_id: str,
        *,
        actor: str,
        expected_version: int,
        snapshot_id: str | None = None,
        rel_paths: list[str] | None = None,
        evidence_refs: list[str] | None = None,
        note: str | None = None,
        before_event_hook: Callable[[], None] | None = None,
    ) -> tuple[TaskRecord, TaskEventRecord]:
        worktree_id = self._assert_project_worktree_live(project)
        clean_actor = _clean_actor(actor)
        root = Path(project.root_path)
        snap_id = self._validate_snapshot_link(project, worktree_id, snapshot_id)

        validated_refs: list[str] = []
        if rel_paths:
            visible = {f.rel_path for f in discover_repository_files(root).files}
            for rp in rel_paths:
                clean_rp = rp.replace("\\", "/")
                if clean_rp not in visible:
                    raise SecurityBoundaryError("Evidence must be a visible repository file")
                validated_refs.append(clean_rp)

        for er in evidence_refs or []:
            clean_er = sanitize_external_text(er).strip()
            if clean_er:
                validated_refs.append(clean_er)

        if not snap_id and not validated_refs:
            raise ValueError("Specify --snapshot, --file, or --ref to attach evidence.")

        clean_note = _clean_concise_text(note, field_name="note", max_len=600) if note else None
        now = utc_now_iso()
        ev = TaskEventRecord(
            event_id=str(uuid.uuid4()),
            task_id=task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            task_version=expected_version + 1,
            event_kind=TaskEventKind.EVIDENCE_LINKED,
            actor=clean_actor,
            summary=clean_note
            or (f"Linked evidence ({len(validated_refs)} ref(s), snap={snap_id or 'none'})."),
            payload={"refs": validated_refs, "snapshot_id": snap_id},
            created_at=now,
        )
        return self.repo.mutate_task_atomic(
            task_id=task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            actor=clean_actor,
            expected_version=expected_version,
            mode="evidence",
            event=ev,
            now=now,
            linked_snapshot_id=snap_id,
            add_refs=validated_refs or None,
            before_event_hook=before_event_hook,
        )

    def record_verification(
        self,
        project: ProjectRecord,
        task_id: str,
        *,
        command: str,
        result: VerificationResultStatus,
        actor: str,
        expected_version: int,
        origin: VerificationOrigin = "reported",
        observer_tool: str | None = None,
        tested_paths: list[str] | None = None,
        evidence_ids: list[str] | None = None,
        note: str | None = None,
        before_event_hook: Callable[[], None] | None = None,
    ) -> tuple[TaskRecord, VerificationRecord, TaskEventRecord]:
        worktree_id = self._assert_project_worktree_live(project)
        clean_actor = _clean_actor(actor)
        clean_cmd = _clean_concise_text(command, field_name="command", max_len=400)
        clean_note = _clean_concise_text(note, field_name="note", max_len=600) if note else None

        if origin == "observed" and observer_tool not in {check.value for check in Check}:
            raise ValueError("An observed result requires a built-in check")
        if origin != "observed" and observer_tool is not None:
            raise ValueError("Manual results cannot specify an observer")

        current_task = self.repo.get_task(
            task_id, project_id=project.project_id, worktree_id=worktree_id
        )
        root = Path(project.root_path)
        git_state = detect_git_state(root)
        disc = discover_repository_files(root)
        live_hashes = {f.rel_path: f.sha256 for f in disc.files}
        tested_fp = compute_state_fingerprint(live_hashes)

        bound_files: dict[str, str] = {}
        for rp in tested_paths or []:
            clean_rp = rp.replace("\\", "/")
            if clean_rp not in live_hashes:
                raise SecurityBoundaryError("Tested path must be a visible repository file")
            bound_files[clean_rp] = live_hashes[clean_rp]

        if origin == "observed":
            if len(bound_files) != 1:
                raise ValueError("Select exactly one file for the built-in check")
            check = Check(observer_tool or "")
            source = next(f for f in disc.files if f.rel_path in bound_files)
            result, clean_note = observe(check, source)
            clean_cmd = _clean_concise_text(
                f"{check.value} {source.rel_path}", field_name="command", max_len=400
            )
            evidence_ids = []

        # Bind linked snapshot files and task file refs so working-tree edits catch drift
        if current_task.linked_snapshot_id:
            snap = self.repo.get_context_snapshot(current_task.linked_snapshot_id)
            if snap is not None and snap.project_id == project.project_id:
                for ref_rp in snap.referenced_files:
                    if ref_rp in live_hashes and ref_rp not in bound_files:
                        bound_files[ref_rp] = live_hashes[ref_rp]
        for ref_item in current_task.linked_refs:
            if not ref_item.startswith("ev:") and ref_item in live_hashes:
                bound_files.setdefault(ref_item, live_hashes[ref_item])

        clean_ev_ids = [
            sanitize_external_text(e).strip() for e in (evidence_ids or []) if e.strip()
        ]
        now = utc_now_iso()
        ver_id = str(uuid.uuid4())
        ver_rec = VerificationRecord(
            verification_id=ver_id,
            task_id=current_task.task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            command=clean_cmd,
            result=result,
            origin=origin,
            actor=clean_actor,
            git_head=git_state.head_commit,
            git_dirty=git_state.dirty,
            tested_fingerprint=tested_fp,
            tested_files=bound_files,
            evidence_ids=clean_ev_ids,
            note=clean_note,
            recorded_at=now,
        )
        summary = (
            f"[{origin}] `{clean_cmd}` -> {result} "
            f"(HEAD={git_state.head_commit or 'none'}, dirty={git_state.dirty}, "
            f"fp={tested_fp[:12]})"
        )
        ev = TaskEventRecord(
            event_id=str(uuid.uuid4()),
            task_id=current_task.task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            task_version=expected_version + 1,
            event_kind=TaskEventKind.VERIFICATION_RECORDED,
            actor=clean_actor,
            summary=summary,
            rationale=clean_note,
            payload={
                "verification_id": ver_id,
                "origin": origin,
                "observer_tool": observer_tool,
                "result": result,
            },
            created_at=now,
        )
        return self.repo.record_verification_atomic(
            task_id=current_task.task_id,
            project_id=project.project_id,
            worktree_id=worktree_id,
            actor=clean_actor,
            expected_version=expected_version,
            verification=ver_rec,
            event=ev,
            now=now,
            before_event_hook=before_event_hook,
        )

    def evaluate_verification_currency(
        self,
        rec: VerificationRecord,
        *,
        project: ProjectRecord,
        worktree_id: str,
        live_git_head: str | None,
        live_hashes: dict[str, str],
        live_fingerprint: str,
    ) -> VerificationCurrency:
        """Compare historical VerificationRecord against live files & HEAD without mutating DB."""
        if rec.worktree_id != worktree_id or rec.project_id != project.project_id:
            return VerificationCurrency(
                verification_id=rec.verification_id,
                command=rec.command,
                result=rec.result,
                origin=rec.origin,
                actor=rec.actor,
                currency_status="worktree-mismatch",
                is_current=False,
                is_machine_verified=False,
                reason="Verification record belongs to another project or checkout worktree.",
                recorded_at=rec.recorded_at,
                tested_head=rec.git_head,
                tested_fingerprint=rec.tested_fingerprint,
            )

        if not rec.tested_fingerprint:
            return VerificationCurrency(
                verification_id=rec.verification_id,
                command=rec.command,
                result=rec.result,
                origin=rec.origin,
                actor=rec.actor,
                currency_status="incomplete-revision",
                is_current=False,
                is_machine_verified=False,
                reason="Recorded without a complete repository fingerprint.",
                recorded_at=rec.recorded_at,
                tested_head=rec.git_head,
                tested_fingerprint="",
            )

        drifted_files = sorted(
            rp for rp, old_sha in rec.tested_files.items() if live_hashes.get(rp) != old_sha
        )
        head_changed = rec.git_head != live_git_head
        fp_changed = rec.tested_fingerprint != live_fingerprint

        if head_changed:
            return VerificationCurrency(
                verification_id=rec.verification_id,
                command=rec.command,
                result=rec.result,
                origin=rec.origin,
                actor=rec.actor,
                currency_status="stale-head-changed",
                is_current=False,
                is_machine_verified=False,
                stale_files=drifted_files,
                reason=(
                    f"HEAD moved from {rec.git_head or 'none'} to {live_git_head or 'none'}; "
                    "historical result is stale and must be re-run."
                ),
                recorded_at=rec.recorded_at,
                tested_head=rec.git_head,
                tested_fingerprint=rec.tested_fingerprint,
            )

        if drifted_files:
            return VerificationCurrency(
                verification_id=rec.verification_id,
                command=rec.command,
                result=rec.result,
                origin=rec.origin,
                actor=rec.actor,
                currency_status="stale-uncommitted-drift",
                is_current=False,
                is_machine_verified=False,
                stale_files=drifted_files,
                reason=(
                    "Working-tree drift modified/removed tested file(s) "
                    f"({', '.join(drifted_files[:4])}); "
                    "cannot treat historical result as current."
                ),
                recorded_at=rec.recorded_at,
                tested_head=rec.git_head,
                tested_fingerprint=rec.tested_fingerprint,
            )

        if fp_changed:
            return VerificationCurrency(
                verification_id=rec.verification_id,
                command=rec.command,
                result=rec.result,
                origin=rec.origin,
                actor=rec.actor,
                currency_status="stale-unrelated",
                is_current=False,
                is_machine_verified=False,
                stale_files=[],
                reason=(
                    "Unrelated working-tree files changed relative to tested fingerprint; "
                    "tested files match live disk, so historical result is unconfirmed on the "
                    "full tree (not proven failed)."
                ),
                recorded_at=rec.recorded_at,
                tested_head=rec.git_head,
                tested_fingerprint=rec.tested_fingerprint,
            )

        is_obs = rec.origin == "observed"
        return VerificationCurrency(
            verification_id=rec.verification_id,
            command=rec.command,
            result=rec.result,
            origin=rec.origin,
            actor=rec.actor,
            currency_status="current-observed" if is_obs else "current-reported",
            is_current=True,
            is_machine_verified=is_obs,
            reason=(
                "Matches live repository fingerprint and HEAD (machine-observed)."
                if is_obs
                else "Matches live repository fingerprint and HEAD, but origin is agent-reported "
                "(not independently machine-verified)."
            ),
            recorded_at=rec.recorded_at,
            tested_head=rec.git_head,
            tested_fingerprint=rec.tested_fingerprint,
        )

    def resume_task(
        self,
        project: ProjectRecord,
        task_id: str,
        *,
        token_budget: int = 2048,
        reserve_output_tokens: int = 0,
        tokenizer_spec: str = "auto",
        counted_target: CountTarget = "serialized_markdown",
    ) -> tuple[ResumePackage, str]:
        """Compile a strictly read-only, revision-validated resume package."""
        if reserve_output_tokens < 0:
            raise ValueError("reserve_output_tokens must be >= 0")
        effective_budget = token_budget - reserve_output_tokens
        if effective_budget < 256:
            raise BudgetTooSmallError(
                effective_budget=effective_budget,
                required_tokens=256,
                tokenizer_id=tokenizer_spec,
                token_count_exact=False,
                message=(
                    f"Effective resume budget ({effective_budget} = {token_budget} - "
                    f"{reserve_output_tokens}) is too small."
                ),
            )

        counter = resolve_token_counter(tokenizer_spec)
        fit_verified, fit_note = _tokenizer_fit_info(counter.tokenizer_id, counter.is_exact)

        worktree_id = self._assert_project_worktree_live(project)
        task = self.repo.get_task(task_id, project_id=project.project_id, worktree_id=worktree_id)
        events = self.repo.list_task_events(
            task.task_id, project_id=project.project_id, worktree_id=worktree_id, limit=-1
        )
        ver_records = self.repo.list_verifications(
            task.task_id, project_id=project.project_id, worktree_id=worktree_id, limit=50
        )

        root = Path(project.root_path)
        git_state = detect_git_state(root)
        disc = discover_repository_files(root)
        live_hashes = {f.rel_path: f.sha256 for f in disc.files}
        live_fp = compute_state_fingerprint(live_hashes)
        indexed_hashes = self.repo.get_file_hashes(project.project_id)
        index_is_stale = (not project.state_fingerprint) or (live_hashes != indexed_hashes)

        stale_warnings: list[str] = []
        missing_evidence: list[str] = []
        next_checks: list[str] = []

        pending = self.repo.pending_dependencies(task)
        if pending:
            stale_warnings.append("Incomplete prerequisites: " + ", ".join(pending))
        if task.owner:
            last_claim = next(
                (
                    e
                    for e in reversed(events)
                    if e.event_kind
                    in {
                        TaskEventKind.CLAIMED,
                        TaskEventKind.HEARTBEAT,
                        TaskEventKind.CLAIM_RECOVERED,
                    }
                ),
                None,
            )
            expiry = last_claim.payload.get("expires_at") if last_claim else None
            if expiry:
                expired = datetime.fromisoformat(expiry) <= datetime.fromisoformat(utc_now_iso())
                stale_warnings.append(f"Lease {'expired' if expired else 'expires'} at {expiry}.")
        if task.owner and task.status == TaskStatus.IN_PROGRESS:
            stale_warnings.append(
                f"TASK STILL CLAIMED BY '{task.owner}' (v{task.version}): read-only resume did not "
                "acquire ownership; run `task recover` before writing if prior session crashed."
            )

        # Evaluate snapshot currency cleanly without writing snapshots
        snap_currency = SnapshotCurrency(
            snapshot_id=task.linked_snapshot_id,
            status="none",
            is_valid=False,
            message="No context snapshot linked to this task.",
        )
        linked_snap = None
        if task.linked_snapshot_id:
            snap = self.repo.get_context_snapshot(task.linked_snapshot_id)
            if snap is None:
                snap_currency = SnapshotCurrency(
                    snapshot_id=task.linked_snapshot_id,
                    status="missing",
                    is_valid=False,
                    message=(
                        f"Linked context snapshot '{task.linked_snapshot_id}' is missing from "
                        "local storage; re-index and generate a fresh brief before relying on it."
                    ),
                )
                stale_warnings.append(snap_currency.message)
                missing_evidence.append(f"Missing linked snapshot `{task.linked_snapshot_id}`.")
            else:
                validity = self.compiler.verify_package(snap, project)
                if not validity.project_match:
                    snap_currency = SnapshotCurrency(
                        snapshot_id=task.linked_snapshot_id,
                        status="missing",
                        is_valid=False,
                        message=validity.message,
                    )
                    stale_warnings.append(validity.message)
                elif validity.is_valid:
                    linked_snap = snap
                    snap_currency = SnapshotCurrency(
                        snapshot_id=snap.package_id,
                        status="valid",
                        is_valid=True,
                        message="Linked snapshot matches current repository state.",
                    )
                elif validity.intersects_cited_evidence:
                    linked_snap = snap
                    snap_currency = SnapshotCurrency(
                        snapshot_id=snap.package_id,
                        status="stale-intersecting",
                        is_valid=False,
                        intersecting_files=validity.intersecting_files,
                        unrelated_changes=validity.unrelated_changes,
                        message=(
                            "STALE SNAPSHOT (INTERSECTING DRIFT): "
                            f"{', '.join(validity.intersecting_files[:4])} changed since "
                            "snapshot; generate a fresh brief before acting on cited refs."
                        ),
                    )
                    stale_warnings.append(snap_currency.message)
                else:
                    linked_snap = snap
                    snap_currency = SnapshotCurrency(
                        snapshot_id=snap.package_id,
                        status="stale-unrelated",
                        is_valid=False,
                        unrelated_changes=validity.unrelated_changes,
                        message=(
                            "STALE SNAPSHOT (UNRELATED DRIFT): " + validity.message
                        ),
                    )
                    stale_warnings.append(snap_currency.message)
        else:
            missing_evidence.append(
                "No ContextPackage snapshot linked (`context` then `task update --snapshot`)."
            )

        if index_is_stale:
            drifted_cnt = len(set(live_hashes) ^ set(indexed_hashes)) + sum(
                1 for k, v in live_hashes.items() if k in indexed_hashes and indexed_hashes[k] != v
            )
            stale_warnings.append(
                f"INDEX STALE ({drifted_cnt} file delta(s) vs live checkout): run "
                f"`agent-orch --project {project.slug} index` and compile a fresh brief "
                "before trusting cached symbols."
            )

        # Evaluate historical verification currency
        ver_currencies = [
            self.evaluate_verification_currency(
                vr,
                project=project,
                worktree_id=worktree_id,
                live_git_head=git_state.head_commit,
                live_hashes=live_hashes,
                live_fingerprint=live_fp,
            )
            for vr in ver_records
        ]
        last_ver = ver_currencies[0] if ver_currencies else None
        if last_ver is None:
            missing_evidence.append(
                "No test/verification evidence recorded yet "
                "(origin=unknown; do NOT claim current_observed)."
            )
        elif last_ver.currency_status == "stale-unrelated":
            stale_warnings.append(
                f"UNRELATED DRIFT SINCE '{last_ver.result.upper()}' VERIFICATION "
                f"(stale-unrelated): {last_ver.reason}"
            )
            next_checks.append(
                f"Confirm `{last_ver.command}` on live tree "
                "(unrelated files drifted; historical test did not fail)."
            )
        elif not last_ver.is_current:
            stale_warnings.append(
                f"PRIOR '{last_ver.result.upper()}' VERIFICATION IS STALE "
                f"({last_ver.currency_status}): {last_ver.reason}"
            )
            next_checks.append(f"Re-run `{last_ver.command}` against the current checkout.")
        elif not last_ver.is_machine_verified:
            missing_evidence.append(
                f"Latest result (`{last_ver.command}` -> `{last_ver.result}`) is agent-reported, "
                "not independently machine-verified."
            )
            next_checks.append(f"Independently verify `{last_ver.command}` before completion.")

        needs_fresh_brief = (
            snap_currency.status in {"missing", "none", "stale-intersecting", "stale-unrelated"}
            or index_is_stale
        )
        if needs_fresh_brief:
            next_checks.append(
                f"Run `agent-orch --project {project.slug} index` then "
                f'`agent-orch --project {project.slug} context "{task.objective}" '
                f"--budget {token_budget} --out brief.json`."
            )

        # Resolve ordered events with active vs superseded classification
        superseded_ids = {ev.supersedes_event_id for ev in events if ev.supersedes_event_id}
        active_decisions = [
            ev
            for ev in events
            if ev.event_kind in {TaskEventKind.DECISION, TaskEventKind.CORRECTION}
            and ev.event_id not in superseded_ids
        ]
        active_blockers = [
            ev
            for ev in events
            if ev.event_kind == TaskEventKind.BLOCKER and ev.event_id not in superseded_ids
        ]
        failed_attempts = [
            ev
            for ev in events
            if ev.event_kind == TaskEventKind.FAILED_ATTEMPT and ev.event_id not in superseded_ids
        ]

        # Build code/test references read-only with live freshness labels
        refs: list[TaskResumeReference] = []
        seen_ref_paths: set[str] = set()

        def _live_freshness(
            rp: str, recorded_sha: str | None = None
        ) -> Literal["current", "modified", "missing", "unindexed"]:
            if rp not in live_hashes:
                return "missing"
            if recorded_sha and live_hashes[rp] != recorded_sha:
                return "modified"
            if rp not in indexed_hashes:
                return "unindexed"
            if indexed_hashes[rp] != live_hashes[rp]:
                return "modified"
            return "current"

        if linked_snap is not None:
            for rf in linked_snap.ranked_files[:6]:
                rec_sha = linked_snap.referenced_files.get(rf.rel_path)
                fresh = _live_freshness(rf.rel_path, rec_sha)
                exp_cmd = (
                    f"agent-orch --project {project.slug} context-expand {linked_snap.package_id} "
                    f"--ref {rf.evidence_id} --budget 1024"
                    if (fresh == "current" and snap_currency.is_valid and rf.evidence_id)
                    else None
                )
                refs.append(
                    TaskResumeReference(
                        evidence_id=rf.evidence_id,
                        rel_path=rf.rel_path,
                        reason=rf.why_included or "snapshot-ranked",
                        freshness=fresh,
                        is_test=rf.is_test,
                        expand_command=exp_cmd,
                    )
                )
                seen_ref_paths.add(rf.rel_path)

        # Supplement with read-only live index search + linked files if needed
        query_text = f"{task.objective} {task.next_action}"
        for hit in self.repo.search_symbols(project.project_id, query_text, limit=8):
            if hit.rel_path in seen_ref_paths:
                continue
            fresh = _live_freshness(hit.rel_path)
            refs.append(
                TaskResumeReference(
                    evidence_id=None,
                    rel_path=hit.rel_path,
                    reason=f"symbol:{hit.symbol_name}",
                    freshness=fresh,
                    is_test=_is_test_path(hit.rel_path),
                )
            )
            seen_ref_paths.add(hit.rel_path)
        for hit in self.repo.search_fts(project.project_id, query_text, limit=8):
            if hit.rel_path in seen_ref_paths:
                continue
            fresh = _live_freshness(hit.rel_path)
            refs.append(
                TaskResumeReference(
                    evidence_id=None,
                    rel_path=hit.rel_path,
                    reason="fts5-match",
                    freshness=fresh,
                    is_test=_is_test_path(hit.rel_path),
                )
            )
            seen_ref_paths.add(hit.rel_path)
        for lr in task.linked_refs:
            if lr.startswith("ev:") or lr in seen_ref_paths:
                continue
            refs.append(
                TaskResumeReference(
                    evidence_id=None,
                    rel_path=lr,
                    reason="task-linked-file",
                    freshness=_live_freshness(lr),
                    is_test=_is_test_path(lr),
                )
            )
            seen_ref_paths.add(lr)

        # Surface live test files explicitly if none showed up yet
        if not any(r.is_test for r in refs):
            for rp in sorted(live_hashes):
                if _is_test_path(rp) and rp not in seen_ref_paths:
                    refs.append(
                        TaskResumeReference(
                            evidence_id=None,
                            rel_path=rp,
                            reason="project-test-candidate",
                            freshness=_live_freshness(rp),
                            is_test=True,
                        )
                    )
                    seen_ref_paths.add(rp)
                    if sum(1 for r in refs if r.is_test) >= 2:
                        break

        constraints = _extract_constraints({f.rel_path: f.content for f in disc.files})

        pkg = ResumePackage(
            task=task,
            project_id=project.project_id,
            project_slug=project.slug,
            project_name=project.name,
            worktree_id=worktree_id,
            live_git_head=git_state.head_commit,
            live_git_dirty=git_state.dirty,
            live_fingerprint=live_fp,
            index_is_stale=index_is_stale,
            token_budget=token_budget,
            reserve_output_tokens=reserve_output_tokens,
            effective_budget=effective_budget,
            estimated_tokens=0,
            tokenizer_id=counter.tokenizer_id,
            token_count_exact=counter.is_exact,
            target_model_fit_verified=fit_verified,
            tokenizer_attribution=fit_note,
            counted_target=counted_target,
            untrusted_data_notice=UNTRUSTED_DATA_NOTICE,
            constraints=constraints[:6],
            stale_warnings=stale_warnings,
            last_verification=last_ver,
            verification_history=ver_currencies[:6],
            snapshot_currency=snap_currency,
            active_decisions=active_decisions,
            failed_attempts=failed_attempts,
            active_blockers=active_blockers,
            recent_events=list(reversed(events[-8:])),
            code_and_test_refs=refs[:10],
            missing_evidence=missing_evidence[:6],
            next_checks=next_checks[:4],
            generated_at=utc_now_iso(),
        )

        # Pack cleanly without EVER truncating stale_warnings, constraints, failed_attempts, etc.
        est = counter.count(_serialize_resume(pkg, counted_target))
        seen_ests: set[int] = set()
        for _ in range(12):
            trial = pkg.model_copy(update={"estimated_tokens": est})
            while counter.count(_serialize_resume(trial, counted_target)) > effective_budget:
                if trial.recent_events:
                    trial = trial.model_copy(update={"recent_events": trial.recent_events[:-1]})
                elif len(trial.verification_history) > 1:
                    trial = trial.model_copy(
                        update={"verification_history": trial.verification_history[:-1]}
                    )
                elif len(trial.code_and_test_refs) > 2:
                    trial = trial.model_copy(
                        update={"code_and_test_refs": trial.code_and_test_refs[:-1]}
                    )
                elif trial.missing_evidence:
                    trial = trial.model_copy(
                        update={"missing_evidence": trial.missing_evidence[:-1]}
                    )
                elif trial.code_and_test_refs:
                    trial = trial.model_copy(
                        update={"code_and_test_refs": trial.code_and_test_refs[:-1]}
                    )
                else:
                    req = counter.count(_serialize_resume(trial, counted_target))
                    raise BudgetTooSmallError(
                        effective_budget=effective_budget,
                        required_tokens=req,
                        tokenizer_id=counter.tokenizer_id,
                        token_count_exact=counter.is_exact,
                        message=(
                            f"Mandatory resume objective, constraints, failed attempts, and stale "
                            f"warnings require {req} tokens ({counter.tokenizer_id}), exceeding "
                            f"effective budget {effective_budget}."
                        ),
                    )
            pkg = trial
            new_est = counter.count(_serialize_resume(pkg, counted_target))
            if new_est == est:
                break
            if new_est in seen_ests:
                fixed = None
                lo = max(1, min(est, new_est) - 1)
                hi = min(effective_budget, max(est, new_est) + 4) + 1
                for cand in range(lo, hi):
                    probe = pkg.model_copy(update={"estimated_tokens": cand})
                    if counter.count(_serialize_resume(probe, counted_target)) == cand:
                        fixed = cand
                        pkg = probe
                        break
                if fixed is not None:
                    est = fixed
                    break
                if pkg.recent_events:
                    pkg = pkg.model_copy(update={"recent_events": pkg.recent_events[:-1]})
                elif len(pkg.code_and_test_refs) > 1:
                    pkg = pkg.model_copy(update={"code_and_test_refs": pkg.code_and_test_refs[:-1]})
                seen_ests.clear()
                est = counter.count(_serialize_resume(pkg, counted_target))
                continue
            seen_ests.add(est)
            est = new_est
        else:
            pkg = pkg.model_copy(update={"estimated_tokens": est})

        rendered = render_resume_markdown(pkg)
        final_count = counter.count(_serialize_resume(pkg, counted_target))
        if final_count > effective_budget:
            raise BudgetTooSmallError(
                effective_budget=effective_budget,
                required_tokens=final_count,
                tokenizer_id=counter.tokenizer_id,
                token_count_exact=counter.is_exact,
                message=(
                    f"Mandatory resume state requires {final_count} tokens, exceeding "
                    f"effective budget {effective_budget}."
                ),
            )
        return pkg, rendered
