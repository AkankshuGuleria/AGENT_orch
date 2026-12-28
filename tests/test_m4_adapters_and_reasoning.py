"""Tests for M4.1-M4.4 model adapters, zero-paid router, and external reasoning state machine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_orch.adapters.models import (
    AdapterProbeResult,
    GenerationRequest,
    GenerationResponse,
    ModelCapabilities,
)
from agent_orch.adapters.providers import (
    LlamaCppAdapter,
    ManualHandoffAdapter,
    OptInRemoteApiAdapter,
    build_default_adapters,
)
from agent_orch.adapters.router import ModelRouter, RoutingPolicy
from agent_orch.cli.app import app
from agent_orch.memory import MemoryStore
from agent_orch.models import ToolAvailability
from agent_orch.reasoning.workflow import (
    HypothesisRecord,
    ReasoningWorkflowEngine,
    SubTaskItem,
    WorkflowError,
    WorkflowPhase,
)
from agent_orch.registry.service import ProjectRegistry
from agent_orch.security.filters import ProjectMismatchError
from agent_orch.storage.db import Database
from agent_orch.storage.repository import WorkspaceRepository

runner = CliRunner()


class _FakeAdapter:
    def __init__(
        self,
        adapter_id: str,
        *,
        provider: str = "fake",
        tier: str = "small",
        is_local: bool = True,
        cost_in: float = 0.0,
        status: ToolAvailability = ToolAvailability.AVAILABLE,
        context_window: int = 8192,
        supports_tools: bool = True,
        supports_structured: bool = True,
    ) -> None:
        self._status = status
        self._caps = ModelCapabilities(
            adapter_id=adapter_id,
            provider=provider,
            model_name=adapter_id,
            adapter_kind="model-api",
            context_window=context_window,
            supports_tools=supports_tools,
            supports_structured_output=supports_structured,
            coding_tier=tier,  # type: ignore[arg-type]
            is_local=is_local,
            privacy_tier="local-offline" if is_local else "remote-api",
            cost_per_1k_input_usd=cost_in,
            cost_per_1k_output_usd=cost_in,
            requires_explicit_opt_in=not is_local,
        )

    def capabilities(self) -> ModelCapabilities:
        return self._caps

    def probe(self) -> AdapterProbeResult:
        return AdapterProbeResult(
            capabilities=self._caps,
            status=self._status,
            reason=None if self._status == ToolAvailability.AVAILABLE else "offline",
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(
            adapter_id=self._caps.adapter_id,
            model_name=self._caps.model_name,
            status="ok",
            content="ok",
        )


def test_m4_adapters_enforce_opt_in_and_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify remote opt-in refusal, manual export offline, and non-loopback blocking."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-12345678901234567890")
    remote_off = OptInRemoteApiAdapter(
        adapter_id="openai:remote",
        provider="openai-compatible",
        model_name="gpt-4o-mini",
        env_var="OPENAI_API_KEY",
        base_url="https://api.openai.com/v1",
        allow_remote=False,
    )
    assert remote_off.probe().status == ToolAvailability.UNAVAILABLE
    resp = remote_off.generate(GenerationRequest(user_prompt="hi"))
    assert resp.status == "unavailable"

    non_loopback = LlamaCppAdapter(base_url="http://192.168.1.50:8080")
    assert non_loopback.probe().status == ToolAvailability.UNAVAILABLE
    assert "Non-loopback" in (non_loopback.probe().reason or "")
    assert non_loopback.generate(GenerationRequest(user_prompt="hi")).status == "unavailable"

    manual = ManualHandoffAdapter(target="codex")
    assert manual.probe().status == ToolAvailability.AVAILABLE
    exported = manual.generate(GenerationRequest(user_prompt="Inspect checkout"))
    assert exported.status == "manual_export"
    assert "Inspect checkout" in exported.content

    defaults = build_default_adapters(repo_root=tmp_path, allow_remote=False)
    assert len(defaults) >= 6


def test_m4_router_enforces_local_zero_paid_api_and_escalation() -> None:
    """Router selects zero-cost local models under default policy and escalates on demand."""
    local_small = _FakeAdapter("local:small", tier="small", is_local=True, cost_in=0.0)
    local_strong = _FakeAdapter("local:strong", tier="strong", is_local=True, cost_in=0.0)
    remote_strong = _FakeAdapter("remote:strong", tier="strong", is_local=False, cost_in=0.005)
    manual = ManualHandoffAdapter(target="generic-local")

    router = ModelRouter([remote_strong, local_small, manual])
    decision = router.select(RoutingPolicy())
    assert decision.local_zero_paid_api_mode is True
    assert decision.selected is not None
    assert decision.selected.capabilities.adapter_id == "local:small"
    assert "remote:strong" in decision.rejected_reasons

    # Escalation picks stronger local model when present without leaking into remote APIs
    router_with_strong = ModelRouter([remote_strong, local_small, local_strong, manual])
    esc = router_with_strong.select_escalation("local:small", policy=RoutingPolicy())
    assert esc.selected is not None
    assert esc.selected.capabilities.adapter_id == "local:strong"

    # Opt-in remote policy unlocks remote model when explicitly authorized
    remote_decision = router.select(
        RoutingPolicy(
            local_only=False,
            allow_remote=True,
            max_cost_per_1k_usd=0.01,
            min_coding_tier="strong",
            allow_manual_fallback=False,
        )
    )
    assert remote_decision.selected is not None
    assert remote_decision.selected.capabilities.adapter_id == "remote:strong"


def test_m4_reasoning_workflow_state_machine_gates_recovery_and_learn(
    workspace_home: Path, tmp_path: Path
) -> None:
    """Exercise full UNDERSTAND -> LEARN lifecycle, approval gate, retry exhaustion, and CLI."""
    repo = tmp_path / "wf-repo"
    repo.mkdir()
    (repo / "app.py").write_text(
        "def compute(x: int) -> int:\n    return x + 1\n", encoding="utf-8"
    )
    other_repo = tmp_path / "other-repo"
    other_repo.mkdir()
    (other_repo / "other.py").write_text("x = 1\n", encoding="utf-8")

    db = Database(workspace_home / "workspace.db")
    store = WorkspaceRepository(db)
    registry = ProjectRegistry(store)
    proj = registry.add_project(repo, name="wf")
    other = registry.add_project(other_repo, name="other")

    router = ModelRouter(
        [
            _FakeAdapter("local:small", tier="small"),
            _FakeAdapter("local:medium", tier="strong"),
        ]
    )
    engine = ReasoningWorkflowEngine(db, store, router=router)

    # 1. Start high-impact run -> PLAN blocks at awaiting_approval -> approve -> VERIFY failure ->
    #    RECOVER -> retry -> VERIFY observed pass -> REVIEW -> LEARN -> COMPLETED
    run = engine.start(proj, "Fix off-by-one bug in compute", high_impact=True, max_retries=1)
    assert run.phase == WorkflowPhase.UNDERSTAND
    assert run.current_adapter_id in {"local:small", "local:medium"}

    with pytest.raises(ProjectMismatchError):
        engine.get_run(other, run.run_id)

    # Skipping phases directly raises WorkflowError
    with pytest.raises(WorkflowError):
        engine.implement(proj, run.run_id, "Skip straight to edit")

    run = engine.decompose(
        proj,
        run.run_id,
        [SubTaskItem(subtask_id="t1", description="Inspect compute", verification_cmd="pytest")],
    )
    assert run.phase == WorkflowPhase.DECOMPOSE

    run = engine.investigate(proj, run.run_id, files=["app.py"], notes=["Checked return x + 1"])
    assert run.phase == WorkflowPhase.INVESTIGATE

    run = engine.hypothesize(
        proj,
        run.run_id,
        hypotheses=[
            HypothesisRecord(
                hypothesis_id="h1",
                summary="Use exact arithmetic offset",
                assumptions=["Integers only"],
                evidence_refs=["app.py:1"],
            ),
            HypothesisRecord(hypothesis_id="h2", summary="Fallback branch", risk="high"),
        ],
        selected_id="h1",
        alternatives_compared=["h1 vs h2"],
    )
    assert run.phase == WorkflowPhase.HYPOTHESIZE
    statuses = {h.hypothesis_id: h.status for h in run.hypotheses}
    assert statuses == {"h1": "selected", "h2": "rejected"}

    run = engine.plan(proj, run.run_id, "Patch compute carefully and verify syntax")
    assert run.phase == WorkflowPhase.PLAN
    assert run.status == "awaiting_approval"

    # Human approval required before IMPLEMENT
    with pytest.raises(WorkflowError):
        engine.implement(proj, run.run_id, "Attempt before approval")

    run = engine.approve(proj, run.run_id, approved=True, actor="dev", reason="Reviewed plan")
    assert run.status == "active"

    run = engine.implement(proj, run.run_id, "Applied fix to app.py")
    assert run.phase == WorkflowPhase.IMPLEMENT

    # Failed observed verification routes to RECOVER (retry 1/1) instead of skipping to REVIEW
    run = engine.verify(
        proj,
        run.run_id,
        command="pytest -q",
        observed_passed=False,
        evidence="AssertionError on boundary input",
        failure_class="test_failure",
    )
    assert run.phase == WorkflowPhase.RECOVER
    assert run.retry_count == 1
    assert run.failure_records[0].failure_class == "test_failure"
    assert any(h.hypothesis_id == "h1" and h.status == "falsified" for h in run.hypotheses)

    # Re-hypothesize, plan, implement, pass observed verification -> REVIEW -> LEARN -> COMPLETED
    run = engine.hypothesize(
        proj,
        run.run_id,
        hypotheses=[
            HypothesisRecord(
                hypothesis_id="h3", summary="Revised fix", evidence_refs=["app.py:2"]
            )
        ],
        selected_id="h3",
    )
    run = engine.plan(proj, run.run_id, "Revised bounded patch")
    run = engine.implement(proj, run.run_id, "Applied revised patch")
    run = engine.verify(
        proj,
        run.run_id,
        command="pytest -q",
        observed_passed=True,
        evidence="1 passed",
    )
    assert run.phase == WorkflowPhase.REVIEW

    run = engine.complete(
        proj,
        run.run_id,
        review_notes="Clean diff, zero regressions.",
        lesson="Check arithmetic boundary before committing.",
        memory_rel_path="app.py",
        memory_line=1,
    )
    assert run.phase == WorkflowPhase.COMPLETED
    assert run.status == "completed"
    memories = MemoryStore(db).recall(proj)
    assert any("Check arithmetic boundary" in m.statement for m in memories)

    # 2. Verify retry exhaustion escalates cleanly instead of looping
    run2 = engine.start(proj, "Hard bug", max_retries=0)
    run2 = engine.decompose(proj, run2.run_id, [SubTaskItem(subtask_id="t1", description="step")])
    run2 = engine.investigate(proj, run2.run_id, files=["app.py"], notes=["note"])
    run2 = engine.recover(
        proj, run2.run_id, failure_class="stale_context", summary="Repeated failure"
    )
    assert run2.phase == WorkflowPhase.ESCALATED
    assert run2.status == "escalated"

    # 3. Verify CLI `agent list`, `agent route`, `workflow start|list|status|approve`
    cli_list = runner.invoke(
        app, ["--home", str(workspace_home), "agent", "list", "--project", "wf", "--json"]
    )
    assert cli_list.exit_code == 0, cli_list.output
    assert json.loads(cli_list.stdout)["adapters"]

    cli_route = runner.invoke(
        app, ["--home", str(workspace_home), "agent", "route", "--project", "wf", "--json"]
    )
    assert cli_route.exit_code == 0, cli_route.output
    assert json.loads(cli_route.stdout)["local_zero_paid_api_mode"] is True

    cli_wf = runner.invoke(
        app,
        [
            "--home",
            str(workspace_home),
            "workflow",
            "start",
            "CLI workflow check",
            "--project",
            "wf",
            "--high-impact",
            "--json",
        ],
    )
    assert cli_wf.exit_code == 0, cli_wf.output
    wf_id = json.loads(cli_wf.stdout)["run_id"]

    cli_app = runner.invoke(
        app,
        [
            "--home",
            str(workspace_home),
            "workflow",
            "approve",
            wf_id,
            "--project",
            "wf",
            "--actor",
            "user",
            "--reason",
            "Authorized via CLI",
            "--json",
        ],
    )
    assert cli_app.exit_code == 0, cli_app.output
    assert json.loads(cli_app.stdout)["approval_granted"] is True
