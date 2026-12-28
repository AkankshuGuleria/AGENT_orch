"""Cost, privacy, and capability-aware model router with zero-paid-API mode (M4.3)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from agent_orch.adapters.models import AdapterProbeResult, CodingTier, ModelAdapter
from agent_orch.models import StrictModel, ToolAvailability

_TIER_RANK: dict[CodingTier, int] = {"small": 1, "medium": 2, "strong": 3}


class RoutingPolicy(StrictModel):
    """Constraints controlling adapter selection across local and opt-in remote providers."""

    local_only: bool = True
    allow_remote: bool = False
    min_context_window: int = 2048
    require_tools: bool = False
    require_structured_output: bool = False
    min_coding_tier: CodingTier = "small"
    max_cost_per_1k_usd: float | None = 0.0
    allow_manual_fallback: bool = True
    preferred_adapter_id: str | None = None


class RoutingDecision(StrictModel):
    """Transparent routing outcome including rejections and rationale."""

    selected: AdapterProbeResult | None
    ranked_candidates: list[AdapterProbeResult] = Field(default_factory=list)
    rejected_reasons: dict[str, str] = Field(default_factory=dict)
    rationale: str
    local_zero_paid_api_mode: bool


class ModelRouter:
    """Select the best available adapter honoring privacy, cost, capability, and escalation."""

    def __init__(self, adapters: list[ModelAdapter]) -> None:
        self.adapters = list(adapters)

    def probe_all(self) -> list[AdapterProbeResult]:
        return [adapter.probe() for adapter in self.adapters]

    def select(self, policy: RoutingPolicy | None = None) -> RoutingDecision:
        cfg = policy or RoutingPolicy()
        probes = self.probe_all()
        rejected: dict[str, str] = {}
        eligible: list[tuple[float, AdapterProbeResult]] = []

        for probe in probes:
            caps = probe.capabilities
            aid = caps.adapter_id
            if probe.status != ToolAvailability.AVAILABLE:
                rejected[aid] = probe.reason or "unavailable"
                continue
            if cfg.local_only and not caps.is_local:
                rejected[aid] = "excluded by local_only zero-paid-API policy"
                continue
            if caps.requires_explicit_opt_in and not cfg.allow_remote:
                rejected[aid] = "requires explicit remote opt-in"
                continue
            if caps.adapter_kind == "manual-handoff" and not cfg.allow_manual_fallback:
                rejected[aid] = "manual handoff disabled by policy"
                continue
            if caps.context_window < cfg.min_context_window:
                rejected[aid] = (
                    f"context_window {caps.context_window} < required {cfg.min_context_window}"
                )
                continue
            if cfg.require_tools and not caps.supports_tools:
                rejected[aid] = "tool calls required but unsupported"
                continue
            if cfg.require_structured_output and not caps.supports_structured_output:
                rejected[aid] = "structured output required but unsupported"
                continue
            if _TIER_RANK[caps.coding_tier] < _TIER_RANK[cfg.min_coding_tier]:
                rejected[aid] = (
                    f"coding_tier '{caps.coding_tier}' below minimum '{cfg.min_coding_tier}'"
                )
                continue
            if cfg.max_cost_per_1k_usd is not None:
                in_cost = caps.cost_per_1k_input_usd
                if in_cost is None or in_cost > cfg.max_cost_per_1k_usd:
                    rejected[aid] = (
                        f"input cost ({in_cost}) exceeds max ({cfg.max_cost_per_1k_usd})"
                    )
                    continue

            score = 0.0
            # Prefer live executable local model APIs over manual export when both qualify
            if caps.adapter_kind == "model-api":
                score += 40.0
            elif caps.adapter_kind == "coding-agent-cli":
                score += 30.0
            else:
                score += 10.0

            if caps.is_local:
                score += 20.0
            score += _TIER_RANK[caps.coding_tier] * 8.0
            if caps.cost_per_1k_input_usd == 0.0:
                score += 5.0
            elif caps.cost_per_1k_input_usd is not None:
                score -= caps.cost_per_1k_input_usd * 100.0
            if cfg.preferred_adapter_id and aid == cfg.preferred_adapter_id:
                score += 50.0
            eligible.append((score, probe))

        eligible.sort(key=lambda pair: (-pair[0], pair[1].capabilities.adapter_id))
        ranked = [probe for _, probe in eligible]
        chosen = ranked[0] if ranked else None
        if chosen is None:
            rationale = "No adapter satisfied routing constraints."
        else:
            c = chosen.capabilities
            rationale = (
                f"Selected '{c.adapter_id}' ({c.adapter_kind}, privacy={c.privacy_tier}, "
                f"tier={c.coding_tier}, window={c.context_window})."
            )
        return RoutingDecision(
            selected=chosen,
            ranked_candidates=ranked,
            rejected_reasons=rejected,
            rationale=rationale,
            local_zero_paid_api_mode=cfg.local_only,
        )

    def select_escalation(
        self,
        current_adapter_id: str | None,
        *,
        policy: RoutingPolicy | None = None,
    ) -> RoutingDecision:
        """Select a stronger or distinct fallback adapter after bounded retries fail."""
        base = policy or RoutingPolicy()
        next_tier: Literal["small", "medium", "strong"] = "medium"
        if base.min_coding_tier == "medium":
            next_tier = "strong"
        escalated_policy = base.model_copy(
            update={
                "min_coding_tier": next_tier,
                "preferred_adapter_id": None,
            }
        )
        decision = self.select(escalated_policy)
        if decision.selected and decision.selected.capabilities.adapter_id == current_adapter_id:
            # Filter out current adapter explicitly if another candidate exists
            alternatives = [
                cand
                for cand in decision.ranked_candidates
                if cand.capabilities.adapter_id != current_adapter_id
            ]
            if alternatives:
                alt = alternatives[0]
                return decision.model_copy(
                    update={
                        "selected": alt,
                        "ranked_candidates": alternatives,
                        "rationale": (
                            f"Escalated from '{current_adapter_id}' "
                            f"to '{alt.capabilities.adapter_id}'."
                        ),
                    }
                )
        return decision
