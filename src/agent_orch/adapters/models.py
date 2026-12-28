"""Provider-independent model and coding-agent adapter contracts (M4.1)."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import Field

from agent_orch.models import StrictModel, ToolAvailability

PrivacyTier = Literal["local-offline", "local-network", "remote-api"]
AdapterKind = Literal["model-api", "coding-agent-cli", "manual-handoff"]
CodingTier = Literal["small", "medium", "strong"]


class ModelCapabilities(StrictModel):
    """Explicit capability, cost, and privacy declaration for one adapter."""

    adapter_id: str
    provider: str
    model_name: str
    adapter_kind: AdapterKind
    context_window: int
    supports_tools: bool
    supports_structured_output: bool
    coding_tier: CodingTier
    is_local: bool
    privacy_tier: PrivacyTier
    cost_per_1k_input_usd: float | None = None
    cost_per_1k_output_usd: float | None = None
    rate_limit_rpm: int | None = None
    requires_explicit_opt_in: bool = False
    notes: str = ""


class AdapterProbeResult(StrictModel):
    """Live availability check result for one configured adapter."""

    capabilities: ModelCapabilities
    status: ToolAvailability
    endpoint_or_command: str | None = None
    reason: str | None = None


class GenerationRequest(StrictModel):
    """Normalized prompt generation payload for compatible adapters."""

    system_prompt: str = ""
    user_prompt: str
    max_tokens: int = Field(default=512, ge=16, le=32768)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    require_json: bool = False


class GenerationResponse(StrictModel):
    """Normalized response emitted without hiding errors or fabricating outputs."""

    adapter_id: str
    model_name: str
    status: Literal["ok", "unavailable", "error", "manual_export"]
    content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float | None = None
    error: str | None = None


class ModelAdapter(Protocol):
    """Provider-independent interface separating providers from callers."""

    def capabilities(self) -> ModelCapabilities:
        """Return declared static capabilities, privacy tier, and pricing."""
        ...

    def probe(self) -> AdapterProbeResult:
        """Probe real local runtime, binary, or explicit opt-in config availability."""
        ...

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Execute a prompt or portable handoff export without fabricating success."""
        ...
