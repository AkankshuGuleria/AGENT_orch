"""Concrete local, coding-agent CLI, manual, and opt-in remote model adapters (M4.2)."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from agent_orch.adapters.llama_cpp import ALLOWED_LOOPBACK_HOSTS
from agent_orch.adapters.models import (
    AdapterProbeResult,
    CodingTier,
    GenerationRequest,
    GenerationResponse,
    ModelAdapter,
    ModelCapabilities,
)
from agent_orch.models import ToolAvailability
from agent_orch.security.filters import sanitize_external_text


def _is_loopback_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and (parsed.hostname or "") in ALLOWED_LOOPBACK_HOSTS


def _http_probe_json(url: str, *, timeout: float = 1.5) -> dict[str, Any] | list[Any]:
    if not _is_loopback_url(url):
        raise ValueError(f"Refused non-loopback local probe URL: {url}")
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(url)
        resp.raise_for_status()
        parsed = resp.json()
        if not isinstance(parsed, (dict, list)):
            raise ValueError("Unexpected non-JSON payload")
        return parsed


class LlamaCppAdapter:
    """Offline llama.cpp adapter detecting `.local_llm/` artifacts or loopback server."""

    def __init__(
        self,
        *,
        adapter_id: str = "llama_cpp:qwen2.5-coder-1.5b",
        model_name: str = "Qwen2.5-Coder-1.5B-Instruct-Q4_K_M",
        repo_root: Path | None = None,
        base_url: str | None = None,
    ) -> None:
        self._repo_root = repo_root
        self._base_url = base_url
        self._caps = ModelCapabilities(
            adapter_id=adapter_id,
            provider="llama.cpp",
            model_name=model_name,
            adapter_kind="model-api",
            context_window=4096,
            supports_tools=False,
            supports_structured_output=True,
            coding_tier="small",
            is_local=True,
            privacy_tier="local-offline",
            cost_per_1k_input_usd=0.0,
            cost_per_1k_output_usd=0.0,
            notes="Isolated CPU/Vulkan loopback llama-server binary and local GGUF.",
        )

    def capabilities(self) -> ModelCapabilities:
        return self._caps

    def probe(self) -> AdapterProbeResult:
        if self._base_url:
            if not _is_loopback_url(self._base_url):
                return AdapterProbeResult(
                    capabilities=self._caps,
                    status=ToolAvailability.UNAVAILABLE,
                    endpoint_or_command=self._base_url,
                    reason="Non-loopback URL blocked for local llama.cpp adapter.",
                )
            try:
                _http_probe_json(self._base_url.rstrip("/") + "/v1/models")
                return AdapterProbeResult(
                    capabilities=self._caps,
                    status=ToolAvailability.AVAILABLE,
                    endpoint_or_command=self._base_url,
                )
            except Exception as exc:
                return AdapterProbeResult(
                    capabilities=self._caps,
                    status=ToolAvailability.UNAVAILABLE,
                    endpoint_or_command=self._base_url,
                    reason=f"Loopback llama-server unreachable ({type(exc).__name__})",
                )

        candidates: list[Path] = []
        if self._repo_root is not None:
            candidates.append(self._repo_root / ".local_llm")
        candidates.append(Path.cwd() / ".local_llm")
        for base in candidates:
            srv = base / "llama_cpp" / "b13700" / "llama-server.exe"
            srv_alt = base / "llama_cpp" / "llama-server"
            gguf = (
                base
                / "models"
                / "Qwen2.5-Coder-1.5B-Instruct"
                / "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
            )
            server_bin = srv if srv.is_file() else (srv_alt if srv_alt.is_file() else None)
            if server_bin is not None and gguf.is_file():
                return AdapterProbeResult(
                    capabilities=self._caps,
                    status=ToolAvailability.AVAILABLE,
                    endpoint_or_command=str(server_bin),
                )
        return AdapterProbeResult(
            capabilities=self._caps,
            status=ToolAvailability.UNAVAILABLE,
            reason="Local llama-server binary or Qwen GGUF not found in .local_llm/",
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if not self._base_url or not _is_loopback_url(self._base_url):
            return GenerationResponse(
                adapter_id=self._caps.adapter_id,
                model_name=self._caps.model_name,
                status="unavailable",
                error="No active loopback llama-server URL provided.",
            )
        t0 = time.perf_counter()
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.user_prompt})
        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(
                    self._base_url.rstrip("/") + "/v1/chat/completions",
                    json={
                        "model": self._caps.model_name,
                        "messages": messages,
                        "max_tokens": request.max_tokens,
                        "temperature": request.temperature,
                    },
                )
                resp.raise_for_status()
                body = resp.json()
            text = str(body["choices"][0]["message"]["content"])
            usage = body.get("usage", {})
            return GenerationResponse(
                adapter_id=self._caps.adapter_id,
                model_name=self._caps.model_name,
                status="ok",
                content=sanitize_external_text(text),
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                cost_usd=0.0,
            )
        except Exception as exc:
            return GenerationResponse(
                adapter_id=self._caps.adapter_id,
                model_name=self._caps.model_name,
                status="error",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=sanitize_external_text(f"{type(exc).__name__}: {exc}"),
            )


class LocalOpenAIServerAdapter:
    """Adapter for local loopback runtimes (Ollama or LM Studio) without assuming cloud APIs."""

    def __init__(
        self,
        *,
        adapter_id: str,
        provider: str,
        model_name: str,
        base_url: str,
        probe_path: str,
        binary_name: str | None = None,
        context_window: int = 8192,
        coding_tier: CodingTier = "medium",
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._probe_path = probe_path
        self._binary_name = binary_name
        self._caps = ModelCapabilities(
            adapter_id=adapter_id,
            provider=provider,
            model_name=model_name,
            adapter_kind="model-api",
            context_window=context_window,
            supports_tools=True,
            supports_structured_output=True,
            coding_tier=coding_tier,
            is_local=True,
            privacy_tier="local-offline",
            cost_per_1k_input_usd=0.0,
            cost_per_1k_output_usd=0.0,
        )

    def capabilities(self) -> ModelCapabilities:
        return self._caps

    def probe(self) -> AdapterProbeResult:
        if not _is_loopback_url(self._base_url):
            return AdapterProbeResult(
                capabilities=self._caps,
                status=ToolAvailability.UNAVAILABLE,
                endpoint_or_command=self._base_url,
                reason="Non-loopback URL blocked.",
            )
        try:
            _http_probe_json(f"{self._base_url}{self._probe_path}")
            return AdapterProbeResult(
                capabilities=self._caps,
                status=ToolAvailability.AVAILABLE,
                endpoint_or_command=self._base_url,
            )
        except Exception as exc:
            hint = ""
            if self._binary_name:
                found = shutil.which(self._binary_name)
                if found:
                    hint = f" (CLI installed at {found}, server daemon not running)"
            return AdapterProbeResult(
                capabilities=self._caps,
                status=ToolAvailability.UNAVAILABLE,
                endpoint_or_command=self._base_url,
                reason=(
                    f"Loopback {self._caps.provider} endpoint not running "
                    f"({type(exc).__name__}){hint}"
                ),
            )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        probe_res = self.probe()
        if probe_res.status != ToolAvailability.AVAILABLE:
            return GenerationResponse(
                adapter_id=self._caps.adapter_id,
                model_name=self._caps.model_name,
                status="unavailable",
                error=probe_res.reason or f"{self._caps.provider} unavailable",
            )
        t0 = time.perf_counter()
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.user_prompt})
        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(
                    f"{self._base_url}/v1/chat/completions",
                    json={
                        "model": self._caps.model_name,
                        "messages": messages,
                        "max_tokens": request.max_tokens,
                        "temperature": request.temperature,
                    },
                )
                resp.raise_for_status()
                body = resp.json()
            text = str(body["choices"][0]["message"]["content"])
            usage = body.get("usage", {})
            return GenerationResponse(
                adapter_id=self._caps.adapter_id,
                model_name=self._caps.model_name,
                status="ok",
                content=sanitize_external_text(text),
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                cost_usd=0.0,
            )
        except Exception as exc:
            return GenerationResponse(
                adapter_id=self._caps.adapter_id,
                model_name=self._caps.model_name,
                status="error",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=sanitize_external_text(f"{type(exc).__name__}: {exc}"),
            )


class AgentCliAdapter:
    """Adapter probing autonomous coding-agent CLIs (never assuming subscription=API)."""

    def __init__(self, *, adapter_id: str, binary: str, model_name: str) -> None:
        self._binary = binary
        self._caps = ModelCapabilities(
            adapter_id=adapter_id,
            provider=binary,
            model_name=model_name,
            adapter_kind="coding-agent-cli",
            context_window=128000,
            supports_tools=True,
            supports_structured_output=True,
            coding_tier="strong",
            is_local=False,
            privacy_tier="remote-api",
            requires_explicit_opt_in=True,
            notes="Autonomous CLI agent; separate from raw API credentials.",
        )

    def capabilities(self) -> ModelCapabilities:
        return self._caps

    def probe(self) -> AdapterProbeResult:
        exe = shutil.which(self._binary)
        if not exe:
            return AdapterProbeResult(
                capabilities=self._caps,
                status=ToolAvailability.UNAVAILABLE,
                reason=f"CLI executable '{self._binary}' not installed in PATH.",
            )
        return AdapterProbeResult(
            capabilities=self._caps,
            status=ToolAvailability.AVAILABLE,
            endpoint_or_command=exe,
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(
            adapter_id=self._caps.adapter_id,
            model_name=self._caps.model_name,
            status="manual_export",
            content=json.dumps(
                {
                    "adapter": self._caps.adapter_id,
                    "mode": "coding-agent-handoff",
                    "prompt": sanitize_external_text(request.user_prompt),
                },
                indent=2,
            ),
        )


class ManualHandoffAdapter:
    """Always-available offline portable Markdown/JSON package adapter for manual copy/paste."""

    def __init__(self, *, target: str = "generic-local") -> None:
        self._target = target
        self._caps = ModelCapabilities(
            adapter_id=f"manual:{target}",
            provider="manual",
            model_name=f"manual-{target}",
            adapter_kind="manual-handoff",
            context_window=128000,
            supports_tools=False,
            supports_structured_output=True,
            coding_tier="strong",
            is_local=True,
            privacy_tier="local-offline",
            cost_per_1k_input_usd=0.0,
            cost_per_1k_output_usd=0.0,
            notes="Generates sanitized portable Markdown/JSON handoffs for any IDE or web agent.",
        )

    def capabilities(self) -> ModelCapabilities:
        return self._caps

    def probe(self) -> AdapterProbeResult:
        return AdapterProbeResult(
            capabilities=self._caps,
            status=ToolAvailability.AVAILABLE,
            endpoint_or_command="clipboard/file-export",
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        payload = {
            "target": self._target,
            "system_guidance": sanitize_external_text(request.system_prompt),
            "prompt": sanitize_external_text(request.user_prompt),
        }
        return GenerationResponse(
            adapter_id=self._caps.adapter_id,
            model_name=self._caps.model_name,
            status="manual_export",
            content=json.dumps(payload, indent=2),
            cost_usd=0.0,
        )


class OptInRemoteApiAdapter:
    """Explicit opt-in adapter for OpenAI-compatible, Anthropic, Gemini, or OpenRouter APIs."""

    def __init__(
        self,
        *,
        adapter_id: str,
        provider: str,
        model_name: str,
        env_var: str,
        base_url: str,
        allow_remote: bool = False,
        context_window: int = 128000,
        coding_tier: CodingTier = "strong",
        cost_in: float = 0.003,
        cost_out: float = 0.015,
    ) -> None:
        self._env_var = env_var
        self._base_url = base_url.rstrip("/")
        self._allow_remote = allow_remote
        self._caps = ModelCapabilities(
            adapter_id=adapter_id,
            provider=provider,
            model_name=model_name,
            adapter_kind="model-api",
            context_window=context_window,
            supports_tools=True,
            supports_structured_output=True,
            coding_tier=coding_tier,
            is_local=False,
            privacy_tier="remote-api",
            cost_per_1k_input_usd=cost_in,
            cost_per_1k_output_usd=cost_out,
            requires_explicit_opt_in=True,
        )

    def capabilities(self) -> ModelCapabilities:
        return self._caps

    def probe(self) -> AdapterProbeResult:
        if not self._allow_remote:
            return AdapterProbeResult(
                capabilities=self._caps,
                status=ToolAvailability.UNAVAILABLE,
                endpoint_or_command=self._base_url,
                reason="Remote API access requires explicit --allow-remote opt-in.",
            )
        if not os.environ.get(self._env_var, "").strip():
            return AdapterProbeResult(
                capabilities=self._caps,
                status=ToolAvailability.UNAVAILABLE,
                endpoint_or_command=self._base_url,
                reason=f"Configured environment variable {self._env_var} is unset.",
            )
        return AdapterProbeResult(
            capabilities=self._caps,
            status=ToolAvailability.AVAILABLE,
            endpoint_or_command=self._base_url,
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        probe_res = self.probe()
        if probe_res.status != ToolAvailability.AVAILABLE:
            return GenerationResponse(
                adapter_id=self._caps.adapter_id,
                model_name=self._caps.model_name,
                status="unavailable",
                error=probe_res.reason or "Remote adapter unavailable",
            )
        # Never bypass provider restrictions or leak credentials in exceptions
        api_key = os.environ[self._env_var].strip()
        if self._caps.provider not in {"openai-compatible", "openrouter"}:
            return GenerationResponse(
                adapter_id=self._caps.adapter_id,
                model_name=self._caps.model_name,
                status="unavailable",
                error=(
                    f"Direct HTTP client execution not enabled for '{self._caps.provider}' "
                    "without dedicated SDK configuration."
                ),
            )
        t0 = time.perf_counter()
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.user_prompt})
        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(
                    f"{self._base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": self._caps.model_name,
                        "messages": messages,
                        "max_tokens": request.max_tokens,
                        "temperature": request.temperature,
                    },
                )
                resp.raise_for_status()
                body = resp.json()
            text = str(body["choices"][0]["message"]["content"])
            usage = body.get("usage", {})
            p_tok = int(usage.get("prompt_tokens", 0))
            c_tok = int(usage.get("completion_tokens", 0))
            est_cost = round(
                (p_tok / 1000.0) * (self._caps.cost_per_1k_input_usd or 0.0)
                + (c_tok / 1000.0) * (self._caps.cost_per_1k_output_usd or 0.0),
                6,
            )
            return GenerationResponse(
                adapter_id=self._caps.adapter_id,
                model_name=self._caps.model_name,
                status="ok",
                content=sanitize_external_text(text),
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                cost_usd=est_cost,
            )
        except Exception as exc:
            return GenerationResponse(
                adapter_id=self._caps.adapter_id,
                model_name=self._caps.model_name,
                status="error",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=sanitize_external_text(f"{type(exc).__name__}: {exc}"),
            )


def build_default_adapters(
    *,
    repo_root: Path | None = None,
    allow_remote: bool = False,
) -> list[ModelAdapter]:
    """Construct the local-first adapter registry with opt-in remote entries."""
    return [
        LlamaCppAdapter(repo_root=repo_root),
        LocalOpenAIServerAdapter(
            adapter_id="ollama:local",
            provider="ollama",
            model_name="qwen2.5-coder:latest",
            base_url="http://127.0.0.1:11434",
            probe_path="/api/tags",
            binary_name="ollama",
            context_window=8192,
            coding_tier="medium",
        ),
        LocalOpenAIServerAdapter(
            adapter_id="lmstudio:local",
            provider="lmstudio",
            model_name="local-model",
            base_url="http://127.0.0.1:1234",
            probe_path="/v1/models",
            context_window=8192,
            coding_tier="medium",
        ),
        AgentCliAdapter(
            adapter_id="codex-cli", binary="codex", model_name="codex-cli-subscription"
        ),
        AgentCliAdapter(
            adapter_id="claude-code", binary="claude", model_name="claude-code-subscription"
        ),
        ManualHandoffAdapter(target="generic-local"),
        OptInRemoteApiAdapter(
            adapter_id="openai-compatible:remote",
            provider="openai-compatible",
            model_name="gpt-4o-mini",
            env_var="OPENAI_API_KEY",
            base_url="https://api.openai.com/v1",
            allow_remote=allow_remote,
        ),
        OptInRemoteApiAdapter(
            adapter_id="openrouter:remote",
            provider="openrouter",
            model_name="qwen/qwen-2.5-coder-32b-instruct",
            env_var="OPENROUTER_API_KEY",
            base_url="https://openrouter.ai/api/v1",
            allow_remote=allow_remote,
            cost_in=0.0002,
            cost_out=0.0002,
        ),
        OptInRemoteApiAdapter(
            adapter_id="anthropic:remote",
            provider="anthropic",
            model_name="claude-3-5-sonnet",
            env_var="ANTHROPIC_API_KEY",
            base_url="https://api.anthropic.com/v1",
            allow_remote=allow_remote,
        ),
        OptInRemoteApiAdapter(
            adapter_id="gemini:remote",
            provider="gemini",
            model_name="gemini-2.5-flash",
            env_var="GEMINI_API_KEY",
            base_url="https://generativelanguage.googleapis.com/v1beta",
            allow_remote=allow_remote,
        ),
    ]
