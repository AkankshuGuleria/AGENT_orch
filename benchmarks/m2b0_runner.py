"""Token parity experiment using the shared offline adapter."""

from __future__ import annotations

from agent_orch.adapters.llama_cpp import (
    ALLOWED_LOOPBACK_HOSTS,
    ChatRunnerProtocol,
    InferenceResult,
    LlamaCppLoopbackRunner,
    PromptParityReport,
    PromptTokenCounter,
    QwenChatPromptFormatter,
)

__all__ = [
    "PromptTokenCounter",
    "ChatRunnerProtocol",
    "PromptParityReport",
    "InferenceResult",
    "QwenChatPromptFormatter",
    "LlamaCppLoopbackRunner",
    "ALLOWED_LOOPBACK_HOSTS",
    "verify_runner_prompt_parity",
]


def verify_runner_prompt_parity(
    runner: ChatRunnerProtocol,
    formatter: PromptTokenCounter,
    *,
    total_window: int = 2048,
    reserve_output: int = 384,
) -> PromptParityReport:
    """Verify template parity, short/near-limit exact counts, and cache reporting."""
    short_msgs = [
        {"role": "system", "content": "Return strict JSON only."},
        {"role": "user", "content": "Summarize file paths concisely."},
    ]
    formatted_short = formatter.format_chatml(short_msgs, add_generation_prompt=True)
    short_local = formatter.count_messages(short_msgs, add_generation_prompt=True)
    try:
        runner_tmpl = runner.apply_template(short_msgs, add_generation_prompt=True)
        template_matched = runner_tmpl == formatted_short
    except Exception as exc:
        return PromptParityReport(
            verified=False,
            template_matched=False,
            short_prompt_matched=False,
            near_limit_matched=False,
            cache_probe_supported=False,
            short_local_tokens=short_local,
            short_tokenize_tokens=-1,
            short_usage_prompt_tokens=-1,
            near_local_tokens=0,
            near_tokenize_tokens=-1,
            near_usage_prompt_tokens=-1,
            error=f"/apply-template check failed: {exc}",
        )

    short_tok_ids = runner.tokenize(formatted_short, add_special=False, parse_special=True)
    short_res = runner.chat_complete(
        short_msgs,
        formatter=formatter,
        total_window=total_window,
        max_tokens=16,
        cache_prompt=False,
    )
    short_usage = short_res.prompt_tokens_runner or -1
    short_matched = (
        len(short_tok_ids) == short_local
        and short_res.status == "ok"
        and short_usage == short_local
    )

    # Probe cache_prompt=True reporting (`prompt_n` vs `cache_n`) cleanly on repeat call
    probe_first = runner.chat_complete(
        short_msgs,
        formatter=formatter,
        total_window=total_window,
        max_tokens=8,
        cache_prompt=True,
    )
    probe_repeat = runner.chat_complete(
        short_msgs,
        formatter=formatter,
        total_window=total_window,
        max_tokens=8,
        cache_prompt=True,
    )
    cache_probe_supported = (
        probe_first.processed_tokens_runner is not None
        or probe_first.cached_tokens_runner is not None
    )

    # Build a deterministic near-limit prompt safely inside (total_window - reserve_output)
    target_limit = total_window - reserve_output
    chunk = (
        "def verify_hash_match(expected: str, live: str) -> bool:\n    return expected == live\n"
    )
    filler_lines: list[str] = []
    while True:
        candidate_msgs = [
            {"role": "system", "content": "Return strict JSON only."},
            {"role": "user", "content": "\n".join([*filler_lines, chunk])},
        ]
        if formatter.count_messages(candidate_msgs, add_generation_prompt=True) > target_limit - 32:
            break
        filler_lines.append(chunk)
    near_msgs = [
        {"role": "system", "content": "Return strict JSON only."},
        {"role": "user", "content": "\n".join(filler_lines) or chunk},
    ]
    formatted_near = formatter.format_chatml(near_msgs, add_generation_prompt=True)
    near_local = formatter.count_messages(near_msgs, add_generation_prompt=True)
    near_tok_ids = runner.tokenize(formatted_near, add_special=False, parse_special=True)
    near_res = runner.chat_complete(
        near_msgs,
        formatter=formatter,
        total_window=total_window,
        max_tokens=16,
        cache_prompt=False,
    )
    near_usage = near_res.prompt_tokens_runner or -1
    near_matched = (
        len(near_tok_ids) == near_local
        and near_res.status == "ok"
        and near_usage == near_local
        and near_usage <= target_limit
    )

    verified = bool(template_matched and short_matched and near_matched)
    err: str | None = None
    if not verified:
        err = (
            f"Parity mismatch: template_matched={template_matched}, "
            f"short=({short_local}/{len(short_tok_ids)}/{short_usage}), "
            f"near=({near_local}/{len(near_tok_ids)}/{near_usage})"
        )

    return PromptParityReport(
        verified=verified,
        template_matched=template_matched,
        short_prompt_matched=short_matched,
        near_limit_matched=near_matched,
        cache_probe_supported=cache_probe_supported,
        short_local_tokens=short_local,
        short_tokenize_tokens=len(short_tok_ids),
        short_usage_prompt_tokens=short_usage,
        near_local_tokens=near_local,
        near_tokenize_tokens=len(near_tok_ids),
        near_usage_prompt_tokens=near_usage,
        cache_probe_first_prompt_n=probe_first.processed_tokens_runner,
        cache_probe_first_cache_n=probe_first.cached_tokens_runner,
        cache_probe_repeat_prompt_n=probe_repeat.processed_tokens_runner,
        cache_probe_repeat_cache_n=probe_repeat.cached_tokens_runner,
        error=err,
    )
