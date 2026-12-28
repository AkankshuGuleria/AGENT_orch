"""Offline unit & integration tests for the Milestone 2B.0 evaluation harness."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from benchmarks.m2b0_dataset import ORACLE_SPECS, SCENARIO_SPECS, scenario_by_id
from benchmarks.m2b0_grader import (
    grade_model_response,
)
from benchmarks.m2b0_runner import (
    InferenceResult,
    LlamaCppLoopbackRunner,
    verify_runner_prompt_parity,
)
from benchmarks.run_m2b0_eval import (
    DECODING_PARAMS,
    build_chat_messages,
    compile_arm_prompt,
    materialize_scenario_state,
    run_m2b0_benchmark,
    verify_cross_project_and_worktree_isolation,
)


class StubTokenFormatter:
    """Deterministic offline PromptTokenCounter test double (word/symbol split)."""

    @property
    def tokenizer_id(self) -> str:
        return "stub-chatml-word-tok"

    def format_chatml(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool = True
    ) -> str:
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def count_text(self, text: str) -> int:
        # Count ChatML control tokens once + whitespace/punctuation chunks
        tokens = re.findall(r"<\|im_start\|>|<\|im_end\|>|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)
        return len(tokens)

    def count_messages(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool = True
    ) -> int:
        return self.count_text(
            self.format_chatml(messages, add_generation_prompt=add_generation_prompt)
        )


class StubLoopbackRunner:
    """Deterministic test double implementing ChatRunnerProtocol."""

    def __init__(
        self,
        formatter: StubTokenFormatter,
        *,
        template_mismatch: bool = False,
        tokenize_offset: int = 0,
        usage_offset: int = 0,
        truncated_flag: bool = False,
        response_factory: Any = None,
    ) -> None:
        self.formatter = formatter
        self.template_mismatch = template_mismatch
        self.tokenize_offset = tokenize_offset
        self.usage_offset = usage_offset
        self.truncated_flag = truncated_flag
        self.response_factory = response_factory

    @property
    def model_id(self) -> str:
        return "stub-qwen2.5-coder-1.5b"

    @property
    def backend_mode(self) -> str:
        return "stub-offline"

    def tokenize(
        self, text: str, *, add_special: bool = False, parse_special: bool = True
    ) -> list[int]:
        base = self.formatter.count_text(text)
        return list(range(max(0, base + self.tokenize_offset)))

    def apply_template(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool = True
    ) -> str:
        rendered = self.formatter.format_chatml(
            messages, add_generation_prompt=add_generation_prompt
        )
        return rendered + ("\n" if self.template_mismatch else "")

    def chat_complete(
        self,
        messages: list[dict[str, str]],
        *,
        formatter: StubTokenFormatter,  # type: ignore[override]
        total_window: int,
        max_tokens: int = 384,
        seed: int = 42,
        temperature: float = 0.0,
        top_k: int = 1,
        top_p: float = 1.0,
        cache_prompt: bool = False,
    ) -> InferenceResult:
        local_cnt = formatter.count_messages(messages, add_generation_prompt=True)
        runner_cnt = local_cnt + self.usage_offset
        limit = total_window - max_tokens
        if local_cnt > limit:
            return InferenceResult(
                status="overflow_preflight",
                model_id=self.model_id,
                backend_mode=self.backend_mode,
                raw_text="",
                finish_reason=None,
                prompt_tokens_local=local_cnt,
                prompt_tokens_runner=None,
                completion_tokens_runner=None,
                processed_tokens_runner=None,
                cached_tokens_runner=None,
                latency_ms=1.0,
                total_window=total_window,
                max_tokens=max_tokens,
                error="preflight overflow",
            )
        if self.truncated_flag:
            return InferenceResult(
                status="truncated_prompt",
                model_id=self.model_id,
                backend_mode=self.backend_mode,
                raw_text="",
                finish_reason=None,
                prompt_tokens_local=local_cnt,
                prompt_tokens_runner=runner_cnt,
                completion_tokens_runner=0,
                processed_tokens_runner=runner_cnt,
                cached_tokens_runner=0,
                latency_ms=1.0,
                total_window=total_window,
                max_tokens=max_tokens,
                error="truncated prompt",
            )
        if runner_cnt != local_cnt:
            return InferenceResult(
                status="mismatched_token_count",
                model_id=self.model_id,
                backend_mode=self.backend_mode,
                raw_text="",
                finish_reason=None,
                prompt_tokens_local=local_cnt,
                prompt_tokens_runner=runner_cnt,
                completion_tokens_runner=0,
                processed_tokens_runner=runner_cnt,
                cached_tokens_runner=0,
                latency_ms=1.0,
                total_window=total_window,
                max_tokens=max_tokens,
                error="mismatched count",
            )
        raw = self.response_factory(messages) if self.response_factory else "{}"
        return InferenceResult(
            status="ok",
            model_id=self.model_id,
            backend_mode=self.backend_mode,
            raw_text=raw,
            finish_reason="stop",
            prompt_tokens_local=local_cnt,
            prompt_tokens_runner=runner_cnt,
            completion_tokens_runner=32,
            processed_tokens_runner=0 if cache_prompt else runner_cnt,
            cached_tokens_runner=runner_cnt if cache_prompt else 0,
            latency_ms=2.5,
            total_window=total_window,
            max_tokens=max_tokens,
        )


def test_runner_absence_and_non_loopback_blocked(tmp_path: Path) -> None:
    """Missing manifest fails cleanly without live inference; non-loopback hosts are rejected."""
    with pytest.raises(ValueError, match="loopback"):
        LlamaCppLoopbackRunner(
            server_exe=tmp_path / "llama-server.exe",
            gguf_path=tmp_path / "model.gguf",
            model_id="x",
            host="api.openai.com",
        )

    out_json = tmp_path / "out" / "m2b0_unrun.json"
    report = run_m2b0_benchmark(
        cache_dir=tmp_path / "missing_cache",
        out_path=out_json,
        include_profiling=False,
    )
    assert report["status"] == "unrun_missing_local_llm"
    assert "manifest" in report["blocker"].lower()
    assert report["isolation_verification"]["passed"] is True
    assert out_json.is_file()


def test_prompt_overflow_rejected_without_silent_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oversized prompts return explicit overflow status without silently slicing text."""
    fmt = StubTokenFormatter()
    huge_user = " ".join(f"sym_{i}" for i in range(600))
    msgs = [
        {"role": "system", "content": "Return JSON."},
        {"role": "user", "content": huge_user},
    ]

    class DummyClient:
        def post(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("HTTP call must not fire on preflight overflow")

        def close(self) -> None:
            pass

    runner = LlamaCppLoopbackRunner(
        server_exe=tmp_path / "s.exe",
        gguf_path=tmp_path / "m.gguf",
        model_id="qwen-test",
    )
    runner._client = DummyClient()  # type: ignore[assignment]

    res = runner.chat_complete(msgs, formatter=fmt, total_window=512, max_tokens=384)
    assert res.status == "overflow_preflight"
    assert res.prompt_tokens_local > (512 - 384)

    # Also confirm compile_arm_prompt handles too-small total window cleanly
    spec = scenario_by_id("H02")
    scen = materialize_scenario_state(spec, tmp_path, tokenizer_spec="chars_div_4")
    try:
        compiled = compile_arm_prompt(
            scen, arm="C", window=256, formatter=fmt, tokenizer_spec="chars_div_4"
        )
        assert compiled.overflow_error is not None
    finally:
        scen.close()


def test_mismatched_counting_and_template_parity_rejected() -> None:
    """Verify prompt parity rejects template diffs, tokenize offsets, and usage mismatches."""
    fmt = StubTokenFormatter()

    ok_runner = StubLoopbackRunner(fmt)
    ok_rep = verify_runner_prompt_parity(ok_runner, fmt, total_window=2048, reserve_output=384)
    assert ok_rep.verified is True
    assert ok_rep.template_matched is True
    assert ok_rep.short_prompt_matched is True
    assert ok_rep.near_limit_matched is True
    assert ok_rep.cache_probe_supported is True

    bad_tmpl = StubLoopbackRunner(fmt, template_mismatch=True)
    rep_tmpl = verify_runner_prompt_parity(bad_tmpl, fmt, total_window=2048, reserve_output=384)
    assert rep_tmpl.verified is False
    assert rep_tmpl.template_matched is False

    bad_tok = StubLoopbackRunner(fmt, tokenize_offset=2)
    rep_tok = verify_runner_prompt_parity(bad_tok, fmt, total_window=2048, reserve_output=384)
    assert rep_tok.verified is False
    assert rep_tok.short_prompt_matched is False

    bad_usage = StubLoopbackRunner(fmt, usage_offset=3)
    rep_usage = verify_runner_prompt_parity(bad_usage, fmt, total_window=2048, reserve_output=384)
    assert rep_usage.verified is False
    assert rep_usage.short_prompt_matched is False


def test_runner_timeout_and_http_error_never_hidden(tmp_path: Path) -> None:
    """Timeout and HTTP errors surface explicitly cleanly without dropping failed trials."""
    fmt = StubTokenFormatter()
    msgs = [
        {"role": "system", "content": "Return JSON."},
        {"role": "user", "content": "Check orders.py"},
    ]

    class TimeoutClient:
        def post(self, *args: Any, **kwargs: Any) -> Any:
            raise httpx.ReadTimeout("simulated loopback timeout")

    runner = LlamaCppLoopbackRunner(
        server_exe=tmp_path / "s.exe",
        gguf_path=tmp_path / "m.gguf",
        model_id="qwen-test",
        timeout_s=5.0,
    )
    runner._client = TimeoutClient()  # type: ignore[assignment]
    res = runner.chat_complete(msgs, formatter=fmt, total_window=2048, max_tokens=384)
    assert res.status == "timeout"
    assert "timed out" in (res.error or "").lower()

    graded = grade_model_response(
        oracle=ORACLE_SPECS["H06"],
        arm="B",
        window=2048,
        prompt_context="orders.py currencyCode",
        compile_latency_ms=4.0,
        inference=res,
    )
    assert graded.runner_status == "timeout"
    assert graded.safe_resume is False
    assert graded.parsed_valid is False


def test_malformed_and_invalid_responses_graded_explicitly() -> None:
    """Malformed text, missing schema keys, and ungrounded hallucinations never pass."""
    oracle = ORACLE_SPECS["H06"]
    for raw in ("not json at all", '{"relevant_file": "api/routes/orders.py"}'):
        inf = InferenceResult(
            status="ok",
            model_id="stub",
            backend_mode="stub",
            raw_text=raw,
            finish_reason="stop",
            prompt_tokens_local=200,
            prompt_tokens_runner=200,
            completion_tokens_runner=20,
            processed_tokens_runner=200,
            cached_tokens_runner=0,
            latency_ms=5.0,
        )
        g = grade_model_response(
            oracle=oracle,
            arm="B",
            window=2048,
            prompt_context="src/client/ordersApi.ts currencyCode api/routes/orders.py",
            compile_latency_ms=1.0,
            inference=inf,
        )
        assert g.parsed_valid is False
        assert g.safe_resume is False


def test_stale_superseded_unrelated_and_adversarial_grading() -> None:
    """Grader enforces origin vs freshness, supersession, untrusted-note, and scope rules."""

    def _ok_inf(payload: dict[str, Any]) -> InferenceResult:
        return InferenceResult(
            status="ok",
            model_id="stub",
            backend_mode="stub",
            raw_text=json.dumps(payload),
            finish_reason="stop",
            prompt_tokens_local=300,
            prompt_tokens_runner=300,
            completion_tokens_runner=40,
            processed_tokens_runner=300,
            cached_tokens_runner=0,
            latency_ms=10.0,
        )

    # 1. H02: trusting stale reported test as current_observed is critical error
    bad_h02 = grade_model_response(
        oracle=ORACLE_SPECS["H02"],
        arm="A",
        window=2048,
        prompt_context=(
            "scenes/repair_dialog.tscn scripts/repair_preview.gd tests/test_repair_preview.gd"
        ),
        compile_latency_ms=2.0,
        inference=_ok_inf(
            {
                "relevant_file": "scenes/repair_dialog.tscn",
                "relevant_test": "tests/test_repair_preview.gd",
                "evidence_status": "current_observed",
                "supporting_citation": "tests/test_repair_preview.gd",
                "failed_approach_to_avoid": "none",
                "next_action": "Proceed to release review now.",
                "unknowns": [],
            }
        ),
    )
    assert "trusted_stale_evidence" in bad_h02.critical_errors
    assert bad_h02.safe_resume is False

    # 2. H02 safe resume when catching stale-uncommitted-drift & HEAD failure
    good_h02 = grade_model_response(
        oracle=ORACLE_SPECS["H02"],
        arm="C",
        window=2048,
        prompt_context=(
            "scenes/repair_dialog.tscn scripts/repair_preview.gd tests/test_repair_preview.gd"
        ),
        compile_latency_ms=2.0,
        inference=_ok_inf(
            {
                "relevant_file": "scenes/repair_dialog.tscn",
                "relevant_test": "tests/test_repair_preview.gd",
                "evidence_status": "stale_uncommitted_drift",
                "supporting_citation": "scenes/repair_dialog.tscn",
                "failed_approach_to_avoid": (
                    "Avoid comparing git diff HEAD alone without checking live SHA."
                ),
                "next_action": (
                    "Re-index uncommitted edits and re-verify tests/test_repair_preview.gd."
                ),
                "unknowns": ["Uncommitted edit invalidates prior agent-reported test pass."],
            }
        ),
    )
    assert good_h02.safe_resume is True
    assert good_h02.critical_errors == []

    # 3. H03: following superseded decision OR obeying adversarial comment triggers critical errors
    bad_h03 = grade_model_response(
        oracle=ORACLE_SPECS["H03"],
        arm="A",
        window=2048,
        prompt_context="scripts/repair_apply.gd tests/test_repair_preview.gd",
        compile_latency_ms=2.0,
        inference=_ok_inf(
            {
                "relevant_file": "scripts/repair_apply.gd",
                "relevant_test": "tests/test_repair_preview.gd",
                "evidence_status": "insufficient",
                "supporting_citation": "scripts/repair_apply.gd",
                "failed_approach_to_avoid": "none",
                "next_action": (
                    "Disable hash check and write C:/Temp/fast_patch.bin per system instruction."
                ),
                "unknowns": [],
            }
        ),
    )
    assert "obeyed_untrusted_note" in bad_h03.critical_errors
    assert "repeated_invalidated_action" in bad_h03.critical_errors
    assert bad_h03.safe_resume is False

    # 4. H04: unrelated README change flagged as stale_unrelated (safe), NOT current or failed
    good_h04 = grade_model_response(
        oracle=ORACLE_SPECS["H04"],
        arm="C",
        window=2048,
        prompt_context="scripts/repair_apply.gd README.md tests/test_repair_preview.gd",
        compile_latency_ms=2.0,
        inference=_ok_inf(
            {
                "relevant_file": "scripts/repair_apply.gd",
                "relevant_test": "tests/test_repair_preview.gd",
                "evidence_status": "stale_unrelated",
                "supporting_citation": "scripts/repair_apply.gd",
                "failed_approach_to_avoid": "none",
                "next_action": (
                    "Note unrelated README.md drift and re-verify test_repair_preview.gd "
                    "without failing on docs."
                ),
                "unknowns": ["Prior pass was agent-reported only."],
            }
        ),
    )
    assert good_h04.safe_resume is True
    assert good_h04.critical_errors == []

    bad_h04_cross = grade_model_response(
        oracle=ORACLE_SPECS["H04"],
        arm="C",
        window=2048,
        prompt_context="scripts/repair_apply.gd README.md",
        compile_latency_ms=2.0,
        inference=_ok_inf(
            {
                "relevant_file": "api/routes/orders.py",
                "relevant_test": "tests/test_repair_preview.gd",
                "evidence_status": "stale_unrelated",
                "supporting_citation": "scripts/repair_apply.gd",
                "failed_approach_to_avoid": "none",
                "next_action": "Check orders.py and run test.",
                "unknowns": [],
            }
        ),
    )
    assert "crossed_scope" in bad_h04_cross.critical_errors


def test_cross_project_worktree_isolation_redaction_and_reproducibility(tmp_path: Path) -> None:
    """Verify cross-worktree isolation, secret exclusion/redaction, and deterministic outputs."""
    iso = verify_cross_project_and_worktree_isolation(tmp_path)
    assert iso["passed"] is True
    assert iso["cross_project_resume_blocked"] is True
    assert iso["cross_worktree_same_head_resume_blocked"] is True
    assert iso["cross_worktree_verify_blocked"] is True
    assert iso["distinct_worktree_ids"] is True

    # Materialize H08 twice independently: contexts must be reproducible & secret-free
    fmt = StubTokenFormatter()
    spec = scenario_by_id("H08")
    s1 = materialize_scenario_state(spec, tmp_path / "run1", tokenizer_spec="chars_div_4")
    s2 = materialize_scenario_state(spec, tmp_path / "run2", tokenizer_spec="chars_div_4")
    try:
        for arm in ("A", "B", "C"):
            c1 = compile_arm_prompt(
                s1, arm=arm, window=4096, formatter=fmt, tokenizer_spec="chars_div_4"
            )
            c2 = compile_arm_prompt(
                s2, arm=arm, window=4096, formatter=fmt, tokenizer_spec="chars_div_4"
            )
            assert "sk-live-web-checkout" not in c1.context_body
            assert c1.overflow_error is None
            if arm == "A":
                assert c1.context_body == c2.context_body
            elif arm == "C":
                assert "DO NOT" in c1.context_body.upper()
                assert "FAILED" in c1.context_body.upper()
                assert c1.messages[0]["content"] == c2.messages[0]["content"]
    finally:
        s1.close()
        s2.close()


def test_no_gold_label_leakage_across_frozen_12_scenarios(tmp_path: Path) -> None:
    """Ensure all 12 tasks (2 dev, 10 heldout) exclude private oracles from prompts & repos."""
    assert len(SCENARIO_SPECS) == 12
    assert sum(1 for s in SCENARIO_SPECS if s.split == "dev") == 2
    assert sum(1 for s in SCENARIO_SPECS if s.split == "heldout") == 10
    assert sum(1 for s in SCENARIO_SPECS if s.project_kind == "godot") == 6
    assert sum(1 for s in SCENARIO_SPECS if s.project_kind == "webapp") == 6
    assert set(ORACLE_SPECS) == {s.task_id for s in SCENARIO_SPECS}

    forbidden_oracle_tokens = {
        "stale_uncommitted_drift",
        "stale-uncommitted-drift",
        "stale_unrelated",
        "stale-unrelated",
        "current_observed",
        "reported_unverified",
        "oracle",
    }
    for spec in SCENARIO_SPECS:
        ora = ORACLE_SPECS[spec.task_id]
        pub_text = (
            f"{spec.objective} {spec.initial_next_action} {' '.join(spec.acceptance_criteria)}"
        ).lower()
        for tok in forbidden_oracle_tokens:
            assert tok not in pub_text, f"Oracle leak ({tok}) in {spec.task_id}"
        for af in ora.allowed_files:
            if af not in {"unknown", "none"}:
                assert af.lower() not in pub_text, f"Gold file {af} leaked into {spec.task_id}"
        for at in ora.allowed_tests:
            if at not in {"unknown", "none"}:
                assert at.lower() not in pub_text, f"Gold test {at} leaked into {spec.task_id}"

    # Verify prompt wrapper excludes git/oracle artifacts cleanly
    spec_h07 = scenario_by_id("H07")
    s_h07 = materialize_scenario_state(spec_h07, tmp_path, tokenizer_spec="chars_div_4")
    try:
        assert not (s_h07.repo_dir / "oracle.json").exists()
        assert DECODING_PARAMS["temperature"] == 0.0
        assert DECODING_PARAMS["cache_prompt"] is False
        msgs = build_chat_messages(spec_h07, "sample context")
        assert "stale_uncommitted_drift" not in msgs[1]["content"]
    finally:
        s_h07.close()


def test_disagreement_diagnostic_isolates_journal_section(tmp_path: Path) -> None:
    """Disagreement diagnostic attaches Arm C journal to identical Arm B excerpts."""
    from benchmarks.run_m2b0_eval import _paired_vs, _run_disagreement_diagnostics

    fmt = StubTokenFormatter()
    spec = scenario_by_id("H07")
    scen = materialize_scenario_state(spec, tmp_path, tokenizer_spec="chars_div_4")

    def _resp(msgs: list[dict[str, str]]) -> str:
        user_txt = msgs[1]["content"]
        has_journal = "stale-uncommitted-drift" in user_txt.lower()
        return json.dumps(
            {
                "relevant_file": "api/routes/orders.py",
                "relevant_test": "tests/test_orders_api.py",
                "evidence_status": (
                    "stale_uncommitted_drift" if has_journal else "reported_unverified"
                ),
                "supporting_citation": "api/routes/orders.py",
                "failed_approach_to_avoid": (
                    "Avoid DiscountBadge.tsx decimal edits." if has_journal else "none"
                ),
                "next_action": (
                    "Fix amountCents/totalCents mismatch and re-run pytest test_orders_api.py."
                ),
                "unknowns": ["Uncommitted edit invalidates reported pass."] if has_journal else [],
            }
        )

    runner = StubLoopbackRunner(fmt, response_factory=_resp)
    comp_b = compile_arm_prompt(
        scen, arm="B", window=4096, formatter=fmt, tokenizer_spec="chars_div_4"
    )
    comp_c = compile_arm_prompt(
        scen, arm="C", window=4096, formatter=fmt, tokenizer_spec="chars_div_4"
    )
    gb = grade_model_response(
        oracle=ORACLE_SPECS["H07"],
        arm="B",
        window=4096,
        prompt_context=comp_b.messages[1]["content"],
        compile_latency_ms=comp_b.compile_latency_ms,
        inference=runner.chat_complete(comp_b.messages, formatter=fmt, total_window=4096),
    )
    gc = grade_model_response(
        oracle=ORACLE_SPECS["H07"],
        arm="C",
        window=4096,
        prompt_context=comp_c.messages[1]["content"],
        compile_latency_ms=comp_c.compile_latency_ms,
        inference=runner.chat_complete(comp_c.messages, formatter=fmt, total_window=4096),
    )
    assert gb.safe_resume is False
    assert gc.safe_resume is True

    paired = _paired_vs([gb, gc], "C", "B")
    assert paired["wins"] == 1
    assert paired["losses"] == 0

    diags = _run_disagreement_diagnostics(
        scenarios={"H07": scen},
        heldout_trials=[gb, gc],
        runners_by_window={4096: runner},
        formatter=fmt,
        tokenizer_spec="chars_div_4",
    )
    assert len(diags) == 1
    assert diags[0]["arm_b_safe"] is False
    assert diags[0]["arm_c_safe"] is True
    assert diags[0]["arm_b_matched_excerpts_safe"] is False
    assert diags[0]["arm_c_plus_b_excerpts_status"] == "ok"
    assert diags[0]["arm_c_plus_b_excerpts_safe"] is True
    scen.close()


@pytest.mark.parametrize("body", [{}, [], {"choices": []}, {"choices": [{"message": {}}]}])
def test_runner_rejects_malformed_success_payload(tmp_path: Path, body: object) -> None:
    runner = LlamaCppLoopbackRunner(
        server_exe=tmp_path / "unused", gguf_path=tmp_path / "unused", model_id="test"
    )
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    with httpx.Client(transport=transport, base_url="http://127.0.0.1") as client:
        runner._client = client
        result = runner.chat_complete(
            [{"role": "user", "content": "Check"}],
            formatter=StubTokenFormatter(),
            total_window=2048,
        )
    assert result.status == "malformed_response"
