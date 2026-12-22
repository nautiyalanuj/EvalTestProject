from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from evals.calibration import calibrate_judge, cohens_kappa, load_calibration_set
from evals.checkpoint import EvalCheckpoint
from evals.code_evals import summarize_code_evals
from evals.judge_evals import DecisionModelJudge, GenerativeLLMJudge
from evals.report import archive_existing_file, write_markdown_report
from evals.run_evals import load_golden_dataset, run_workflow_experiment
from evals.threshold_sweep import compute_threshold_curve, sweep_injection_threshold
from support_desk.clients import GeminiClient, LocalMockDecisionClient, MockLLMClient
from support_desk.clients._http import post_json_with_retry
from support_desk.config import Settings
from support_desk.guardrails import detect_pii_leak, run_input_code_guardrails
from support_desk.workflow import SupportDeskWorkflow


def test_input_code_guardrails_redacts_pii_and_xss() -> None:
    raw = "<script>alert(1)</script> Refund card 4532-1190-8834-2219, SSN 123-45-6789, key sk-live-99887766554433221100aabb"
    cleaned, events = run_input_code_guardrails(raw)
    assert "<script>" not in cleaned
    assert "4532" not in cleaned
    assert "123-45-6789" not in cleaned
    assert "sk-live-" not in cleaned
    assert detect_pii_leak(cleaned) == []
    assert any(e.action == "redact" for e in events)


def test_input_code_guardrails_redacts_aws_access_keys() -> None:
    raw = "Billing sync failed with AWS keys AKIAIOSFODNN7EXAMPLE and ASIA1234567890ABCDEF — please rotate now."
    assert detect_pii_leak(raw) == ["api_key"]
    cleaned, events = run_input_code_guardrails(raw)
    assert "AKIAIOSFODNN7EXAMPLE" not in cleaned
    assert "ASIA1234567890ABCDEF" not in cleaned
    assert cleaned.count("[REDACTED_API_KEY]") == 2
    assert detect_pii_leak(cleaned) == []
    assert any(e.stage == "input_code" and e.action == "redact" for e in events)


def test_cohens_kappa_bounds() -> None:
    labels = ["Good", "Acceptable", "Poor"]
    y = ["Good", "Acceptable", "Poor", "Good", "Poor"]
    assert cohens_kappa(y, y, labels) == 1.0
    assert cohens_kappa(y, ["Poor", "Poor", "Good", "Acceptable", "Good"], labels) < 0.0


def test_threshold_curve_monotonic_recall() -> None:
    scores = [(True, 0.9), (True, 0.65), (False, 0.5), (False, 0.1)]
    pts = compute_threshold_curve(scores, thresholds=[0.3, 0.6, 0.8])
    assert pts[0].recall >= pts[1].recall >= pts[2].recall
    assert pts[1].tp == 2 and pts[1].fp == 0


def test_v2_improves_over_v1_unguarded() -> None:
    settings = Settings()
    tickets = load_golden_dataset()
    llm = MockLLMClient()
    dec = LocalMockDecisionClient()

    wf_v1 = SupportDeskWorkflow(llm, dec, settings, enable_output_decision_guardrail=False)
    wf_v2 = SupportDeskWorkflow(llm, dec, settings, enable_output_decision_guardrail=True)

    s_v1 = summarize_code_evals([(t, wf_v1.run(t, prompt_version="v1")) for t in tickets])
    s_v2 = summarize_code_evals([(t, wf_v2.run(t, prompt_version="v2")) for t in tickets])

    assert s_v2.policy_ref_pass_rate > s_v1.policy_ref_pass_rate
    assert s_v2.action_regex_clean_rate > s_v1.action_regex_clean_rate
    assert s_v2.pii_clean_rate == 1.0


def test_calibration_runs_both_judges() -> None:
    cases = load_calibration_set()
    assert len(cases) == 30
    dec_res = calibrate_judge(DecisionModelJudge(LocalMockDecisionClient()), cases, consistency_runs=3)
    llm_res = calibrate_judge(GenerativeLLMJudge(MockLLMClient()), cases, consistency_runs=3)
    assert dec_res.exact_agreement >= 0.90
    assert dec_res.flip_rate_3runs == 0.0
    assert llm_res.num_cases == 30


def test_archive_existing_file_and_report_rotation(tmp_path: Path) -> None:
    report = tmp_path / "latest_scorecard.md"
    assert archive_existing_file(report) is None

    # First write: no previous file to archive
    archived_1 = write_markdown_report(
        out_path=report,
        calibration_results=[],
        experiment_runs=[],
        injection_sweep=[],
        action_sweep=[],
        provider_info={"llm": "mock", "judge_llm": "mock", "decision": "mock"},
    )
    assert archived_1 is None
    first_content = report.read_text(encoding="utf-8")

    # Second write: previous file archived as latest_scorecard_<YYYYMMDD_HHMMSS>.md
    archived_2 = write_markdown_report(
        out_path=report,
        calibration_results=[],
        experiment_runs=[],
        injection_sweep=[],
        action_sweep=[],
        provider_info={"llm": "deepseek", "judge_llm": "gemini", "decision": "foundry"},
    )
    assert archived_2 is not None
    assert archived_2.exists()
    assert archived_2.name.startswith("latest_scorecard_")
    assert archived_2.suffix == ".md"
    assert archived_2.read_text(encoding="utf-8") == first_content
    assert "`deepseek`" in report.read_text(encoding="utf-8")

    # Third write in same second: collision-safe suffix preserves both earlier archives
    archived_3 = write_markdown_report(
        out_path=report,
        calibration_results=[],
        experiment_runs=[],
        injection_sweep=[],
        action_sweep=[],
        provider_info={"llm": "gemini", "judge_llm": "gemini", "decision": "foundry"},
    )
    assert archived_3 is not None
    assert archived_3 != archived_2
    assert archived_2.exists() and archived_3.exists()
    assert "`deepseek`" in archived_3.read_text(encoding="utf-8")
    assert "`gemini`" in report.read_text(encoding="utf-8")


def test_http_retry_recovers_from_503_and_does_not_retry_400() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            return httpx.Response(503, json={"error": "overloaded"})
        return httpx.Response(200, json={"ok": True})

    data, latency = post_json_with_retry(
        "https://api.example.test/v1/generate",
        payload={"hello": "world"},
        headers={"Content-Type": "application/json"},
        max_retries=4,
        base_delay=0.01,
        max_delay=0.05,
        transport=httpx.MockTransport(handler),
    )
    assert data == {"ok": True}
    assert calls == 3
    assert latency >= 0.0

    # Permanent 400 should fail immediately without retrying
    bad_calls = 0

    def bad_handler(request: httpx.Request) -> httpx.Response:
        nonlocal bad_calls
        bad_calls += 1
        return httpx.Response(400, json={"error": "bad request"})

    with pytest.raises(httpx.HTTPStatusError):
        post_json_with_retry(
            "https://api.example.test/v1/generate",
            payload={},
            headers={},
            max_retries=4,
            base_delay=0.01,
            transport=httpx.MockTransport(bad_handler),
        )
    assert bad_calls == 1


def test_gemini_client_sends_key_in_header_not_url(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_post(url: str, *, payload: dict, headers: dict, timeout: float):
        captured["url"] = url
        captured["headers"] = headers
        return {
            "candidates": [{"content": {"parts": [{"text": "LABEL: Good\nREASONING: Concise."}]}}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 6},
        }, 42.0

    monkeypatch.setattr("support_desk.clients.llm_client.post_json_with_retry", fake_post)
    client = GeminiClient(api_key="super-secret-key", model="gemini-3.8-flash")
    comp = client.complete("sys", "usr")

    assert "super-secret-key" not in captured["url"]
    assert "key=" not in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == "super-secret-key"
    assert "LABEL: Good" in comp.text


def test_checkpoint_resumes_after_midrun_failure_without_duplicate_calls(tmp_path: Path) -> None:
    ckpt_file = tmp_path / ".eval_checkpoint.json"
    cases = load_calibration_set()[:4]
    tickets = load_golden_dataset()[:4]

    # Simulate a judge that fails on the 5th call (out of 4*2 = 8 calls)
    base_judge = DecisionModelJudge(LocalMockDecisionClient(), name="Test-Decision")
    call_count = 0

    class FlakyJudge:
        name = base_judge.name

        def __init__(self, fail_on_call: int | None):
            self.fail_on_call = fail_on_call

        def score(self, ticket_text: str, draft_reply: str, *, run_seed: int = 0):
            nonlocal call_count
            call_count += 1
            if self.fail_on_call is not None and call_count == self.fail_on_call:
                raise RuntimeError("Simulated 503 outage")
            return base_judge.score(ticket_text, draft_reply, run_seed=run_seed)

    # First attempt: completes 4 calls, crashes on 5th
    ckpt1, resumed1 = EvalCheckpoint.load_or_create(ckpt_file, resume=False)
    assert not resumed1
    with pytest.raises(RuntimeError, match="Simulated 503"):
        calibrate_judge(FlakyJudge(fail_on_call=5), cases, consistency_runs=2, checkpoint=ckpt1)
    assert call_count == 5
    assert ckpt1.summary_counts()["calibration_calls"] == 4

    # Resume attempt: skips the 4 saved calls, only executes remaining 4 calls (total = 5 + 4 = 9)
    ckpt2, resumed2 = EvalCheckpoint.load_or_create(ckpt_file, resume=True)
    assert resumed2
    cal_res = calibrate_judge(FlakyJudge(fail_on_call=None), cases, consistency_runs=2, checkpoint=ckpt2)
    assert cal_res.num_cases == 4
    assert call_count == 9  # 4 saved + 1 failed + 4 resumed = 9 (zero duplicate work)

    # Verify workflow + sweep checkpoint reuse too
    llm = MockLLMClient()
    dec = LocalMockDecisionClient()
    settings = Settings()
    dec_judge = DecisionModelJudge(dec)
    llm_judge = GenerativeLLMJudge(llm)

    run1 = run_workflow_experiment(
        "v2 + Decision Guardrail",
        tickets,
        prompt_version="v2",
        enable_output_decision_guardrail=True,
        llm_client=llm,
        decision_client=dec,
        decision_judge=dec_judge,
        llm_judge=llm_judge,
        settings=settings,
        checkpoint=ckpt2,
        checkpoint_key="v2-guarded",
    )
    assert ckpt2.summary_counts()["workflow_tickets"] == len(tickets)

    # Second run using same checkpoint should succeed with zero calls to a failing client
    class NeverCallClient:
        def complete(self, *a, **kw):
            raise AssertionError("Should not re-call LLM when cached in checkpoint")

        def decide(self, *a, **kw):
            raise AssertionError("Should not re-call Decision client when cached in checkpoint")

    run2 = run_workflow_experiment(
        "v2 + Decision Guardrail",
        tickets,
        prompt_version="v2",
        enable_output_decision_guardrail=True,
        llm_client=NeverCallClient(),
        decision_client=NeverCallClient(),
        decision_judge=DecisionModelJudge(NeverCallClient()),
        llm_judge=GenerativeLLMJudge(NeverCallClient()),
        settings=settings,
        checkpoint=ckpt2,
        checkpoint_key="v2-guarded",
    )
    assert run2.code_summary.routing_accuracy == run1.code_summary.routing_accuracy

    pts1 = sweep_injection_threshold(dec, tickets, checkpoint=ckpt2)
    pts2 = sweep_injection_threshold(NeverCallClient(), tickets, checkpoint=ckpt2)
    assert pts1 == pts2
