from __future__ import annotations

from pathlib import Path

from evals.calibration import calibrate_judge, cohens_kappa, load_calibration_set
from evals.code_evals import summarize_code_evals
from evals.judge_evals import DecisionModelJudge, GenerativeLLMJudge
from evals.report import archive_existing_file, write_markdown_report
from evals.run_evals import load_golden_dataset
from evals.threshold_sweep import compute_threshold_curve
from support_desk.clients import LocalMockDecisionClient, MockLLMClient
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
