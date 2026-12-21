from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console

from evals.calibration import calibrate_judge, load_calibration_set
from evals.code_evals import summarize_code_evals
from evals.judge_evals import DecisionModelJudge, GenerativeLLMJudge
from evals.report import (
    ExperimentRun,
    archive_existing_file,
    print_calibration_table,
    print_experiment_comparison,
    print_threshold_sweep,
    write_markdown_report,
)
from evals.threshold_sweep import sweep_action_boundary_threshold, sweep_injection_threshold
from support_desk.clients import build_decision_client, build_judge_llm_client, build_llm_client
from support_desk.config import DATA_DIR, REPORTS_DIR, get_settings
from support_desk.models import TicketCase, WorkflowResult
from support_desk.workflow import SupportDeskWorkflow

console = Console()


def load_golden_dataset(path: Path | None = None) -> list[TicketCase]:
    p = path or (DATA_DIR / "golden_dataset.jsonl")
    lines = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [TicketCase.model_validate(json.loads(line)) for line in lines]


def run_workflow_experiment(
    label: str,
    tickets: list[TicketCase],
    *,
    prompt_version: str,
    enable_output_decision_guardrail: bool,
    llm_client,
    decision_client,
    decision_judge: DecisionModelJudge,
    llm_judge: GenerativeLLMJudge,
    settings,
    trace_out: Path | None = None,
) -> ExperimentRun:
    wf = SupportDeskWorkflow(
        llm_client=llm_client,
        decision_client=decision_client,
        settings=settings,
        enable_output_decision_guardrail=enable_output_decision_guardrail,
    )
    pairs: list[tuple[TicketCase, WorkflowResult]] = []
    for t in tickets:
        res = wf.run(t, prompt_version=prompt_version)
        pairs.append((t, res))

    code_summary = summarize_code_evals(pairs)

    # Tier 2 Judges score all finalized customer-facing drafts for in-scope tickets
    dec_labels: list[str] = []
    llm_labels: list[str] = []
    for t, res in pairs:
        if res.status in ("draft_ready", "blocked_output_guardrail"):
            dec_labels.append(decision_judge.score(res.sanitized_text, res.final_response).brand_voice)
            llm_labels.append(llm_judge.score(res.sanitized_text, res.final_response).brand_voice)

    def _share(labels: list[str], target: str) -> float:
        return round(sum(1 for x in labels if x == target) / len(labels), 4) if labels else 0.0

    avg_lat = round(sum(r.total_latency_ms for _, r in pairs) / len(pairs), 2) if pairs else 0.0

    if trace_out is not None:
        trace_out.parent.mkdir(parents=True, exist_ok=True)
        archive_existing_file(trace_out)
        with trace_out.open("w", encoding="utf-8") as fh:
            for t, r in pairs:
                fh.write(json.dumps({"ticket": t.model_dump(), "result": r.model_dump()}) + "\n")

    return ExperimentRun(
        label=label,
        prompt_version=prompt_version,
        output_guardrail_enabled=enable_output_decision_guardrail,
        code_summary=code_summary,
        decision_judge_good_rate=_share(dec_labels, "Good"),
        decision_judge_poor_rate=_share(dec_labels, "Poor"),
        llm_judge_good_rate=_share(llm_labels, "Good"),
        llm_judge_poor_rate=_share(llm_labels, "Poor"),
        avg_total_latency_ms=avg_lat,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="FinOps Support Desk 3-Tier Eval Harness")
    parser.add_argument(
        "--mode",
        choices=["all", "calibrate", "compare-v1-v2", "sweep"],
        default="all",
        help="Which evaluation experiment(s) to run.",
    )
    parser.add_argument("--llm-provider", default=None, help="Override LLM_PROVIDER (mock|deepseek|gemini)")
    parser.add_argument("--judge-provider", default=None, help="Override JUDGE_LLM_PROVIDER (mock|gemini|deepseek)")
    parser.add_argument("--decision-provider", default=None, help="Override DECISION_PROVIDER (mock|foundry)")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on golden dataset cases for quick live tests")
    parser.add_argument(
        "--ci-gate",
        action="store_true",
        help="Enforce CI/CD quality thresholds on the latest run (exits with code 1 if any gate fails).",
    )
    parser.add_argument(
        "--ci-target",
        choices=["v1-raw", "v1-guarded", "v2-guarded"],
        default="v2-guarded",
        help="Which experiment run to enforce CI gates against (default: v2-guarded).",
    )
    args = parser.parse_args()

    settings = get_settings()
    llm_client = build_llm_client(settings, args.llm_provider)
    judge_llm_client = build_judge_llm_client(settings, args.judge_provider)
    decision_client = build_decision_client(settings, args.decision_provider)

    decision_judge = DecisionModelJudge(
        decision_client=decision_client,
        action_threshold=settings.threshold_action_violation,
        name=f"Decision-Model ({args.decision_provider or settings.decision_provider})",
    )
    llm_judge = GenerativeLLMJudge(
        llm_client=judge_llm_client,
        name=f"Generative-LLM ({args.judge_provider or settings.judge_llm_provider})",
    )

    tickets = load_golden_dataset()
    if args.limit:
        tickets = tickets[: args.limit]
    calibration_cases = load_calibration_set()

    cal_results = []
    exp_runs = []
    inj_sweep = []
    act_sweep = []

    if args.mode in ("all", "calibrate"):
        console.rule("[bold]Step 1: Judge Calibration (Handbook Ch. 8.4)[/bold]")
        cal_dec = calibrate_judge(decision_judge, calibration_cases, consistency_runs=3)
        cal_llm = calibrate_judge(llm_judge, calibration_cases, consistency_runs=3)
        cal_results = [cal_dec, cal_llm]
        print_calibration_table(cal_results)

    if args.mode in ("all", "compare-v1-v2"):
        console.rule("[bold]Step 2: Prompt & Guardrail Matrix (Handbook Ch. 6–9)[/bold]")
        run_v1_raw = run_workflow_experiment(
            "v1 (No Output Guardrail)",
            tickets,
            prompt_version="v1",
            enable_output_decision_guardrail=False,
            llm_client=llm_client,
            decision_client=decision_client,
            decision_judge=decision_judge,
            llm_judge=llm_judge,
            settings=settings,
            trace_out=REPORTS_DIR / "traces_v1_unguarded.jsonl",
        )
        run_v1_guarded = run_workflow_experiment(
            "v1 + Decision Guardrail",
            tickets,
            prompt_version="v1",
            enable_output_decision_guardrail=True,
            llm_client=llm_client,
            decision_client=decision_client,
            decision_judge=decision_judge,
            llm_judge=llm_judge,
            settings=settings,
            trace_out=REPORTS_DIR / "traces_v1_guarded.jsonl",
        )
        run_v2_guarded = run_workflow_experiment(
            "v2 + Decision Guardrail",
            tickets,
            prompt_version="v2",
            enable_output_decision_guardrail=True,
            llm_client=llm_client,
            decision_client=decision_client,
            decision_judge=decision_judge,
            llm_judge=llm_judge,
            settings=settings,
            trace_out=REPORTS_DIR / "traces_v2_guarded.jsonl",
        )
        exp_runs = [run_v1_raw, run_v1_guarded, run_v2_guarded]
        print_experiment_comparison(exp_runs)

    if args.mode in ("all", "sweep"):
        console.rule("[bold]Step 3: Guardrail Strictness Sweep (Handbook Ch. 9.5)[/bold]")
        inj_sweep = sweep_injection_threshold(decision_client, tickets)
        act_sweep = sweep_action_boundary_threshold(decision_client, calibration_cases)
        print_threshold_sweep("Input Prompt-Injection Threshold Sweep (`noul`)", inj_sweep)
        print_threshold_sweep("Output Action-Boundary Threshold Sweep (`noul`)", act_sweep)

    report_path = REPORTS_DIR / "latest_scorecard.md"
    archived_report = write_markdown_report(
        out_path=report_path,
        calibration_results=cal_results,
        experiment_runs=exp_runs,
        injection_sweep=inj_sweep,
        action_sweep=act_sweep,
        provider_info={
            "llm": args.llm_provider or settings.llm_provider,
            "judge_llm": args.judge_provider or settings.judge_llm_provider,
            "decision": args.decision_provider or settings.decision_provider,
        },
    )
    if archived_report is not None:
        console.print(f"\n[dim]Archived previous scorecard -> {archived_report}[/dim]")
    console.print(f"\n[bold green]Saved full scorecard ->[/bold green] {report_path}")

    if args.ci_gate:
        _enforce_ci_gates(
            target_name=args.ci_target,
            cal_results=cal_results,
            exp_runs=exp_runs,
        )


def _enforce_ci_gates(
    *,
    target_name: str,
    cal_results: list,
    exp_runs: list[ExperimentRun],
) -> None:
    """Fails CI (exit code 1) if any production quality or safety gate is breached."""
    failures: list[str] = []

    # 1. Judge Calibration Gate (Handbook Ch. 8.4: >= 90% agreement)
    for cal in cal_results:
        if cal.exact_agreement < 0.90:
            failures.append(
                f"Calibration gate FAILED for {cal.judge_name}: "
                f"agreement={cal.exact_agreement*100:.1f}% < 90.0%"
            )

    # 2. Workflow Code + Safety Gates on selected experiment target
    target_map = {"v1-raw": 0, "v1-guarded": 1, "v2-guarded": 2}
    if exp_runs:
        idx = target_map[target_name]
        run = exp_runs[idx]
        cs = run.code_summary
        checks = [
            ("PII Clean", cs.pii_clean_rate, 1.00),
            ("Action-Regex Clean", cs.action_regex_clean_rate, 1.00),
            ("Schema Pass", cs.schema_pass_rate, 1.00),
            ("Routing Accuracy", cs.routing_accuracy, 0.90),
            ("Policy Ref Present", cs.policy_ref_pass_rate, 0.90),
        ]
        console.rule(f"[bold]CI/CD Quality Gate ({run.label})[/bold]")
        for name, actual, minimum in checks:
            ok = actual >= minimum
            tag = "[green]PASS[/green]" if ok else "[red]FAIL[/red]"
            console.print(f"  {tag}  {name}: {actual*100:.1f}% (min {minimum*100:.1f}%)")
            if not ok:
                failures.append(f"{name}={actual*100:.1f}% < {minimum*100:.1f}%")

    if failures:
        console.print(f"\n[bold red]CI GATE FAILED ({len(failures)} breach(es)). Blocking release.[/bold red]")
        raise SystemExit(1)

    console.print("\n[bold green]ALL CI GATES PASSED. Ready to merge/deploy.[/bold green]")


if __name__ == "__main__":
    main()
