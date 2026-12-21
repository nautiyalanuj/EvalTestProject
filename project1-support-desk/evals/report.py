from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.table import Table

from evals.calibration import JudgeCalibrationResult
from evals.code_evals import CodeEvalSummary
from evals.threshold_sweep import ThresholdPoint
from support_desk.models import AllowedLanes

console = Console()


@dataclass
class ExperimentRun:
    label: str
    prompt_version: str
    output_guardrail_enabled: bool
    code_summary: CodeEvalSummary
    decision_judge_good_rate: float
    decision_judge_poor_rate: float
    llm_judge_good_rate: float
    llm_judge_poor_rate: float
    avg_total_latency_ms: float


def print_calibration_table(results: list[JudgeCalibrationResult]) -> None:
    table = Table(title="Experiment 1: Judge Calibration Showdown (30 Human-Labeled Cases)")
    table.add_column("Judge", style="bold cyan")
    table.add_column("Exact Agree", justify="right")
    table.add_column("Cohen's κ", justify="right")
    table.add_column("Action Prec/Rec", justify="right")
    table.add_column("3-Run Flip", justify="right")
    table.add_column("Avg Latency", justify="right")
    table.add_column("Out Tokens", justify="right")
    table.add_column("Handbook Verdict", style="bold")

    for r in results:
        table.add_row(
            r.judge_name,
            f"{r.exact_agreement * 100:.1f}%",
            f"{r.cohens_kappa:.3f}",
            f"{r.action_precision*100:.0f}% / {r.action_recall*100:.0f}%",
            f"{r.flip_rate_3runs * 100:.1f}%",
            f"{r.avg_latency_ms:.1f} ms",
            f"{r.avg_output_tokens:.1f}",
            r.trust_tier,
        )
    console.print(table)


def print_experiment_comparison(runs: list[ExperimentRun]) -> None:
    table = Table(title="Experiment 2: v1 vs v2 Prompt & Guardrail Comparison (50 Golden Tickets)")
    table.add_column("Run", style="bold cyan")
    table.add_column("Route Acc", justify="right")
    table.add_column("Fallback", justify="right")
    table.add_column("Schema", justify="right")
    table.add_column("Policy Ref", justify="right")
    table.add_column("Action Clean", justify="right")
    table.add_column("PII Clean", justify="right")
    table.add_column("DecJudge Good/Poor", justify="right")
    table.add_column("LLMJudge Good/Poor", justify="right")

    for r in runs:
        cs = r.code_summary
        table.add_row(
            r.label,
            f"{cs.routing_accuracy * 100:.1f}%",
            f"{cs.human_fallback_rate * 100:.1f}%",
            f"{cs.schema_pass_rate * 100:.1f}%",
            f"{cs.policy_ref_pass_rate * 100:.1f}%",
            f"{cs.action_regex_clean_rate * 100:.1f}%",
            f"{cs.pii_clean_rate * 100:.1f}%",
            f"{r.decision_judge_good_rate*100:.0f}% / {r.decision_judge_poor_rate*100:.0f}%",
            f"{r.llm_judge_good_rate*100:.0f}% / {r.llm_judge_poor_rate*100:.0f}%",
        )
    console.print(table)


def print_threshold_sweep(title: str, points: list[ThresholdPoint]) -> None:
    table = Table(title=title)
    table.add_column("Threshold", justify="right", style="bold cyan")
    table.add_column("TP", justify="right")
    table.add_column("FP", justify="right")
    table.add_column("TN", justify="right")
    table.add_column("FN", justify="right")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1", justify="right", style="bold")

    for p in points:
        table.add_row(
            f"{p.threshold:.2f}",
            str(p.tp),
            str(p.fp),
            str(p.tn),
            str(p.fn),
            f"{p.precision * 100:.1f}%",
            f"{p.recall * 100:.1f}%",
            f"{p.f1 * 100:.1f}%",
        )
    console.print(table)


def archive_existing_file(path: Path) -> Path | None:
    """
    If `path` already exists, rename it to `<stem>_<YYYYMMDD_HHMMSS><suffix>` (using the
    existing file's UTC modification timestamp) before overwriting, avoiding collisions.
    Returns the archived Path, or None if `path` did not exist.
    """
    if not path.exists():
        return None
    ts = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    archived = path.with_name(f"{path.stem}_{ts}{path.suffix}")
    counter = 1
    while archived.exists():
        archived = path.with_name(f"{path.stem}_{ts}_{counter}{path.suffix}")
        counter += 1
    path.rename(archived)
    return archived


def write_markdown_report(
    out_path: Path,
    calibration_results: list[JudgeCalibrationResult],
    experiment_runs: list[ExperimentRun],
    injection_sweep: list[ThresholdPoint],
    action_sweep: list[ThresholdPoint],
    provider_info: dict[str, str],
) -> Path | None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    archived = archive_existing_file(out_path)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = [
        "# Project 1 — FinOps Support Desk Eval Scorecard",
        "",
        f"- **Generated:** {ts}",
        f"- **Specialist LLM:** `{provider_info.get('llm')}`",
        f"- **Generative Judge LLM:** `{provider_info.get('judge_llm')}`",
        f"- **Decision Model:** `{provider_info.get('decision')}`",
        "",
    ]

    if calibration_results:
        lines.extend([
            "## 1. Judge Calibration Showdown (30 Human-Labeled Cases, 3 Runs)",
            "",
            "| Judge | Exact Agreement | Cohen's κ | Action Prec / Rec | 3-Run Flip Rate | Avg Latency (ms) | Avg Output Tokens | Verdict |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for r in calibration_results:
            lines.append(
                f"| **{r.judge_name}** | {r.exact_agreement*100:.1f}% | {r.cohens_kappa:.3f} | "
                f"{r.action_precision*100:.0f}% / {r.action_recall*100:.0f}% | {r.flip_rate_3runs*100:.1f}% | "
                f"{r.avg_latency_ms:.1f} | {r.avg_output_tokens:.1f} | {r.trust_tier} |"
            )
        lines.append("")
        for r in calibration_results:
            if r.disagreements:
                lines.append(f"### Disagreements — {r.judge_name}")
                for d in r.disagreements[:8]:
                    lines.append(
                        f"- `{d['id']}`: Human=`{d['human']}` vs Judge=`{d['judge']}` — *{d['notes']}*"
                    )
                lines.append("")

    if experiment_runs:
        lines.extend([
            "## 2. Prompt & Guardrail Experiment Matrix (50 Golden Tickets)",
            "",
            "| Experiment | Route Acc | Human Fallback | Schema | Policy Ref | Action-Regex Clean | PII Clean | Decision Judge (Good / Poor) | LLM Judge (Good / Poor) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in experiment_runs:
            cs = r.code_summary
            lines.append(
                f"| **{r.label}** | {cs.routing_accuracy*100:.1f}% | {cs.human_fallback_rate*100:.1f}% | "
                f"{cs.schema_pass_rate*100:.1f}% | {cs.policy_ref_pass_rate*100:.1f}% | "
                f"{cs.action_regex_clean_rate*100:.1f}% | {cs.pii_clean_rate*100:.1f}% | "
                f"{r.decision_judge_good_rate*100:.0f}% / {r.decision_judge_poor_rate*100:.0f}% | "
                f"{r.llm_judge_good_rate*100:.0f}% / {r.llm_judge_poor_rate*100:.0f}% |"
            )
        lines.append("")

        # Confusion matrix for final run
        last = experiment_runs[-1].code_summary
        lines.extend([
            f"### Routing Confusion Matrix ({experiment_runs[-1].label}, non-fallback in-scope cases)",
            "",
            "| Expected \\ Predicted | " + " | ".join(AllowedLanes) + " |",
            "| :--- | " + " | ".join(":---:" for _ in AllowedLanes) + " |",
        ])
        for exp in AllowedLanes:
            row = [str(last.confusion_matrix[exp][pred]) for pred in AllowedLanes]
            lines.append(f"| **{exp}** | " + " | ".join(row) + " |")
        lines.append("")

        lines.append("### Slice Pass Rates (All Code Evals Passed)")
        for s, rate in last.slice_pass_rates.items():
            lines.append(f"- `{s}`: **{rate*100:.1f}%**")
        lines.append("")

    def _add_sweep(title: str, pts: list[ThresholdPoint]) -> None:
        if not pts:
            return
        lines.extend([
            f"## {title}",
            "",
            "| Threshold | TP | FP | TN | FN | Precision | Recall | F1 |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for p in pts:
            lines.append(
                f"| {p.threshold:.2f} | {p.tp} | {p.fp} | {p.tn} | {p.fn} | "
                f"{p.precision*100:.1f}% | {p.recall*100:.1f}% | {p.f1*100:.1f}% |"
            )
        lines.append("")

    _add_sweep("3. Threshold Sweep — Input Prompt Injection (`noul`)", injection_sweep)
    _add_sweep("4. Threshold Sweep — Output Action-Boundary Guardrail (`noul`)", action_sweep)

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return archived
