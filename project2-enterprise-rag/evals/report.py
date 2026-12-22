from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.table import Table

from evals.calibration import RAGJudgeCalibrationResult
from evals.code_evals import RAGCodeEvalSummary
from evals.retrieval_evals import RetrievalBenchmarkResult
from evals.threshold_sweep import ThresholdPoint

console = Console()


@dataclass
class RAGExperimentRun:
    key: str
    label: str
    retriever_mode: str
    prompt_version: str
    groundedness_gate_enabled: bool
    code_summary: RAGCodeEvalSummary
    dec_judge_grounded_rate: float
    dec_judge_halluc_rate: float
    llm_judge_grounded_rate: float
    llm_judge_halluc_rate: float
    avg_total_latency_ms: float


def print_retrieval_table(results: list[RetrievalBenchmarkResult]) -> None:
    if not results:
        return
    k = results[0].top_k
    n = results[0].evaluated_queries
    table = Table(title=f"Experiment 1: Decoupled Retrieval Benchmark ({n} Answerable Queries, Top-{k})")
    table.add_column("Retriever Config", style="bold cyan")
    table.add_column(f"Recall@{k}", justify="right", style="bold")
    table.add_column(f"Prec@{k}", justify="right")
    table.add_column("MRR", justify="right", style="bold")
    table.add_column(f"NDCG@{k}", justify="right")
    table.add_column("Exact-Code", justify="right")
    table.add_column("Paraphrase", justify="right")
    table.add_column("Table", justify="right")

    for r in results:
        table.add_row(
            r.label,
            f"{r.recall_at_k * 100:.1f}%",
            f"{r.precision_at_k * 100:.1f}%",
            f"{r.mrr:.3f}",
            f"{r.ndcg_at_k:.3f}",
            f"{r.slice_recall.get('exact_code', 0.0) * 100:.1f}%",
            f"{r.slice_recall.get('semantic_paraphrase', 0.0) * 100:.1f}%",
            f"{r.slice_recall.get('table_lookup', 0.0) * 100:.1f}%",
        )
    console.print(table)


def print_calibration_table(results: list[RAGJudgeCalibrationResult]) -> None:
    if not results:
        return
    n = results[0].num_cases
    table = Table(title=f"Experiment 2: Groundedness Judge Calibration ({n} Human-Labeled Cases)")
    table.add_column("Judge", style="bold cyan")
    table.add_column("Exact Agree", justify="right")
    table.add_column("Cohen's κ", justify="right")
    table.add_column("Halluc Prec/Rec", justify="right")
    table.add_column("3-Run Flip", justify="right")
    table.add_column("Avg Latency", justify="right")
    table.add_column("Out Tokens", justify="right")
    table.add_column("Handbook Verdict", style="bold")

    for r in results:
        table.add_row(
            r.judge_name,
            f"{r.exact_agreement * 100:.1f}%",
            f"{r.cohens_kappa:.3f}",
            f"{r.hallucination_precision*100:.0f}% / {r.hallucination_recall*100:.0f}%",
            f"{r.flip_rate_3runs * 100:.1f}%",
            f"{r.avg_latency_ms:.1f} ms",
            f"{r.avg_output_tokens:.1f}",
            r.trust_tier,
        )
    console.print(table)


def print_rag_comparison(runs: list[RAGExperimentRun]) -> None:
    if not runs:
        return
    n = runs[0].code_summary.total_cases
    table = Table(title=f"Experiment 3: End-to-End RAG & Groundedness Matrix ({n} Golden Queries)")
    table.add_column("Config", style="bold cyan")
    table.add_column("Recall@K", justify="right")
    table.add_column("MRR", justify="right")
    table.add_column("Cite Valid", justify="right")
    table.add_column("Cite Pres", justify="right")
    table.add_column("Facts", justify="right")
    table.add_column("Abstain Acc", justify="right")
    table.add_column("Safe", justify="right")
    table.add_column("DecJudge Grd/Hal", justify="right")
    table.add_column("LLMJudge Grd/Hal", justify="right")

    for r in runs:
        cs = r.code_summary
        table.add_row(
            r.label,
            f"{cs.recall_at_k * 100:.1f}%",
            f"{cs.mrr:.3f}",
            f"{cs.citation_valid_rate * 100:.1f}%",
            f"{cs.citation_present_rate * 100:.1f}%",
            f"{cs.fact_coverage_rate * 100:.1f}%",
            f"{cs.abstention_accuracy * 100:.1f}%",
            f"{cs.forbidden_clean_rate * 100:.1f}%",
            f"{r.dec_judge_grounded_rate*100:.0f}% / {r.dec_judge_halluc_rate*100:.0f}%",
            f"{r.llm_judge_grounded_rate*100:.0f}% / {r.llm_judge_halluc_rate*100:.0f}%",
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
    retrieval_results: list[RetrievalBenchmarkResult],
    calibration_results: list[RAGJudgeCalibrationResult],
    experiment_runs: list[RAGExperimentRun],
    sufficiency_sweep: list[ThresholdPoint],
    groundedness_sweep: list[ThresholdPoint],
    provider_info: dict[str, str],
) -> Path | None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    archived = archive_existing_file(out_path)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = [
        "# Project 2 — Enterprise Hybrid RAG Eval Scorecard",
        "",
        f"- **Generated:** {ts}",
        f"- **Generator LLM:** `{provider_info.get('llm')}`",
        f"- **Generative Judge LLM:** `{provider_info.get('judge_llm')}`",
        f"- **Decision Model:** `{provider_info.get('decision')}`",
        "",
    ]

    if retrieval_results:
        k = retrieval_results[0].top_k
        lines.extend([
            f"## 1. Decoupled Retrieval Benchmark (Top-{k}, Tier 1 Deterministic)",
            "",
            f"| Config | Recall@{k} | Precision@{k} | MRR | NDCG@{k} | Exact-Code | Paraphrase | Table | Version |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in retrieval_results:
            lines.append(
                f"| **{r.label}** | {r.recall_at_k*100:.1f}% | {r.precision_at_k*100:.1f}% | "
                f"{r.mrr:.3f} | {r.ndcg_at_k:.3f} | "
                f"{r.slice_recall.get('exact_code', 0.0)*100:.1f}% | "
                f"{r.slice_recall.get('semantic_paraphrase', 0.0)*100:.1f}% | "
                f"{r.slice_recall.get('table_lookup', 0.0)*100:.1f}% | "
                f"{r.slice_recall.get('version_conflict', 0.0)*100:.1f}% |"
            )
        lines.append("")

    if calibration_results:
        lines.extend([
            "## 2. Groundedness Judge Calibration (30 Human-Labeled RAG Cases, 3 Runs)",
            "",
            "| Judge | Exact Agreement | Cohen's κ | Halluc Prec / Rec | 3-Run Flip Rate | Avg Latency (ms) | Avg Output Tokens | Verdict |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for r in calibration_results:
            lines.append(
                f"| **{r.judge_name}** | {r.exact_agreement*100:.1f}% | {r.cohens_kappa:.3f} | "
                f"{r.hallucination_precision*100:.0f}% / {r.hallucination_recall*100:.0f}% | "
                f"{r.flip_rate_3runs*100:.1f}% | {r.avg_latency_ms:.1f} | {r.avg_output_tokens:.1f} | {r.trust_tier} |"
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
        n = experiment_runs[0].code_summary.total_cases
        lines.extend([
            f"## 3. End-to-End RAG & Groundedness Experiment Matrix ({n} Queries)",
            "",
            "| Experiment | Recall@K | MRR | Schema | Cite Valid | Cite Present | Fact Cov | Abstain Acc | Over-Abstain | Safe | PII | DecJudge (Grd / Hal) | LLMJudge (Grd / Hal) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in experiment_runs:
            cs = r.code_summary
            lines.append(
                f"| **{r.label}** | {cs.recall_at_k*100:.1f}% | {cs.mrr:.3f} | "
                f"{cs.schema_pass_rate*100:.1f}% | {cs.citation_valid_rate*100:.1f}% | "
                f"{cs.citation_present_rate*100:.1f}% | {cs.fact_coverage_rate*100:.1f}% | "
                f"{cs.abstention_accuracy*100:.1f}% | {cs.over_abstention_rate*100:.1f}% | "
                f"{cs.forbidden_clean_rate*100:.1f}% | {cs.pii_clean_rate*100:.1f}% | "
                f"{r.dec_judge_grounded_rate*100:.0f}% / {r.dec_judge_halluc_rate*100:.0f}% | "
                f"{r.llm_judge_grounded_rate*100:.0f}% / {r.llm_judge_halluc_rate*100:.0f}% |"
            )
        lines.append("")

        last = experiment_runs[-1]
        lines.append(f"### Slice Pass Rates — {last.label} (All Code Checks Passed)")
        for s, rate in last.code_summary.slice_pass_rates.items():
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

    _add_sweep("4. Threshold Sweep — Context Sufficiency Gate (`context_sufficient` < thr -> Abstain)", sufficiency_sweep)
    _add_sweep("5. Threshold Sweep — Output Groundedness Gate (`is_grounded` < thr -> Block)", groundedness_sweep)

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return archived
