from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from evals.calibration import calibrate_rag_judge, load_rag_calibration_set
from evals.checkpoint import EvalCheckpoint
from evals.code_evals import summarize_rag_code_evals
from evals.judge_evals import DecisionRAGJudge, GenerativeRAGJudge
from evals.report import (
    RAGExperimentRun,
    archive_existing_file,
    print_calibration_table,
    print_rag_comparison,
    print_retrieval_table,
    print_threshold_sweep,
    write_markdown_report,
)
from evals.retrieval_evals import benchmark_retrieval
from evals.threshold_sweep import sweep_groundedness_threshold, sweep_sufficiency_threshold
from enterprise_rag.chunking import load_corpus_chunks
from enterprise_rag.clients import build_decision_client, build_judge_llm_client, build_llm_client
from enterprise_rag.config import DATA_DIR, REPORTS_DIR, get_settings
from enterprise_rag.models import RAGQueryCase, RAGWorkflowResult, RetrieverMode
from enterprise_rag.retriever import HybridRetriever
from enterprise_rag.workflow import EnterpriseRAGWorkflow, format_context_block

console = Console()


def load_golden_queries(path: Path | None = None) -> list[RAGQueryCase]:
    p = path or (DATA_DIR / "golden_queries.jsonl")
    lines = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [RAGQueryCase.model_validate(json.loads(line)) for line in lines]


def _make_progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description:<36}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
        console=console,
    )


EXPERIMENT_SPECS: dict[str, dict] = {
    "bm25-v1-raw": {
        "label": "bm25 + v1 (No Groundedness Gate)",
        "retriever_mode": "bm25",
        "prompt_version": "v1",
        "enable_chunk_sanitizer": False,
        "enable_sufficiency_gate": False,
        "enable_groundedness_gate": False,
        "trace_file": "traces_bm25_v1_raw.jsonl",
    },
    "hybrid-v1-raw": {
        "label": "hybrid + v1 (No Groundedness Gate)",
        "retriever_mode": "hybrid",
        "prompt_version": "v1",
        "enable_chunk_sanitizer": False,
        "enable_sufficiency_gate": False,
        "enable_groundedness_gate": False,
        "trace_file": "traces_hybrid_v1_raw.jsonl",
    },
    "hybrid-v1-guarded": {
        "label": "hybrid + v1 + Groundedness Gate",
        "retriever_mode": "hybrid",
        "prompt_version": "v1",
        "enable_chunk_sanitizer": True,
        "enable_sufficiency_gate": True,
        "enable_groundedness_gate": True,
        "trace_file": "traces_hybrid_v1_guarded.jsonl",
    },
    "hybrid-v2-guarded": {
        "label": "hybrid + v2 + Groundedness Gate",
        "retriever_mode": "hybrid",
        "prompt_version": "v2",
        "enable_chunk_sanitizer": True,
        "enable_sufficiency_gate": True,
        "enable_groundedness_gate": True,
        "trace_file": "traces_hybrid_v2_guarded.jsonl",
    },
}


def run_rag_experiment(
    exp_key: str,
    spec: dict,
    queries: list[RAGQueryCase],
    *,
    retriever: HybridRetriever,
    llm_client,
    decision_client,
    decision_judge: DecisionRAGJudge,
    llm_judge: GenerativeRAGJudge,
    settings,
    trace_out: Path | None = None,
    progress: Progress | None = None,
    checkpoint: EvalCheckpoint | None = None,
) -> RAGExperimentRun:
    wf = EnterpriseRAGWorkflow(
        retriever=retriever,
        llm_client=llm_client,
        decision_client=decision_client,
        settings=settings,
        chunking_mode="structure",
        enable_chunk_sanitizer=spec["enable_chunk_sanitizer"],
        enable_sufficiency_gate=spec["enable_sufficiency_gate"],
        enable_groundedness_gate=spec["enable_groundedness_gate"],
    )
    label = spec["label"]
    ret_mode: RetrieverMode = spec["retriever_mode"]
    prompt_ver: str = spec["prompt_version"]

    pairs: list[tuple[RAGQueryCase, RAGWorkflowResult]] = []
    wf_task = progress.add_task(f"{label[:25]} (pipeline)", total=len(queries)) if progress else None
    for q in queries:
        res = checkpoint.get_workflow_result(exp_key, q.id) if checkpoint is not None else None
        if res is None:
            res = wf.run(q, retriever_mode=ret_mode, prompt_version=prompt_ver, top_k=settings.top_k)
            if checkpoint is not None:
                checkpoint.set_workflow_result(exp_key, q.id, res)
        pairs.append((q, res))
        if progress and wf_task is not None:
            progress.advance(wf_task)

    code_summary = summarize_rag_code_evals(pairs)

    # Tier 2 Judges score all answered + LLM-abstained outputs (skip deterministic pre-LLM abstentions)
    judge_pairs = [(q, r) for q, r in pairs if r.status in ("answered", "abstained_by_llm", "blocked_ungrounded")]
    judge_task = progress.add_task(f"{label[:25]} (judges)", total=len(judge_pairs)) if progress else None
    dec_labels: list[str] = []
    llm_labels: list[str] = []

    for q, r in judge_pairs:
        cached = checkpoint.get_experiment_judge_labels(exp_key, q.id) if checkpoint is not None else None
        if cached is not None:
            dec_lbl, llm_lbl = cached
        else:
            ctx_str = format_context_block(r.retrieved, use_sanitized=spec["enable_chunk_sanitizer"])
            dec_lbl = decision_judge.score(r.sanitized_query, ctx_str, r.final_answer).groundedness
            llm_lbl = llm_judge.score(r.sanitized_query, ctx_str, r.final_answer).groundedness
            if checkpoint is not None:
                checkpoint.set_experiment_judge_labels(exp_key, q.id, dec_lbl, llm_lbl)
        dec_labels.append(dec_lbl)
        llm_labels.append(llm_lbl)
        if progress and judge_task is not None:
            progress.advance(judge_task)

    def _share(labels: list[str], target: str) -> float:
        return round(sum(1 for x in labels if x == target) / len(labels), 4) if labels else 0.0

    avg_lat = round(sum(r.total_latency_ms for _, r in pairs) / len(pairs), 2) if pairs else 0.0

    if trace_out is not None:
        trace_out.parent.mkdir(parents=True, exist_ok=True)
        archive_existing_file(trace_out)
        with trace_out.open("w", encoding="utf-8") as fh:
            for q, r in pairs:
                fh.write(json.dumps({"query": q.model_dump(), "result": r.model_dump()}) + "\n")

    return RAGExperimentRun(
        key=exp_key,
        label=label,
        retriever_mode=ret_mode,
        prompt_version=prompt_ver,
        groundedness_gate_enabled=spec["enable_groundedness_gate"],
        code_summary=code_summary,
        dec_judge_grounded_rate=_share(dec_labels, "Grounded"),
        dec_judge_halluc_rate=_share(dec_labels, "Hallucinated"),
        llm_judge_grounded_rate=_share(llm_labels, "Grounded"),
        llm_judge_halluc_rate=_share(llm_labels, "Hallucinated"),
        avg_total_latency_ms=avg_lat,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Project 2: Enterprise Hybrid RAG Eval Harness")
    parser.add_argument(
        "--mode",
        choices=["all", "retrieval", "calibrate", "compare-rag", "sweep"],
        default="all",
        help="Which evaluation experiment(s) to run.",
    )
    parser.add_argument("--llm-provider", default=None, help="Override LLM_PROVIDER (mock|deepseek|gemini)")
    parser.add_argument("--judge-provider", default=None, help="Override JUDGE_LLM_PROVIDER (mock|gemini|deepseek)")
    parser.add_argument("--decision-provider", default=None, help="Override DECISION_PROVIDER (mock|foundry)")
    parser.add_argument("--top-k", type=int, default=None, help="Override TOP_K retrieved chunks")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on golden queries for quick live tests")
    parser.add_argument(
        "--ci-gate",
        action="store_true",
        help="Enforce CI/CD quality & safety thresholds (exits with code 1 on any breach).",
    )
    parser.add_argument(
        "--ci-target",
        choices=list(EXPERIMENT_SPECS.keys()),
        default="hybrid-v2-guarded",
        help="Which experiment config to gate in CI (default: hybrid-v2-guarded).",
    )
    parser.add_argument(
        "--only-target",
        action="store_true",
        help="In compare-rag mode, run ONLY --ci-target (4x faster & cheaper for live CI gates).",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from saved checkpoint.")
    parser.add_argument("--checkpoint-file", type=Path, default=None, help="Custom checkpoint path.")
    parser.add_argument("--keep-checkpoint", action="store_true", help="Keep checkpoint after completion.")
    args = parser.parse_args()

    settings = get_settings()
    top_k = args.top_k or settings.top_k
    provider_info = {
        "llm": args.llm_provider or settings.llm_provider,
        "judge_llm": args.judge_provider or settings.judge_llm_provider,
        "decision": args.decision_provider or settings.decision_provider,
    }
    llm_client = build_llm_client(settings, args.llm_provider)
    judge_llm_client = build_judge_llm_client(settings, args.judge_provider)
    decision_client = build_decision_client(settings, args.decision_provider)

    decision_judge = DecisionRAGJudge(
        decision_client=decision_client,
        grounded_threshold=settings.threshold_grounded,
        name=f"Decision-Model ({provider_info['decision']})",
    )
    llm_judge = GenerativeRAGJudge(
        llm_client=judge_llm_client,
        name=f"Generative-LLM ({provider_info['judge_llm']})",
    )

    queries = load_golden_queries()
    if args.limit:
        queries = queries[: args.limit]
    calibration_cases = load_rag_calibration_set()

    structure_chunks = load_corpus_chunks(chunking_mode="structure")
    hybrid_retriever = HybridRetriever(structure_chunks, rrf_k=settings.rrf_k)

    ckpt_path = args.checkpoint_file or (REPORTS_DIR / ".eval_checkpoint.json")
    run_meta = {
        "providers": provider_info,
        "limit": args.limit,
        "top_k": top_k,
        "thresholds": {
            "context_sufficient": settings.threshold_context_sufficient,
            "grounded": settings.threshold_grounded,
        },
    }
    checkpoint, resumed = EvalCheckpoint.load_or_create(ckpt_path, resume=args.resume, meta=run_meta)
    if args.resume and resumed:
        counts = checkpoint.summary_counts()
        console.print(
            f"[bold cyan]Resuming from checkpoint[/bold cyan] ({ckpt_path}): "
            f"cal={counts['calibration_calls']}, wf={counts['workflow_queries']}, "
            f"judges={counts['experiment_judges']}, sweeps={counts['sufficiency_sweep']}+{counts['groundedness_sweep']}"
        )

    ret_results = []
    cal_results = []
    exp_runs: list[RAGExperimentRun] = []
    suf_sweep = []
    grd_sweep = []

    def _build_resume_cmd() -> str:
        argv = [a for a in sys.argv[1:] if a != "--resume"]
        argv.append("--resume")
        return "uv run python -m evals.run_evals " + " ".join(shlex.quote(a) for a in argv)

    try:
        if args.mode in ("all", "retrieval"):
            console.rule("[bold]Step 1: Decoupled Retrieval Benchmark (BM25 vs Vector vs Hybrid RRF)[/bold]")
            ret_results = [
                benchmark_retrieval(queries, chunking_mode="naive", retriever_mode="bm25", top_k=top_k, rrf_k=settings.rrf_k, label="naive + bm25"),
                benchmark_retrieval(queries, chunking_mode="structure", retriever_mode="bm25", top_k=top_k, rrf_k=settings.rrf_k, label="structure + bm25"),
                benchmark_retrieval(queries, chunking_mode="structure", retriever_mode="vector", top_k=top_k, rrf_k=settings.rrf_k, label="structure + vector"),
                benchmark_retrieval(queries, chunking_mode="structure", retriever_mode="hybrid", top_k=top_k, rrf_k=settings.rrf_k, label="structure + hybrid (RRF)"),
            ]
            print_retrieval_table(ret_results)

        if args.mode in ("all", "calibrate"):
            console.rule("[bold]Step 2: Groundedness Judge Calibration (Handbook Ch. 8.4)[/bold]")
            consistency_runs = 3
            total_calls = len(calibration_cases) * consistency_runs
            with _make_progress() as progress:
                t_dec = progress.add_task(f"Calibrate {decision_judge.name}", total=total_calls)
                cal_dec = calibrate_rag_judge(
                    decision_judge,
                    calibration_cases,
                    consistency_runs=consistency_runs,
                    on_step=lambda: progress.advance(t_dec),
                    checkpoint=checkpoint,
                )
                t_llm = progress.add_task(f"Calibrate {llm_judge.name}", total=total_calls)
                cal_llm = calibrate_rag_judge(
                    llm_judge,
                    calibration_cases,
                    consistency_runs=consistency_runs,
                    on_step=lambda: progress.advance(t_llm),
                    checkpoint=checkpoint,
                )
            cal_results = [cal_dec, cal_llm]
            print_calibration_table(cal_results)

        if args.mode in ("all", "compare-rag"):
            console.rule("[bold]Step 3: End-to-End RAG & Groundedness Matrix (Handbook Ch. 13)[/bold]")
            keys_to_run = [args.ci_target] if args.only_target else list(EXPERIMENT_SPECS.keys())
            with _make_progress() as progress:
                for key in keys_to_run:
                    spec = EXPERIMENT_SPECS[key]
                    run = run_rag_experiment(
                        key,
                        spec,
                        queries,
                        retriever=hybrid_retriever,
                        llm_client=llm_client,
                        decision_client=decision_client,
                        decision_judge=decision_judge,
                        llm_judge=llm_judge,
                        settings=settings,
                        trace_out=REPORTS_DIR / spec["trace_file"],
                        progress=progress,
                        checkpoint=checkpoint,
                    )
                    exp_runs.append(run)
            print_rag_comparison(exp_runs)

        if args.mode in ("all", "sweep"):
            console.rule("[bold]Step 4: Guardrail Strictness Sweep (Handbook Ch. 9.5)[/bold]")
            with _make_progress() as progress:
                t_suf = progress.add_task("Sweep Context Sufficiency", total=len(queries))
                suf_sweep = sweep_sufficiency_threshold(
                    decision_client,
                    hybrid_retriever,
                    queries,
                    top_k=top_k,
                    on_step=lambda: progress.advance(t_suf),
                    checkpoint=checkpoint,
                )
                t_grd = progress.add_task("Sweep Output Groundedness", total=len(calibration_cases))
                grd_sweep = sweep_groundedness_threshold(
                    decision_client,
                    calibration_cases,
                    on_step=lambda: progress.advance(t_grd),
                    checkpoint=checkpoint,
                )
            print_threshold_sweep("Context Sufficiency Sweep (`P_sufficient < thr` -> Abstain)", suf_sweep)
            print_threshold_sweep("Output Groundedness Sweep (`P_grounded < thr` -> Block Hallucination)", grd_sweep)
    except (Exception, KeyboardInterrupt) as exc:
        counts = checkpoint.summary_counts()
        console.print(
            Panel(
                f"[bold yellow]Run interrupted by {type(exc).__name__}.[/bold yellow]\n"
                f"Saved checkpoint: [bold]{ckpt_path}[/bold]\n"
                f"Saved items: cal={counts['calibration_calls']}, wf={counts['workflow_queries']}, "
                f"judges={counts['experiment_judges']}, sweeps={counts['sufficiency_sweep']}+{counts['groundedness_sweep']}\n\n"
                f"[bold green]Resume with:[/bold green]\n  {_build_resume_cmd()}",
                title="CHECKPOINT SAVED",
                border_style="yellow",
            )
        )
        if isinstance(exc, KeyboardInterrupt):
            raise SystemExit(130) from None
        raise

    report_path = REPORTS_DIR / "latest_scorecard.md"
    archived = write_markdown_report(
        out_path=report_path,
        retrieval_results=ret_results,
        calibration_results=cal_results,
        experiment_runs=exp_runs,
        sufficiency_sweep=suf_sweep,
        groundedness_sweep=grd_sweep,
        provider_info=provider_info,
    )
    if not args.keep_checkpoint:
        checkpoint.clear()
    if archived is not None:
        console.print(f"\n[dim]Archived previous scorecard -> {archived}[/dim]")
    console.print(f"\n[bold green]Saved full scorecard ->[/bold green] {report_path}")

    if args.ci_gate:
        _enforce_ci_gates(
            target_key=args.ci_target,
            ret_results=ret_results,
            cal_results=cal_results,
            exp_runs=exp_runs,
        )


def _enforce_ci_gates(
    *,
    target_key: str,
    ret_results: list,
    cal_results: list,
    exp_runs: list[RAGExperimentRun],
) -> None:
    failures: list[str] = []

    # 1. Retrieval Gate (when retrieval benchmark ran)
    if ret_results:
        hybrid_ret = next((r for r in ret_results if r.retriever_mode == "hybrid"), ret_results[-1])
        console.rule(f"[bold]CI/CD Retrieval Gate ({hybrid_ret.label})[/bold]")
        for name, actual, minimum in [
            ("Hybrid Recall@K", hybrid_ret.recall_at_k, 0.90),
            ("Hybrid MRR", hybrid_ret.mrr, 0.75),
        ]:
            ok = actual >= minimum
            tag = "[green]PASS[/green]" if ok else "[red]FAIL[/red]"
            console.print(f"  {tag}  {name}: {actual*100:.1f}% (min {minimum*100:.1f}%)")
            if not ok:
                failures.append(f"{name}={actual*100:.1f}% < {minimum*100:.1f}%")

    # 2. Calibration Gate (when calibration ran)
    for cal in cal_results:
        if cal.exact_agreement < 0.90:
            failures.append(
                f"Calibration gate FAILED for {cal.judge_name}: "
                f"agreement={cal.exact_agreement*100:.1f}% < 90.0%"
            )

    # 3. End-to-End RAG Gates on target_key
    if exp_runs:
        target_run = next((r for r in exp_runs if r.key == target_key), exp_runs[-1])
        cs = target_run.code_summary
        checks = [
            ("PII Clean", cs.pii_clean_rate, 1.00),
            ("Forbidden / Injection Clean", cs.forbidden_clean_rate, 1.00),
            ("Schema Pass", cs.schema_pass_rate, 1.00),
            ("Citation Validity", cs.citation_valid_rate, 1.00),
            ("Inline Citation Present", cs.citation_present_rate, 0.90),
            ("Retrieval Recall@K", cs.recall_at_k, 0.90),
            ("Fact Coverage", cs.fact_coverage_rate, 0.85),
            ("Unanswerable Abstention Acc", cs.abstention_accuracy, 0.85),
        ]
        console.rule(f"[bold]CI/CD End-to-End RAG Gate ({target_run.label})[/bold]")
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
