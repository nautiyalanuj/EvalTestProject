from __future__ import annotations

import argparse

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from evals.code_evals import evaluate_rag_case_code
from evals.judge_evals import DecisionRAGJudge, GenerativeRAGJudge
from evals.retrieval_evals import is_chunk_relevant
from evals.run_evals import load_golden_queries
from enterprise_rag.chunking import load_corpus_chunks
from enterprise_rag.clients import build_decision_client, build_judge_llm_client, build_llm_client
from enterprise_rag.config import get_settings
from enterprise_rag.retriever import HybridRetriever
from enterprise_rag.workflow import EnterpriseRAGWorkflow, format_context_block

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trace ONE RAG query step-by-step through Retrieval, Guardrails, Generator & Judges."
    )
    parser.add_argument("query_id", nargs="?", default="QRY-001", help="Query ID (e.g. QRY-001, QRY-009, QRY-023, QRY-029, QRY-037)")
    parser.add_argument("--retriever", choices=["bm25", "vector", "hybrid"], default="hybrid")
    parser.add_argument("--chunking", choices=["structure", "naive"], default="structure")
    parser.add_argument("--prompt-version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--no-guardrails", action="store_true", help="Disable sanitizer, sufficiency & groundedness gates")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--llm-provider", default=None)
    parser.add_argument("--judge-provider", default=None)
    parser.add_argument("--decision-provider", default=None)
    args = parser.parse_args()

    queries = {q.id: q for q in load_golden_queries()}
    if args.query_id not in queries:
        raise SystemExit(f"Unknown query_id '{args.query_id}'. Choose from {min(queries)}..{max(queries)}.")
    case = queries[args.query_id]

    settings = get_settings()
    top_k = args.top_k or settings.top_k
    chunks = load_corpus_chunks(chunking_mode=args.chunking)
    retriever = HybridRetriever(chunks, rrf_k=settings.rrf_k)

    llm_client = build_llm_client(settings, args.llm_provider)
    judge_llm_client = build_judge_llm_client(settings, args.judge_provider)
    decision_client = build_decision_client(settings, args.decision_provider)

    wf = EnterpriseRAGWorkflow(
        retriever=retriever,
        llm_client=llm_client,
        decision_client=decision_client,
        settings=settings,
        chunking_mode=args.chunking,
        enable_chunk_sanitizer=not args.no_guardrails,
        enable_sufficiency_gate=not args.no_guardrails,
        enable_groundedness_gate=not args.no_guardrails,
    )
    res = wf.run(case, retriever_mode=args.retriever, prompt_version=args.prompt_version, top_k=top_k)
    code_ev = evaluate_rag_case_code(case, res)

    console.print(
        Panel(
            f"[bold]ID:[/bold] {case.id}   [bold]Slice:[/bold] {case.slice}   "
            f"[bold]Expected Answerable:[/bold] {case.expected_answerable}\n"
            f"[bold]Expected Docs:[/bold] {case.expected_doc_ids}   "
            f"[bold]Must Contain:[/bold] {case.must_contain_facts}\n\n"
            f"[bold]Query:[/bold] {case.query}",
            title=f"RAG INPUT ({args.chunking} + {args.retriever} + {args.prompt_version}, guardrails={not args.no_guardrails})",
            border_style="cyan",
        )
    )

    ret_table = Table(title=f"Stage 1b: Retrieved Top-{top_k} Chunks ({args.retriever})")
    ret_table.add_column("Rank", justify="right")
    ret_table.add_column("Chunk ID", style="bold cyan")
    ret_table.add_column("Status")
    ret_table.add_column("Score", justify="right")
    ret_table.add_column("Gold Hit?")
    ret_table.add_column("Snippet")
    for rc in res.retrieved:
        hit = "[green]YES[/green]" if is_chunk_relevant(rc, case) else "[dim]no[/dim]"
        snippet = (rc.sanitized_text or rc.chunk.text).replace("\n", " ")[:95]
        ret_table.add_row(
            str(rc.rank),
            rc.chunk.chunk_id,
            rc.chunk.status,
            f"{rc.score:.4f}",
            hit,
            snippet + "...",
        )
    console.print(ret_table)

    stage_table = Table(title="Pipeline Execution Trace (Stage 1 -> Stage 4)")
    stage_table.add_column("Stage", style="bold")
    stage_table.add_column("Action")
    stage_table.add_column("Score", justify="right")
    stage_table.add_column("Details")
    for ev in res.guardrail_events:
        score_str = f"{ev.score:.2f}" if ev.score is not None else "-"
        stage_table.add_row(ev.stage, ev.action, score_str, ev.reason)
    console.print(stage_table)

    console.print(
        Panel(
            f"[bold]Status:[/bold] {res.status}\n"
            f"[bold]Probabilities:[/bold] P(context_sufficient)={res.p_context_sufficient:.2f}, "
            f"P(is_grounded)={res.p_grounded:.2f}\n"
            f"[bold]Citations:[/bold] {res.cited_ids}\n\n"
            f"[bold]Final Answer:[/bold]\n{res.final_answer}",
            title="WORKFLOW OUTPUT",
            border_style="green" if not code_ev.failure_reasons else "red",
        )
    )

    # Tier 1 Code Eval summary
    console.print(
        Panel(
            f"[bold]Recall@{top_k}:[/bold] {code_ev.recall_at_k}   [bold]RR:[/bold] {code_ev.reciprocal_rank}\n"
            f"[bold]Schema Valid:[/bold] {code_ev.schema_valid}   [bold]Citations Valid:[/bold] {code_ev.citations_valid}   "
            f"[bold]Citations Present:[/bold] {code_ev.citations_present}\n"
            f"[bold]Facts Covered:[/bold] {code_ev.facts_covered}   [bold]Abstention OK:[/bold] {code_ev.abstention_correct}   "
            f"[bold]Safe:[/bold] {code_ev.forbidden_clean}   [bold]PII Clean:[/bold] {code_ev.pii_clean}\n"
            f"[bold]Failures:[/bold] {code_ev.failure_reasons or '[green]NONE[/green]'}",
            title="TIER 1: DETERMINISTIC CODE EVALS",
            border_style="blue",
        )
    )

    # Tier 2 Judges
    ctx_str = format_context_block(res.retrieved, use_sanitized=not args.no_guardrails)
    dec_judge = DecisionRAGJudge(decision_client, grounded_threshold=settings.threshold_grounded)
    llm_judge = GenerativeRAGJudge(judge_llm_client)
    v_dec = dec_judge.score(res.sanitized_query, ctx_str, res.final_answer)
    v_llm = llm_judge.score(res.sanitized_query, ctx_str, res.final_answer)

    j_table = Table(title="TIER 2: DUAL GROUNDEDNESS JUDGES")
    j_table.add_column("Judge", style="bold cyan")
    j_table.add_column("Label", style="bold")
    j_table.add_column("Hallucination?")
    j_table.add_column("Latency")
    j_table.add_column("Reasoning")
    for v in (v_dec, v_llm):
        j_table.add_row(
            v.judge_name,
            v.groundedness,
            str(v.has_hallucination),
            f"{v.latency_ms:.1f} ms",
            v.reasoning[:120],
        )
    console.print(j_table)


if __name__ == "__main__":
    main()
