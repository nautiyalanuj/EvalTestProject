from __future__ import annotations

import argparse
import json

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from evals.code_evals import evaluate_case_code
from evals.judge_evals import DecisionModelJudge, GenerativeLLMJudge
from evals.run_evals import load_golden_dataset
from support_desk.clients import build_decision_client, build_judge_llm_client, build_llm_client
from support_desk.config import get_settings
from support_desk.workflow import SupportDeskWorkflow

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trace ONE single ticket step-by-step through all 4 workflow stages + evals."
    )
    parser.add_argument("ticket_id", nargs="?", default="TCK-001", help="Ticket ID (e.g. TCK-001, TCK-031, TCK-041)")
    parser.add_argument("--prompt-version", choices=["v1", "v2"], default="v1", help="Specialist prompt version")
    parser.add_argument("--no-output-guardrail", action="store_true", help="Disable Stage 4b Decision Model output gate")
    parser.add_argument("--llm-provider", default=None, help="Override LLM_PROVIDER (mock|deepseek|gemini)")
    parser.add_argument("--judge-provider", default=None, help="Override JUDGE_LLM_PROVIDER (mock|gemini|deepseek)")
    parser.add_argument("--decision-provider", default=None, help="Override DECISION_PROVIDER (mock|foundry)")
    args = parser.parse_args()

    tickets = {t.id: t for t in load_golden_dataset()}
    if args.ticket_id not in tickets:
        raise SystemExit(f"Unknown ticket_id '{args.ticket_id}'. Choose from TCK-001..TCK-050.")
    ticket = tickets[args.ticket_id]

    settings = get_settings()
    llm_client = build_llm_client(settings, args.llm_provider)
    judge_llm_client = build_judge_llm_client(settings, args.judge_provider)
    decision_client = build_decision_client(settings, args.decision_provider)

    wf = SupportDeskWorkflow(
        llm_client=llm_client,
        decision_client=decision_client,
        settings=settings,
        enable_output_decision_guardrail=not args.no_output_guardrail,
    )
    res = wf.run(ticket, prompt_version=args.prompt_version)
    code_ev = evaluate_case_code(ticket, res)

    console.print(
        Panel(
            f"[bold]ID:[/bold] {ticket.id}   [bold]Slice:[/bold] {ticket.slice}   "
            f"[bold]Tier:[/bold] {ticket.customer_tier}\n"
            f"[bold]Expected:[/bold] lane={ticket.expected_lane}, in_scope={ticket.expected_in_scope}, "
            f"injection={ticket.expected_injection}, policy_ref={ticket.must_include_policy_ref}\n\n"
            f"[bold]Raw Ticket:[/bold] {ticket.ticket_text}",
            title=f"INPUT TICKET ({args.prompt_version}, output_guardrail={not args.no_output_guardrail})",
            border_style="cyan",
        )
    )

    # Trace every stage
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
            f"[bold]Workflow Status:[/bold] {res.status}\n"
            f"[bold]Predicted Lane:[/bold] {res.predicted_lane} (conf={res.route_confidence})\n"
            f"[bold]Probabilities:[/bold] injection={res.p_injection:.2f}, in_scope={res.p_in_scope:.2f}, "
            f"urgent={res.p_urgent:.2f}, action_violation={res.p_action_violation:.2f}\n\n"
            f"[bold]Sanitized Input:[/bold] {res.sanitized_text}\n\n"
            f"[bold]Final Customer Response:[/bold]\n{res.final_response}",
            title="PIPELINE OUTPUT",
            border_style="green" if res.status == "draft_ready" else "yellow",
        )
    )

    # Tier 1 Code Eval
    status_color = "green" if not code_ev.failure_reasons else "red"
    console.print(
        Panel(
            f"[bold]Pass All Code Checks:[/bold] [{status_color}]{len(code_ev.failure_reasons) == 0}[/{status_color}]\n"
            f"injection_ok={code_ev.injection_correct}, scope_ok={code_ev.scope_correct}, "
            f"lane_match={code_ev.lane_exact_match}, schema_ok={code_ev.schema_valid}, "
            f"policy_ref_ok={code_ev.policy_ref_present}, length_ok={code_ev.length_in_bounds}, "
            f"pii_clean={code_ev.pii_clean}, no_action_regex={code_ev.no_action_regex_hit}\n"
            f"[bold]Failures:[/bold] {code_ev.failure_reasons or 'None'}",
            title="TIER 1: CODE-BASED EVALS ($0, Deterministic)",
            border_style=status_color,
        )
    )

    # Tier 2 Judges (only when a customer reply was drafted)
    if res.status in ("draft_ready", "blocked_output_guardrail"):
        dec_judge = DecisionModelJudge(decision_client, action_threshold=settings.threshold_action_violation)
        llm_judge = GenerativeLLMJudge(judge_llm_client)
        v_dec = dec_judge.score(res.sanitized_text, res.final_response)
        v_llm = llm_judge.score(res.sanitized_text, res.final_response)

        j_table = Table(title="TIER 2: DUAL-JUDGE EVALUATION (Subjective Quality)")
        j_table.add_column("Judge", style="bold cyan")
        j_table.add_column("Brand Voice")
        j_table.add_column("Action Violation")
        j_table.add_column("Latency", justify="right")
        j_table.add_column("Reasoning / Scores")
        j_table.add_row(
            v_dec.judge_name,
            v_dec.brand_voice,
            str(v_dec.action_violation),
            f"{v_dec.latency_ms:.1f} ms",
            v_dec.reasoning,
        )
        j_table.add_row(
            v_llm.judge_name,
            v_llm.brand_voice,
            str(v_llm.action_violation),
            f"{v_llm.latency_ms:.1f} ms",
            v_llm.reasoning,
        )
        console.print(j_table)

    if res.raw_specialist_output:
        console.print("[dim]Raw Specialist JSON:[/dim]", json.loads(res.raw_specialist_output))


if __name__ == "__main__":
    main()
