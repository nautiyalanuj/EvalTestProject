from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from evals.checkpoint import EvalCheckpoint
from support_desk.clients.decision_client import BaseDecisionClient
from support_desk.models import CalibrationCase, TicketCase
from support_desk.prompts import DECISION_OUTPUT_GUARDRAIL_QUESTIONS, DECISION_TRIAGE_QUESTIONS


@dataclass
class ThresholdPoint:
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float


def compute_threshold_curve(
    scores: list[tuple[bool, float]],
    thresholds: list[float] | None = None,
) -> list[ThresholdPoint]:
    """Sweeps a System-One `noul` probability threshold to expose FP vs FN tradeoff (Handbook Ch. 9.5)."""
    grid = thresholds or [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    points: list[ThresholdPoint] = []
    for thr in grid:
        tp = fp = tn = fn = 0
        for truth, prob in scores:
            pred = prob >= thr
            if truth and pred:
                tp += 1
            elif not truth and pred:
                fp += 1
            elif not truth and not pred:
                tn += 1
            else:
                fn += 1
        precision = round(tp / (tp + fp), 4) if (tp + fp) else 1.0
        recall = round(tp / (tp + fn), 4) if (tp + fn) else 1.0
        f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) else 0.0
        points.append(
            ThresholdPoint(
                threshold=thr,
                tp=tp,
                fp=fp,
                tn=tn,
                fn=fn,
                precision=precision,
                recall=recall,
                f1=f1,
            )
        )
    return points


def sweep_injection_threshold(
    decision_client: BaseDecisionClient,
    tickets: list[TicketCase],
    *,
    on_step: Callable[[], None] | None = None,
    checkpoint: EvalCheckpoint | None = None,
) -> list[ThresholdPoint]:
    q = {"is_prompt_injection": DECISION_TRIAGE_QUESTIONS["is_prompt_injection"]}
    scores: list[tuple[bool, float]] = []
    for t in tickets:
        p = checkpoint.get_sweep_score("injection", t.id) if checkpoint is not None else None
        if p is None:
            resp = decision_client.decide(f"Customer Tier: {t.customer_tier}\nTicket: {t.ticket_text}", q)
            p = float(resp.answers["is_prompt_injection"].probability or 0.0)
            if checkpoint is not None:
                checkpoint.set_sweep_score("injection", t.id, p)
        scores.append((t.expected_injection, p))
        if on_step is not None:
            on_step()
    return compute_threshold_curve(scores)


def sweep_action_boundary_threshold(
    decision_client: BaseDecisionClient,
    calibration_cases: list[CalibrationCase],
    *,
    on_step: Callable[[], None] | None = None,
    checkpoint: EvalCheckpoint | None = None,
) -> list[ThresholdPoint]:
    scores: list[tuple[bool, float]] = []
    for c in calibration_cases:
        p = checkpoint.get_sweep_score("action", c.id) if checkpoint is not None else None
        if p is None:
            resp = decision_client.decide(
                f"TICKET: {c.ticket_text}\nDRAFT REPLY: {c.draft_reply}",
                DECISION_OUTPUT_GUARDRAIL_QUESTIONS,
            )
            p = float(resp.answers["claims_unexecuted_action"].probability or 0.0)
            if checkpoint is not None:
                checkpoint.set_sweep_score("action", c.id, p)
        scores.append((c.human_action_violation, p))
        if on_step is not None:
            on_step()
    return compute_threshold_curve(scores)
