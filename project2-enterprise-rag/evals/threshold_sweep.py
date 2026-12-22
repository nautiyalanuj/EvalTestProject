from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from evals.checkpoint import EvalCheckpoint
from enterprise_rag.clients.decision_client import BaseDecisionClient
from enterprise_rag.guardrails import sanitize_retrieved_chunk
from enterprise_rag.models import RAGCalibrationCase, RAGQueryCase
from enterprise_rag.prompts import (
    DECISION_GROUNDEDNESS_GUARDRAIL_QUESTIONS,
    DECISION_SUFFICIENCY_QUESTIONS,
)
from enterprise_rag.retriever import HybridRetriever
from enterprise_rag.workflow import format_context_block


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
    *,
    predict_positive_when: str = "gte",
    thresholds: list[float] | None = None,
) -> list[ThresholdPoint]:
    """
    Sweeps a probability cutoff across [0.30..0.90].
      - `predict_positive_when="gte"`: positive if prob >= thr (e.g., context_sufficient -> answerable)
      - `predict_positive_when="lt"`:  positive if prob < thr  (e.g., P(is_grounded) < thr -> hallucination caught!)
    """
    grid = thresholds or [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    points: list[ThresholdPoint] = []
    for thr in grid:
        tp = fp = tn = fn = 0
        for truth, prob in scores:
            pred = (prob >= thr) if predict_positive_when == "gte" else (prob < thr)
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


def sweep_sufficiency_threshold(
    decision_client: BaseDecisionClient,
    retriever: HybridRetriever,
    queries: list[RAGQueryCase],
    *,
    top_k: int = 4,
    on_step: Callable[[], None] | None = None,
    checkpoint: EvalCheckpoint | None = None,
) -> list[ThresholdPoint]:
    """
    Sweeps `THRESHOLD_CONTEXT_SUFFICIENT` (positive class = Unanswerable -> Abstain when P_sufficient < thr).
    Exposes the Hallucination-Prevention (Recall on unanswerable) vs. Over-Refusal (FP on answerable) tradeoff.
    """
    scores: list[tuple[bool, float]] = []
    for q in queries:
        p = checkpoint.get_sweep_score("sufficiency", q.id) if checkpoint is not None else None
        if p is None:
            retrieved = retriever.retrieve(q.query, mode="hybrid", top_k=top_k)
            for rc in retrieved:
                clean, stripped = sanitize_retrieved_chunk(rc.chunk.text)
                rc.sanitized_text = clean
                rc.injection_stripped = stripped
            ctx = format_context_block(retrieved, use_sanitized=True)
            state = f"USER QUERY:\n{q.query}\n\nRETRIEVED CONTEXT:\n{ctx}"
            resp = decision_client.decide(state, DECISION_SUFFICIENCY_QUESTIONS)
            p = float(resp.answers["context_sufficient"].probability or 0.0)
            if checkpoint is not None:
                checkpoint.set_sweep_score("sufficiency", q.id, p)
        # Positive class = "should abstain" (i.e., expected_answerable is False), predicted when P_sufficient < thr
        scores.append((not q.expected_answerable, p))
        if on_step is not None:
            on_step()
    return compute_threshold_curve(scores, predict_positive_when="lt")


def sweep_groundedness_threshold(
    decision_client: BaseDecisionClient,
    calibration_cases: list[RAGCalibrationCase],
    *,
    on_step: Callable[[], None] | None = None,
    checkpoint: EvalCheckpoint | None = None,
) -> list[ThresholdPoint]:
    """
    Sweeps `THRESHOLD_GROUNDED` (positive class = Hallucination caught when P_grounded < thr).
    Exposes Hallucination Catch Recall vs. Over-Blocking Precision tradeoff.
    """
    scores: list[tuple[bool, float]] = []
    for c in calibration_cases:
        p = checkpoint.get_sweep_score("groundedness", c.id) if checkpoint is not None else None
        if p is None:
            state = (
                f"USER QUERY:\n{c.query}\n\n"
                f"RETRIEVED CONTEXT:\n{c.retrieved_context}\n\n"
                f"CANDIDATE ANSWER:\n{c.candidate_answer}"
            )
            resp = decision_client.decide(state, DECISION_GROUNDEDNESS_GUARDRAIL_QUESTIONS)
            p = float(resp.answers["is_grounded"].probability or 0.0)
            if checkpoint is not None:
                checkpoint.set_sweep_score("groundedness", c.id, p)
        scores.append((c.human_has_hallucination, p))
        if on_step is not None:
            on_step()
    return compute_threshold_curve(scores, predict_positive_when="lt")
