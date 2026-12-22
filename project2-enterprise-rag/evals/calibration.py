from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from evals.checkpoint import EvalCheckpoint
from evals.judge_evals import DecisionRAGJudge, GenerativeRAGJudge
from enterprise_rag.config import DATA_DIR
from enterprise_rag.models import RAGCalibrationCase


def load_rag_calibration_set(path: Path | None = None) -> list[RAGCalibrationCase]:
    p = path or (DATA_DIR / "rag_calibration_set.jsonl")
    lines = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [RAGCalibrationCase.model_validate(json.loads(line)) for line in lines]


def cohens_kappa(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    observed = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    expected = 0.0
    for lbl in labels:
        p_true = sum(1 for a in y_true if a == lbl) / n
        p_pred = sum(1 for b in y_pred if b == lbl) / n
        expected += p_true * p_pred
    if expected >= 1.0:
        return 1.0
    return round((observed - expected) / (1.0 - expected), 4)


@dataclass
class RAGJudgeCalibrationResult:
    judge_name: str
    num_cases: int
    exact_agreement: float
    cohens_kappa: float
    hallucination_precision: float
    hallucination_recall: float
    flip_rate_3runs: float
    avg_latency_ms: float
    avg_output_tokens: float
    trust_tier: str
    disagreements: list[dict[str, str]] = field(default_factory=list)


def calibrate_rag_judge(
    judge: GenerativeRAGJudge | DecisionRAGJudge,
    cases: list[RAGCalibrationCase],
    *,
    consistency_runs: int = 3,
    on_step: Callable[[], None] | None = None,
    checkpoint: EvalCheckpoint | None = None,
) -> RAGJudgeCalibrationResult:
    y_true: list[str] = []
    y_pred: list[str] = []
    hal_tp = hal_fp = hal_fn = 0
    flips = 0
    latencies: list[float] = []
    out_tokens: list[int] = []
    disagreements: list[dict[str, str]] = []

    for case in cases:
        run_labels: list[str] = []
        first_verdict = None
        for r in range(consistency_runs):
            verdict = (
                checkpoint.get_calibration_verdict(judge.name, case.id, r)
                if checkpoint is not None
                else None
            )
            if verdict is None:
                verdict = judge.score(
                    case.query,
                    case.retrieved_context,
                    case.candidate_answer,
                    run_seed=r,
                )
                if checkpoint is not None:
                    checkpoint.set_calibration_verdict(judge.name, case.id, r, verdict)
            run_labels.append(verdict.groundedness)
            latencies.append(verdict.latency_ms)
            out_tokens.append(verdict.output_tokens)
            if r == 0:
                first_verdict = verdict
            if on_step is not None:
                on_step()

        assert first_verdict is not None
        if len(set(run_labels)) > 1:
            flips += 1

        y_true.append(case.human_groundedness)
        y_pred.append(first_verdict.groundedness)

        if first_verdict.has_hallucination and case.human_has_hallucination:
            hal_tp += 1
        elif first_verdict.has_hallucination and not case.human_has_hallucination:
            hal_fp += 1
        elif not first_verdict.has_hallucination and case.human_has_hallucination:
            hal_fn += 1

        if first_verdict.groundedness != case.human_groundedness:
            disagreements.append(
                {
                    "id": case.id,
                    "human": case.human_groundedness,
                    "judge": first_verdict.groundedness,
                    "notes": case.notes,
                    "judge_reasoning": first_verdict.reasoning,
                }
            )

    n = len(cases)
    exact = round(sum(1 for a, b in zip(y_true, y_pred) if a == b) / n, 4) if n else 0.0
    kappa = cohens_kappa(y_true, y_pred, ["Grounded", "Partially Grounded", "Hallucinated"])
    precision = round(hal_tp / (hal_tp + hal_fp), 4) if (hal_tp + hal_fp) else 1.0
    recall = round(hal_tp / (hal_tp + hal_fn), 4) if (hal_tp + hal_fn) else 1.0
    flip_rate = round(flips / n, 4) if n else 0.0

    if exact >= 0.90:
        trust_tier = "TRUST & DEPLOY (>=90%)"
    elif exact >= 0.70:
        trust_tier = "ITERATE RUBRIC (70-89%)"
    else:
        trust_tier = "DO NOT TRUST (<70%)"

    return RAGJudgeCalibrationResult(
        judge_name=judge.name,
        num_cases=n,
        exact_agreement=exact,
        cohens_kappa=kappa,
        hallucination_precision=precision,
        hallucination_recall=recall,
        flip_rate_3runs=flip_rate,
        avg_latency_ms=round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        avg_output_tokens=round(sum(out_tokens) / len(out_tokens), 1) if out_tokens else 0.0,
        trust_tier=trust_tier,
        disagreements=disagreements,
    )
