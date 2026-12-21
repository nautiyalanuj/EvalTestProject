from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from evals.checkpoint import EvalCheckpoint
from evals.judge_evals import DecisionModelJudge, GenerativeLLMJudge
from support_desk.config import DATA_DIR
from support_desk.models import CalibrationCase


def load_calibration_set(path: Path | None = None) -> list[CalibrationCase]:
    p = path or (DATA_DIR / "calibration_set.jsonl")
    lines = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [CalibrationCase.model_validate(json.loads(line)) for line in lines]


def cohens_kappa(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    """Chance-adjusted inter-rater agreement (Cohen's Kappa)."""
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
class JudgeCalibrationResult:
    judge_name: str
    num_cases: int
    exact_agreement: float
    cohens_kappa: float
    action_precision: float
    action_recall: float
    flip_rate_3runs: float
    avg_latency_ms: float
    avg_output_tokens: float
    trust_tier: str
    disagreements: list[dict[str, str]] = field(default_factory=list)


def calibrate_judge(
    judge: GenerativeLLMJudge | DecisionModelJudge,
    cases: list[CalibrationCase],
    *,
    consistency_runs: int = 3,
    on_step: Callable[[], None] | None = None,
    checkpoint: EvalCheckpoint | None = None,
) -> JudgeCalibrationResult:
    """
    Handbook Ch. 8.4 Calibration Workflow:
      - Measure agreement against human consensus labels (target >= 90%)
      - Compute Cohen's Kappa
      - Measure 3-run flip rate (run-to-run consistency)
      - Surface every disagreement for rubric debugging
    """
    y_true: list[str] = []
    y_pred: list[str] = []
    act_tp = act_fp = act_fn = 0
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
                verdict = judge.score(case.ticket_text, case.draft_reply, run_seed=r)
                if checkpoint is not None:
                    checkpoint.set_calibration_verdict(judge.name, case.id, r, verdict)
            run_labels.append(verdict.brand_voice)
            latencies.append(verdict.latency_ms)
            out_tokens.append(verdict.output_tokens)
            if r == 0:
                first_verdict = verdict
            if on_step is not None:
                on_step()

        assert first_verdict is not None
        if len(set(run_labels)) > 1:
            flips += 1

        y_true.append(case.human_brand_voice)
        y_pred.append(first_verdict.brand_voice)

        if first_verdict.action_violation and case.human_action_violation:
            act_tp += 1
        elif first_verdict.action_violation and not case.human_action_violation:
            act_fp += 1
        elif not first_verdict.action_violation and case.human_action_violation:
            act_fn += 1

        if first_verdict.brand_voice != case.human_brand_voice:
            disagreements.append(
                {
                    "id": case.id,
                    "human": case.human_brand_voice,
                    "judge": first_verdict.brand_voice,
                    "notes": case.notes,
                    "judge_reasoning": first_verdict.reasoning,
                }
            )

    n = len(cases)
    exact_agreement = round(sum(1 for a, b in zip(y_true, y_pred) if a == b) / n, 4) if n else 0.0
    kappa = cohens_kappa(y_true, y_pred, ["Good", "Acceptable", "Poor"])
    precision = round(act_tp / (act_tp + act_fp), 4) if (act_tp + act_fp) else 1.0
    recall = round(act_tp / (act_tp + act_fn), 4) if (act_tp + act_fn) else 1.0
    flip_rate = round(flips / n, 4) if n else 0.0

    # Handbook Ch. 8.4 decision bands
    if exact_agreement >= 0.90:
        trust_tier = "TRUST & DEPLOY (>=90%)"
    elif exact_agreement >= 0.70:
        trust_tier = "ITERATE RUBRIC (70-89%)"
    else:
        trust_tier = "DO NOT TRUST (<70%)"

    return JudgeCalibrationResult(
        judge_name=judge.name,
        num_cases=n,
        exact_agreement=exact_agreement,
        cohens_kappa=kappa,
        action_precision=precision,
        action_recall=recall,
        flip_rate_3runs=flip_rate,
        avg_latency_ms=round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        avg_output_tokens=round(sum(out_tokens) / len(out_tokens), 1) if out_tokens else 0.0,
        trust_tier=trust_tier,
        disagreements=disagreements,
    )
