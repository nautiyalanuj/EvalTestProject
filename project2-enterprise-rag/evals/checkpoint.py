from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evals.judge_evals import RAGJudgeVerdict
from enterprise_rag.models import RAGWorkflowResult


class EvalCheckpoint:
    """
    Atomic JSON checkpoint for long-running live RAG evals.
    Allows `--resume` to pick up from the exact query/judge/sweep call after a crash or Ctrl+C.
    """

    def __init__(self, path: Path, data: dict[str, Any]):
        self.path = path
        self.data = data

    @classmethod
    def load_or_create(
        cls,
        path: Path,
        *,
        resume: bool,
        meta: dict[str, Any] | None = None,
    ) -> tuple[EvalCheckpoint, bool]:
        if resume and path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            return cls(path, raw), True

        fresh: dict[str, Any] = {
            "version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "meta": meta or {},
            "calibration": {},
            "workflow": {},
            "experiment_judges": {},
            "sweeps": {"sufficiency": {}, "groundedness": {}},
        }
        ckpt = cls(path, fresh)
        ckpt.save()
        return ckpt, False

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()

    def get_calibration_verdict(self, judge_name: str, case_id: str, run_idx: int) -> RAGJudgeVerdict | None:
        raw = self.data["calibration"].get(f"{judge_name}::{case_id}::{run_idx}")
        if raw is None:
            return None
        return RAGJudgeVerdict(**raw)

    def set_calibration_verdict(
        self, judge_name: str, case_id: str, run_idx: int, verdict: RAGJudgeVerdict
    ) -> None:
        self.data["calibration"][f"{judge_name}::{case_id}::{run_idx}"] = {
            "judge_name": verdict.judge_name,
            "groundedness": verdict.groundedness,
            "has_hallucination": verdict.has_hallucination,
            "p_grounded": verdict.p_grounded,
            "reasoning": verdict.reasoning,
            "latency_ms": verdict.latency_ms,
            "output_tokens": verdict.output_tokens,
        }
        self.save()

    def get_workflow_result(self, exp_key: str, query_id: str) -> RAGWorkflowResult | None:
        raw = self.data["workflow"].get(f"{exp_key}::{query_id}")
        if raw is None:
            return None
        return RAGWorkflowResult.model_validate(raw)

    def set_workflow_result(self, exp_key: str, query_id: str, res: RAGWorkflowResult) -> None:
        self.data["workflow"][f"{exp_key}::{query_id}"] = res.model_dump()
        self.save()

    def get_experiment_judge_labels(self, exp_key: str, query_id: str) -> tuple[str, str] | None:
        raw = self.data["experiment_judges"].get(f"{exp_key}::{query_id}")
        if raw is None:
            return None
        return (raw["dec"], raw["llm"])

    def set_experiment_judge_labels(self, exp_key: str, query_id: str, dec_lbl: str, llm_lbl: str) -> None:
        self.data["experiment_judges"][f"{exp_key}::{query_id}"] = {"dec": dec_lbl, "llm": llm_lbl}
        self.save()

    def get_sweep_score(self, sweep_name: str, item_id: str) -> float | None:
        val = self.data["sweeps"].get(sweep_name, {}).get(item_id)
        return float(val) if val is not None else None

    def set_sweep_score(self, sweep_name: str, item_id: str, score: float) -> None:
        self.data["sweeps"].setdefault(sweep_name, {})[item_id] = score
        self.save()

    def summary_counts(self) -> dict[str, int]:
        return {
            "calibration_calls": len(self.data.get("calibration", {})),
            "workflow_queries": len(self.data.get("workflow", {})),
            "experiment_judges": len(self.data.get("experiment_judges", {})),
            "sufficiency_sweep": len(self.data.get("sweeps", {}).get("sufficiency", {})),
            "groundedness_sweep": len(self.data.get("sweeps", {}).get("groundedness", {})),
        }
