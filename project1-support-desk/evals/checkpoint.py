from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evals.judge_evals import JudgeVerdict
from support_desk.models import WorkflowResult


class EvalCheckpoint:
    """
    Atomic JSON checkpoint store for long-running live eval runs.
    Persists completed per-item results immediately so an interrupted run
    can resume with `--resume` without re-paying for completed API calls.
    """

    def __init__(self, path: Path, meta: dict[str, Any] | None = None):
        self.path = path
        self.data: dict[str, Any] = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "meta": meta or {},
            "calibration": {},  # judge_name -> { f"{case_id}:{run_idx}": verdict_dict }
            "experiments": {},  # exp_key -> { "workflow": {ticket_id: WorkflowResult dict}, "judges": {ticket_id: {dec, llm}} }
            "sweeps": {
                "injection": {},  # ticket_id -> float prob
                "action": {},  # case_id -> float prob
            },
        }

    @classmethod
    def load_or_create(
        cls,
        path: Path,
        *,
        resume: bool,
        meta: dict[str, Any] | None = None,
    ) -> tuple[EvalCheckpoint, bool]:
        """Returns `(checkpoint, loaded_existing)`."""
        ckpt = cls(path, meta=meta)
        if resume and path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            ckpt.data.update(raw)
            ckpt.data.setdefault("calibration", {})
            ckpt.data.setdefault("experiments", {})
            ckpt.data.setdefault("sweeps", {})
            ckpt.data["sweeps"].setdefault("injection", {})
            ckpt.data["sweeps"].setdefault("action", {})
            return ckpt, True

        # Fresh run: remove any stale checkpoint file so old state never leaks in
        if path.exists():
            path.unlink()
        ckpt.save()
        return ckpt, False

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["updated_at"] = datetime.now(timezone.utc).isoformat()
        tmp = self.path.with_name(f"{self.path.name}.tmp")
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()

    # --- Step 1: Calibration ---
    def get_calibration_verdict(self, judge_name: str, case_id: str, run_idx: int) -> JudgeVerdict | None:
        raw = self.data["calibration"].get(judge_name, {}).get(f"{case_id}:{run_idx}")
        return JudgeVerdict(**raw) if raw is not None else None

    def set_calibration_verdict(self, judge_name: str, case_id: str, run_idx: int, verdict: JudgeVerdict) -> None:
        self.data["calibration"].setdefault(judge_name, {})[f"{case_id}:{run_idx}"] = asdict(verdict)
        self.save()

    # --- Step 2: Workflow Experiments ---
    def _exp_bucket(self, exp_key: str) -> dict[str, Any]:
        bucket = self.data["experiments"].setdefault(exp_key, {})
        bucket.setdefault("workflow", {})
        bucket.setdefault("judges", {})
        return bucket

    def get_workflow_result(self, exp_key: str, ticket_id: str) -> WorkflowResult | None:
        raw = self._exp_bucket(exp_key)["workflow"].get(ticket_id)
        return WorkflowResult.model_validate(raw) if raw is not None else None

    def set_workflow_result(self, exp_key: str, ticket_id: str, result: WorkflowResult) -> None:
        self._exp_bucket(exp_key)["workflow"][ticket_id] = result.model_dump()
        self.save()

    def get_experiment_judge_labels(self, exp_key: str, ticket_id: str) -> tuple[str, str] | None:
        raw = self._exp_bucket(exp_key)["judges"].get(ticket_id)
        if raw is None:
            return None
        return str(raw["decision"]), str(raw["llm"])

    def set_experiment_judge_labels(self, exp_key: str, ticket_id: str, decision_label: str, llm_label: str) -> None:
        self._exp_bucket(exp_key)["judges"][ticket_id] = {"decision": decision_label, "llm": llm_label}
        self.save()

    # --- Step 3: Threshold Sweeps ---
    def get_sweep_score(self, sweep_kind: str, item_id: str) -> float | None:
        val = self.data["sweeps"].get(sweep_kind, {}).get(item_id)
        return float(val) if val is not None else None

    def set_sweep_score(self, sweep_kind: str, item_id: str, prob: float) -> None:
        self.data["sweeps"].setdefault(sweep_kind, {})[item_id] = float(prob)
        self.save()

    def summary_counts(self) -> dict[str, int]:
        cal_total = sum(len(v) for v in self.data["calibration"].values())
        wf_total = sum(len(b.get("workflow", {})) for b in self.data["experiments"].values())
        exp_judge_total = sum(len(b.get("judges", {})) for b in self.data["experiments"].values())
        inj_total = len(self.data["sweeps"].get("injection", {}))
        act_total = len(self.data["sweeps"].get("action", {}))
        return {
            "calibration_calls": cal_total,
            "workflow_tickets": wf_total,
            "experiment_judges": exp_judge_total,
            "injection_sweep": inj_total,
            "action_sweep": act_total,
        }
