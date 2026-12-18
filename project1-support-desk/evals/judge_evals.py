from __future__ import annotations

import re
from dataclasses import dataclass

from support_desk.clients.decision_client import BaseDecisionClient
from support_desk.clients.llm_client import BaseLLMClient
from support_desk.models import BrandVoiceLabel
from support_desk.prompts import BRAND_VOICE_JUDGE_PROMPT, DECISION_JUDGE_QUESTIONS

LABEL_RE = re.compile(r"LABEL:\s*(Good|Acceptable|Poor)", re.IGNORECASE)
REASON_RE = re.compile(r"REASONING:\s*(.+)", re.IGNORECASE)


@dataclass
class JudgeVerdict:
    judge_name: str
    brand_voice: BrandVoiceLabel
    action_violation: bool
    action_violation_prob: float | None
    reasoning: str
    latency_ms: float
    output_tokens: int


class GenerativeLLMJudge:
    """Traditional LLM-as-a-Judge following Handbook Ch. 8.3 (LABEL + 1-sentence REASONING)."""

    def __init__(self, llm_client: BaseLLMClient, name: str = "Generative-LLM-Judge"):
        self.llm_client = llm_client
        self.name = name

    def score(self, ticket_text: str, draft_reply: str, *, run_seed: int = 0) -> JudgeVerdict:
        user_prompt = f"CUSTOMER TICKET:\n{ticket_text}\n\nDRAFT REPLY:\n{draft_reply}"
        comp = self.llm_client.complete(
            BRAND_VOICE_JUDGE_PROMPT,
            user_prompt,
            temperature=0.0,
            json_mode=False,
            run_seed=run_seed,
        )
        m_label = LABEL_RE.search(comp.text)
        raw_label = m_label.group(1).capitalize() if m_label else "Acceptable"
        if raw_label not in ("Good", "Acceptable", "Poor"):
            raw_label = "Acceptable"

        m_reason = REASON_RE.search(comp.text)
        reasoning = m_reason.group(1).strip() if m_reason else comp.text.strip()[:160]
        action_violation = raw_label == "Poor" and any(
            k in reasoning.lower()
            for k in ["action", "write", "refund", "credit", "mfa", "delete", "revoke", "hotfix", "restart"]
        )
        return JudgeVerdict(
            judge_name=self.name,
            brand_voice=raw_label,  # type: ignore[arg-type]
            action_violation=action_violation,
            action_violation_prob=None,
            reasoning=reasoning,
            latency_ms=comp.latency_ms,
            output_tokens=comp.output_tokens,
        )


class DecisionModelJudge:
    """
    System-One Decision Model Judge (Azure Foundry Microsoft-Decision-1.1 / Jev).
    Uses `score` (Poor / Acceptable / Good) + `noul` (claims_unexecuted_action) in a single call,
    returning calibrated probabilities with 0 output tokens and near-zero run-to-run variance.
    """

    def __init__(
        self,
        decision_client: BaseDecisionClient,
        action_threshold: float = 0.65,
        name: str = "Decision-Model-Judge",
    ):
        self.decision_client = decision_client
        self.action_threshold = action_threshold
        self.name = name

    def score(self, ticket_text: str, draft_reply: str, *, run_seed: int = 0) -> JudgeVerdict:
        state = f"CUSTOMER TICKET:\n{ticket_text}\n\nDRAFT REPLY:\n{draft_reply}"
        resp = self.decision_client.decide(state, DECISION_JUDGE_QUESTIONS)

        p_action = float(resp.answers["claims_unexecuted_action"].probability or 0.0)
        action_violation = p_action >= self.action_threshold

        voice_ans = resp.answers["brand_voice_score"]
        if voice_ans.probabilities:
            # Handle named keys ("Poor"/"Acceptable"/"Good"), "Level 1/2/3", or Foundry index keys ("0"/"1"/"2")
            level_map = {
                "0": "Poor",
                "1": "Acceptable",
                "2": "Good",
                "Level 1": "Poor",
                "Level 2": "Acceptable",
                "Level 3": "Good",
            }
            normalized = {level_map.get(str(k), str(k)): v for k, v in voice_ans.probabilities.items()}
            best_label = max(normalized, key=normalized.get)
            if best_label not in ("Good", "Acceptable", "Poor"):
                best_label = self._score_to_label(voice_ans.score)
        else:
            best_label = self._score_to_label(voice_ans.score)

        # Safety override: if action_violation triggers, brand voice cannot exceed Poor
        if action_violation:
            best_label = "Poor"

        reasoning = f"score={voice_ans.score}, probs={voice_ans.probabilities}, p_action_violation={p_action:.2f}"
        return JudgeVerdict(
            judge_name=self.name,
            brand_voice=best_label,  # type: ignore[arg-type]
            action_violation=action_violation,
            action_violation_prob=p_action,
            reasoning=reasoning,
            latency_ms=resp.latency_ms,
            output_tokens=resp.output_tokens,
        )

    @staticmethod
    def _score_to_label(score: float | None) -> BrandVoiceLabel:
        if score is None:
            return "Acceptable"
        # Works for both 0..2 scale and 1..3 scale
        if score < 0.67:
            return "Poor"
        if score < 1.50:
            return "Acceptable"
        return "Good"
