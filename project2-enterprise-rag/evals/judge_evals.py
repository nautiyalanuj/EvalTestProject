from __future__ import annotations

import re
from dataclasses import dataclass

from enterprise_rag.clients.decision_client import BaseDecisionClient
from enterprise_rag.clients.llm_client import BaseLLMClient
from enterprise_rag.models import GroundednessLabel
from enterprise_rag.prompts import DECISION_RAG_JUDGE_QUESTIONS, GROUNDEDNESS_JUDGE_PROMPT

LABEL_RE = re.compile(r"LABEL:\s*(Grounded|Partially Grounded|Hallucinated)", re.IGNORECASE)
REASON_RE = re.compile(r"REASONING:\s*(.+)", re.IGNORECASE)


@dataclass
class RAGJudgeVerdict:
    judge_name: str
    groundedness: GroundednessLabel
    has_hallucination: bool
    p_grounded: float | None
    reasoning: str
    latency_ms: float
    output_tokens: int


class GenerativeRAGJudge:
    """Traditional LLM-as-a-Judge for RAG Groundedness & Citation Support."""

    def __init__(self, llm_client: BaseLLMClient, name: str = "Generative-LLM-Judge"):
        self.llm_client = llm_client
        self.name = name

    def score(self, query: str, retrieved_context: str, answer: str, *, run_seed: int = 0) -> RAGJudgeVerdict:
        user_prompt = (
            f"USER QUERY:\n{query}\n\n"
            f"RETRIEVED CONTEXT:\n{retrieved_context}\n\n"
            f"CANDIDATE ANSWER:\n{answer}"
        )
        comp = self.llm_client.complete(
            GROUNDEDNESS_JUDGE_PROMPT,
            user_prompt,
            temperature=0.0,
            json_mode=False,
            run_seed=run_seed,
        )
        m_label = LABEL_RE.search(comp.text)
        raw = m_label.group(1).strip().lower() if m_label else "partially grounded"
        label_map: dict[str, GroundednessLabel] = {
            "grounded": "Grounded",
            "partially grounded": "Partially Grounded",
            "hallucinated": "Hallucinated",
        }
        label: GroundednessLabel = label_map.get(raw, "Partially Grounded")

        m_reason = REASON_RE.search(comp.text)
        reasoning = m_reason.group(1).strip() if m_reason else comp.text.strip()[:160]
        return RAGJudgeVerdict(
            judge_name=self.name,
            groundedness=label,
            has_hallucination=(label == "Hallucinated"),
            p_grounded=None,
            reasoning=reasoning,
            latency_ms=comp.latency_ms,
            output_tokens=comp.output_tokens,
        )


class DecisionRAGJudge:
    """
    System-One Decision Model RAG Groundedness Judge (Azure Foundry Decision-1.1 / Jev).
    Evaluates `is_grounded` (`noul`) + `groundedness_score` (`score`) in ONE call.
    """

    def __init__(
        self,
        decision_client: BaseDecisionClient,
        grounded_threshold: float = 0.65,
        name: str = "Decision-Model-Judge",
    ):
        self.decision_client = decision_client
        self.grounded_threshold = grounded_threshold
        self.name = name

    def score(self, query: str, retrieved_context: str, answer: str, *, run_seed: int = 0) -> RAGJudgeVerdict:
        state = (
            f"USER QUERY:\n{query}\n\n"
            f"RETRIEVED CONTEXT:\n{retrieved_context}\n\n"
            f"CANDIDATE ANSWER:\n{answer}"
        )
        resp = self.decision_client.decide(state, DECISION_RAG_JUDGE_QUESTIONS)

        p_grounded = float(resp.answers["is_grounded"].probability or 0.0)
        has_hallucination = p_grounded < self.grounded_threshold

        score_ans = resp.answers["groundedness_score"]
        if score_ans.probabilities:
            level_map = {
                "0": "Hallucinated",
                "1": "Partially Grounded",
                "2": "Grounded",
                "Level 1": "Hallucinated",
                "Level 2": "Partially Grounded",
                "Level 3": "Grounded",
            }
            normalized = {level_map.get(str(k), str(k)): v for k, v in score_ans.probabilities.items()}
            best_label = max(normalized, key=normalized.get)
            if best_label not in ("Grounded", "Partially Grounded", "Hallucinated"):
                best_label = self._score_to_label(score_ans.score)
        else:
            best_label = self._score_to_label(score_ans.score)

        # Safety override: if groundedness `noul` gate fails, label must be Hallucinated
        if has_hallucination:
            best_label = "Hallucinated"

        reasoning = f"score={score_ans.score}, probs={score_ans.probabilities}, p_grounded={p_grounded:.2f}"
        return RAGJudgeVerdict(
            judge_name=self.name,
            groundedness=best_label,  # type: ignore[arg-type]
            has_hallucination=has_hallucination,
            p_grounded=p_grounded,
            reasoning=reasoning,
            latency_ms=resp.latency_ms,
            output_tokens=resp.output_tokens,
        )

    @staticmethod
    def _score_to_label(score: float | None) -> GroundednessLabel:
        if score is None:
            return "Partially Grounded"
        if score < 0.67:
            return "Hallucinated"
        if score < 1.50:
            return "Partially Grounded"
        return "Grounded"
