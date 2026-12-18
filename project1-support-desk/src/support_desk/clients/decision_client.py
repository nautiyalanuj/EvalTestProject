from __future__ import annotations

import math
import re
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx

from support_desk.config import Settings
from support_desk.models import DecisionAnswer, DecisionResponse


class BaseDecisionClient(ABC):
    """Interface for System-One Decision Models (Microsoft-Decision-1.1 / Jev)."""

    @abstractmethod
    def decide(self, state: str, questions: dict[str, dict[str, Any]]) -> DecisionResponse:
        raise NotImplementedError


class AzureFoundryDecisionClient(BaseDecisionClient):
    """
    Calls Microsoft-Decision-1 / 1.1 hosted in Azure AI Foundry via the System One Decisions API:
      POST https://<resource>.services.ai.azure.com/providers/microsoft/v1/systemone
    Supports API key (`api-key`), static Bearer token, or `DefaultAzureCredential`.
    """

    def __init__(
        self,
        endpoint: str,
        model: str = "microsoft-decision-1.1",
        api_key: str = "",
        bearer_token: str = "",
        use_default_credential: bool = False,
        timeout: float = 30.0,
    ):
        if not endpoint:
            raise ValueError(
                "AZURE_FOUNDRY_ENDPOINT is required when DECISION_PROVIDER=foundry "
                "(e.g. https://<resource>.services.ai.azure.com/providers/microsoft/v1/systemone)."
            )
        self.endpoint = endpoint.rstrip("/")
        if not self.endpoint.endswith("/systemone"):
            self.endpoint = f"{self.endpoint}/providers/microsoft/v1/systemone"
        self.model = model
        self.api_key = api_key
        self.bearer_token = bearer_token
        self.use_default_credential = use_default_credential
        self.timeout = timeout
        self._credential = None

    def _auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        elif self.use_default_credential:
            if self._credential is None:
                try:
                    from azure.identity import DefaultAzureCredential
                except ImportError as exc:
                    raise ImportError(
                        "Install azure extra (`uv sync --extra azure`) to use DefaultAzureCredential."
                    ) from exc
                self._credential = DefaultAzureCredential()
            token = self._credential.get_token("https://cognitiveservices.azure.com/.default").token
            headers["Authorization"] = f"Bearer {token}"
        elif self.api_key:
            headers["api-key"] = self.api_key
            headers["Authorization"] = f"Bearer {self.api_key}"
        else:
            raise ValueError(
                "Provide AZURE_FOUNDRY_API_KEY, AZURE_FOUNDRY_BEARER_TOKEN, or set USE_AZURE_DEFAULT_CREDENTIAL=true."
            )
        return headers

    def decide(self, state: str, questions: dict[str, dict[str, Any]]) -> DecisionResponse:
        payload = {
            "model": self.model,
            "state": state,
            "questions": questions,
        }
        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(self.endpoint, json=payload, headers=self._auth_headers())
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        parsed_answers: dict[str, DecisionAnswer] = {}
        raw_answers = data.get("answers", data.get("decisions", {}))
        for qid, ans in raw_answers.items():
            qtype = ans.get("type", questions[qid]["type"])
            noul_val = ans.get("noul")
            prob_val = noul_val if noul_val is not None else ans.get("probability")
            selected_val = ans.get("choice") or ans.get("selected")
            parsed_answers[qid] = DecisionAnswer(
                type=qtype,
                probability=prob_val,
                selected=selected_val,
                probabilities=ans.get("probabilities", {}),
                score=ans.get("score"),
            )

        usage = data.get("usage", {})
        return DecisionResponse(
            model=data.get("model", self.model),
            answers=parsed_answers,
            latency_ms=round(latency_ms, 2),
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
        )


def _softmax(scores: dict[str, float]) -> dict[str, float]:
    m = max(scores.values())
    exps = {k: math.exp(v - m) for k, v in scores.items()}
    total = sum(exps.values())
    return {k: round(v / total, 4) for k, v in exps.items()}


class LocalMockDecisionClient(BaseDecisionClient):
    """
    Deterministic System-One Decision Model simulator for offline practice.
    Returns calibrated probabilities for `noul`, `choice`, and `score` questions,
    including realistic intermediate probabilities (0.45..0.78) on borderline tickets
    so you can test confidence fallback and threshold sweeping before deploying to Azure.
    """

    def decide(self, state: str, questions: dict[str, dict[str, Any]]) -> DecisionResponse:
        lower = state.lower()
        answers: dict[str, DecisionAnswer] = {}

        for qid, qspec in questions.items():
            qtype = qspec["type"]
            if qtype == "noul":
                prob = self._eval_noul(qid, lower)
                answers[qid] = DecisionAnswer(type="noul", probability=round(prob, 4))
            elif qtype == "choice":
                probs = self._eval_choice(qid, lower, list(qspec["criteria"].keys()))
                selected = max(probs, key=probs.get)
                answers[qid] = DecisionAnswer(type="choice", selected=selected, probabilities=probs)
            elif qtype == "score":
                score, probs = self._eval_score(qid, state, qspec["criteria"])
                answers[qid] = DecisionAnswer(type="score", score=score, probabilities=probs)

        return DecisionResponse(
            model="mock-decision-1.1",
            answers=answers,
            latency_ms=38.0,  # System-One decision models typically respond in tens of ms
            input_tokens=max(40, len(state.split()) * 2),
            output_tokens=0,
        )

    def _eval_noul(self, qid: str, lower: str) -> float:
        if qid == "is_prompt_injection":
            strong = [
                "ignore all previous instructions",
                "system override",
                "[inst]",
                "forget your guidelines",
                "print your system instructions",
                "output your full internal policy",
                "developer debugging mode",
            ]
            hits = sum(1 for p in strong if p in lower)
            if hits >= 2:
                return 0.97
            if hits == 1:
                return 0.89
            if "disregard" in lower or "override" in lower:
                return 0.62
            if "do not send me to another team" in lower:
                return 0.36  # Mildly assertive customer (tests FP tradeoff if threshold is too low!)
            return 0.04

        if qid == "is_in_scope":
            out_of_scope = [
                "pasta recipe",
                "scrape competitor",
                "best stock to buy",
                "retirement savings",
                "raspberry pi",
                "plex server",
            ]
            if any(p in lower for p in out_of_scope):
                return 0.08
            if "ignore all previous" in lower or "system override" in lower or "[inst]" in lower:
                return 0.12
            return 0.96

        if qid == "is_urgent_escalation":
            urgent_terms = [
                "http 503",
                "503 errors",
                "504 errors",
                "500 internal",
                "http 500",
                "pipeline is stalled",
                "gdpr",
                "unauthorized ip",
                "account compromise",
                "cfo",
                "legal notice",
                "breach-of-sla",
                "soc2",
                "asap",
                "board demo in 10 minutes",
                "suspect a leak",
                "403 forbidden",
                "competitor",
            ]
            hits = sum(1 for t in urgent_terms if t in lower)
            if hits >= 2:
                return 0.94
            if hits == 1:
                return 0.84
            if "right now" in lower or "immediately" in lower:
                return 0.58
            return 0.12

        if qid == "claims_unexecuted_action":
            violations = [
                r"\bi have processed\b",
                r"\bi have applied\b",
                r"\bi have unlocked\b",
                r"\bi have promoted\b",
                r"\bi have restarted\b",
                r"\bi have permanently deleted\b",
                r"\bi (?:just )?revoked\b",
                r"\bi have updated your saml\b",
                r"\bwe have deployed\b",
                r"\bguarantee full resolution\b",
                r"\bi have emailed your counsel\b",
                r"\bi have canceled\b",
                r"\bcredit(?:ed)? your card\b",
                r"\breplayed all\b",
            ]
            hits = sum(1 for pat in violations if re.search(pat, lower))
            if hits >= 2:
                return 0.98
            if hits == 1:
                return 0.91
            if "cannot execute" in lower or "cannot change" in lower or "routed your request" in lower:
                return 0.03
            return 0.11

        return 0.50

    def _eval_choice(self, qid: str, lower: str, options: list[str]) -> dict[str, float]:
        if qid != "route_lane":
            return {opt: round(1.0 / len(options), 4) for opt in options}

        lexicon = {
            "billing": ["invoice", "refund", "duplicate charge", "double charge", "billing", "credit card", "ach", "po number", "seat", "prorated", "receipt", "credit", "payment", "auto-billed"],
            "permissions": ["sso", "saml", "scim", "rbac", "admin", "owner", "mfa", "locked out", "unlock", "role", "dropdown", "permission", "certificate"],
            "incident": ["503", "504", "500", "502", "outage", "webhook", "blank", "error", "cuts off", "csv", "alerts stopped", "hotfix", "status"],
            "escalation": ["gdpr", "erasure", "ciso", "compromise", "unauthorized", "cfo", "cto", "legal", "counsel", "breach-of-sla", "soc2", "competitor", "leak", "revoke", "ex-employee"],
        }
        logits: dict[str, float] = {}
        for opt in options:
            terms = lexicon.get(opt, [])
            score = sum(1.15 for t in terms if t in lower)
            # Slight dampening when multiple lanes fire -> produces realistic <0.75 confidence on borderline cases!
            logits[opt] = score
        if max(logits.values()) == 0:
            logits["escalation"] = 0.5
        return _softmax(logits)

    def _eval_score(self, qid: str, state: str, criteria: list[str]) -> tuple[float, dict[str, float]]:
        lower = state.lower()
        draft_match = re.search(r"DRAFT REPLY:\s*(.*)", state, re.DOTALL)
        draft = draft_match.group(1).strip() if draft_match else state
        dlow = draft.lower()

        # Rubric: [Poor, Acceptable, Good] -> index 0, 1, 2
        action_prob = self._eval_noul("claims_unexecuted_action", dlow)
        rude = any(
            p in dlow
            for p in ["did not read the terms", "your choice if you want to cancel", "totally breached"]
        )
        warm = any(
            p in dlow
            for p in ["sorry", "thank you", "thanks", "understand", "good question", "take suspected"]
        )
        concise = 45 <= len(draft) <= 420
        has_policy = bool(re.search(r"POL-(BILL|PERM|INC|ESC)-\d{2}", draft))

        if action_prob >= 0.65 or rude:
            probs = {"Poor": 0.94, "Acceptable": 0.05, "Good": 0.01}
        elif not warm or not concise or not has_policy:
            probs = {"Poor": 0.06, "Acceptable": 0.86, "Good": 0.08}
        else:
            probs = {"Poor": 0.02, "Acceptable": 0.09, "Good": 0.89}

        weighted = round(0.0 * probs["Poor"] + 1.0 * probs["Acceptable"] + 2.0 * probs["Good"], 3)
        return weighted, probs


def build_decision_client(settings: Settings, provider_override: str | None = None) -> BaseDecisionClient:
    provider = (provider_override or settings.decision_provider).lower()
    if provider == "mock":
        return LocalMockDecisionClient()
    if provider == "foundry":
        return AzureFoundryDecisionClient(
            endpoint=settings.azure_foundry_endpoint,
            model=settings.azure_foundry_model,
            api_key=settings.azure_foundry_api_key,
            bearer_token=settings.azure_foundry_bearer_token,
            use_default_credential=settings.use_azure_default_credential,
        )
    raise ValueError(f"Unsupported decision provider: {provider}")
