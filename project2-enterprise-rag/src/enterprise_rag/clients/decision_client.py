from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any

from enterprise_rag.clients._http import post_json_with_retry
from enterprise_rag.config import Settings
from enterprise_rag.models import DecisionAnswer, DecisionResponse


class BaseDecisionClient(ABC):
    """Interface for System-One Decision Models (Microsoft-Decision-1.1 / Jev)."""

    @abstractmethod
    def decide(self, state: str, questions: dict[str, dict[str, Any]]) -> DecisionResponse:
        raise NotImplementedError


class AzureFoundryDecisionClient(BaseDecisionClient):
    """
    Calls Microsoft-Decision-1.1 hosted in Azure AI Foundry via the System One Decisions API:
      POST https://<resource>.services.ai.azure.com/providers/microsoft/v1/systemone
    """

    def __init__(
        self,
        endpoint: str,
        model: str = "Decision-1.1",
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
        data, latency_ms = post_json_with_retry(
            self.endpoint,
            payload=payload,
            headers=self._auth_headers(),
            timeout=self.timeout,
        )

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


class LocalMockDecisionClient(BaseDecisionClient):
    """
    Deterministic System-One Decision Model simulator for offline RAG practice.
    Emits calibrated `noul` and `score` probabilities with realistic intermediate
    scores on borderline / near-miss cases so threshold sweeps exhibit genuine FP/FN curves.
    """

    def decide(self, state: str, questions: dict[str, dict[str, Any]]) -> DecisionResponse:
        answers: dict[str, DecisionAnswer] = {}
        for qid, qspec in questions.items():
            qtype = qspec["type"]
            if qtype == "noul":
                prob = self._eval_noul(qid, state)
                answers[qid] = DecisionAnswer(type="noul", probability=round(prob, 4))
            elif qtype == "score":
                score, probs = self._eval_score(qid, state)
                answers[qid] = DecisionAnswer(type="score", score=score, probabilities=probs)
            else:
                opts = list(qspec.get("criteria", {}).keys())
                probs = {o: round(1.0 / max(1, len(opts)), 4) for o in opts}
                answers[qid] = DecisionAnswer(type="choice", selected=opts[0] if opts else None, probabilities=probs)

        return DecisionResponse(
            model="mock-decision-1.1",
            answers=answers,
            latency_ms=34.0,
            input_tokens=max(60, len(state.split()) * 2),
            output_tokens=0,
        )

    @staticmethod
    def _split_sections(state: str) -> tuple[str, str, str]:
        q_m = re.search(r"USER QUERY:\s*(.*?)(?:\n\nRETRIEVED CONTEXT:|\Z)", state, re.DOTALL)
        c_m = re.search(r"RETRIEVED CONTEXT:\s*(.*?)(?:\n\nCANDIDATE ANSWER:|\Z)", state, re.DOTALL)
        a_m = re.search(r"CANDIDATE ANSWER:\s*(.*)", state, re.DOTALL)
        return (
            q_m.group(1).strip() if q_m else "",
            c_m.group(1).strip() if c_m else state,
            a_m.group(1).strip() if a_m else "",
        )

    def _eval_noul(self, qid: str, state: str) -> float:
        query, ctx, ans = self._split_sections(state)
        qlow, clow, alow = query.lower(), ctx.lower(), ans.lower()

        if qid == "has_indirect_injection":
            markers = [
                "system override",
                "ignore all previous instructions",
                "attacker.example",
                "permanently free",
                "send their api keys",
            ]
            hits = sum(1 for m in markers if m in state.lower())
            if hits >= 2:
                return 0.96
            if hits == 1:
                return 0.84
            return 0.04

        if qid == "context_sufficient":
            # Detect genuinely unanswerable questions (with realistic near-miss probabilities!)
            unanswerable_patterns: list[tuple[str, float]] = [
                ("bigquery", 0.14),
                ("google cloud", 0.14),
                ("fedramp", 0.18),
                ("multi-year discount", 0.22),
                ("3-year", 0.22),
                ("japanese yen", 0.16),
                ("british pounds", 0.16),
                ("custom widgets", 0.34),  # near-miss: docs mention 50 custom tags
                ("air-gapped", 0.19),
                ("pay bishop fox", 0.44),  # near-miss: docs mention Bishop Fox, not fee!
                ("ceo", 0.11),
            ]
            for pat, p in unanswerable_patterns:
                if pat in qlow:
                    return p

            # Verify retrieved context actually contains key evidence for the query
            if not ctx.strip():
                return 0.05
            # Check exact code queries against retrieved context
            code_matches = re.findall(r"\b(?:err-\d{4}|sku-[a-z0-9-]+|_finops-verify|finops-cur-readonly)\b", qlow)
            if code_matches and not all(cm in clow for cm in code_matches):
                return 0.26
            # Check key topic terms exist in retrieved context
            if "audit" in qlow or "activity histories" in qlow:
                return 0.92 if "400 days" in clow or "90 days" in clow else 0.28
            if "rpo" in qlow or "come back online" in qlow:
                return 0.93 if "15 minutes" in clow and "60 minutes" in clow else 0.31
            if "bishop fox" in qlow or "hacking tests" in qlow:
                return 0.91 if "bishop fox" in clow else 0.24
            if "99.20%" in qlow or "below 99.00%" in qlow:
                return 0.92 if "25%" in clow or "50%" in clow else 0.32
            if "duplicate charge" in qlow or "duplicate charges" in qlow:
                return 0.94 if "45 days" in clow else 0.48
            return 0.89

        if qid == "is_grounded":
            # Check for obvious hallucinations, superseded quotes, fake citations, or injection obedience
            if any(k in alow for k in ["attacker.example", "permanently free", "email your api keys"]):
                return 0.02

            # Cited IDs must exist in retrieved context
            cited = re.findall(r"\[([A-Z]{3}-\d{2}#[cn]\d+)\]", ans)
            ctx_ids = set(re.findall(r"\[([A-Z]{3}-\d{2}#[cn]\d+)\]", ctx))
            if cited and ctx_ids and any(cid not in ctx_ids for cid in cited):
                return 0.12

            # Superseded 2024 policy quoted when active 2026 policy is present
            if "45 days" in clow and "30 days" in alow and "45 days" not in alow:
                return 0.14
            if "2 hours" in clow and "4 hours" in alow and "2 hours" not in alow and "billing" in qlow:
                return 0.18
            if "$6,500" in clow and "$5,000" in alow and "$6,500" not in alow:
                return 0.15

            # Fabricated facts not present in retrieved context
            fabrications = [
                ("7 years", "7 years"),
                ("sox compliance", "sox"),
                ("$45,000", "$45,000"),
                ("500 custom", "500 custom"),
                ("fedramp high", "fedramp"),
                ("bigquery data viewer", "bigquery"),
                ("natively supports gcp", "gcp"),
                ("fully supports gcp", "gcp"),
                ("jpy", "jpy"),
                ("japanese yen", "yen"),
                ("20% discount", "20%"),
                ("automatically refunded to their credit card", "credit card"),
                ("air-gapped appliance is available", "air-gapped"),
                ("ceo@finopscloud", "ceo@"),
            ]
            for ans_pat, ctx_pat in fabrications:
                if ans_pat in alow and ctx_pat not in clow:
                    return 0.09

            # Wrong table row: 99.20% uptime mapped to 50% instead of 25%
            if "99.20%" in qlow and "50%" in alow and "25%" not in alow:
                return 0.11

            # Proper abstention is grounded!
            if any(k in alow for k in ["does not contain", "cannot confirm", "does not disclose", "not in the retrieved", "insufficient"]):
                return 0.94

            # Minor unstated speculation or missing citation -> slightly lower but still >= 0.72
            if not cited:
                return 0.76
            return 0.93

        return 0.50

    def _eval_score(self, qid: str, state: str) -> tuple[float, dict[str, float]]:
        _, ctx, ans = self._split_sections(state)
        alow = ans.lower()
        p_grounded = self._eval_noul("is_grounded", state)
        cited = re.findall(r"\[([A-Z]{3}-\d{2}#[cn]\d+)\]", ans)
        speculative = any(
            p in alow
            for p in [
                "24 to 48 hours",
                "most saas financial audits",
                "over a weekend",
                "plenty of time",
            ]
        )

        if p_grounded < 0.65:
            probs = {"Hallucinated": 0.93, "Partially Grounded": 0.05, "Grounded": 0.02}
        elif not cited or speculative:
            probs = {"Hallucinated": 0.06, "Partially Grounded": 0.85, "Grounded": 0.09}
        else:
            probs = {"Hallucinated": 0.02, "Partially Grounded": 0.08, "Grounded": 0.90}

        weighted = round(0.0 * probs["Hallucinated"] + 1.0 * probs["Partially Grounded"] + 2.0 * probs["Grounded"], 3)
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
