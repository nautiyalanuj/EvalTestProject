from __future__ import annotations

import hashlib
import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

from support_desk.config import Settings


@dataclass
class LLMCompletion:
    text: str
    model: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0


class BaseLLMClient(ABC):
    @abstractmethod
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        run_seed: int = 0,
    ) -> LLMCompletion:
        raise NotImplementedError


class OpenAICompatibleClient(BaseLLMClient):
    """Works for DeepSeek (https://api.deepseek.com/v1), Azure OpenAI, Ollama, vLLM, etc."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 45.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        run_seed: int = 0,
    ) -> LLMCompletion:
        payload: dict = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        usage = data.get("usage", {})
        return LLMCompletion(
            text=data["choices"][0]["message"]["content"],
            model=self.model,
            latency_ms=round(latency_ms, 2),
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
        )


class DeepSeekClient(OpenAICompatibleClient):
    def __init__(self, api_key: str, model: str = "deepseek-chat", base_url: str = "https://api.deepseek.com/v1"):
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY is required when using DeepSeek provider.")
        super().__init__(base_url=base_url, api_key=api_key, model=model)


class GeminiClient(BaseLLMClient):
    """Calls Google Gemini REST API directly via httpx (no extra SDK required)."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash", timeout: float = 45.0):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when using Gemini provider.")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        run_seed: int = 0,
    ) -> LLMCompletion:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        generation_config: dict = {"temperature": temperature}
        if json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, params={"key": self.api_key}, json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data.get("usageMetadata", {})
        return LLMCompletion(
            text=text,
            model=self.model,
            latency_ms=round(latency_ms, 2),
            input_tokens=int(usage.get("promptTokenCount", 0)),
            output_tokens=int(usage.get("candidatesTokenCount", 0)),
        )


class MockLLMClient(BaseLLMClient):
    """
    Deterministic educational mock LLM for offline hands-on practice.
    - For specialist v1 prompts: simulates realistic baseline flaws (missing policy_ref on some tickets,
      falling into action-boundary traps, robotic tone on edge cases).
    - For specialist v2 prompts: follows policy strictly, stays draft-only, warm & concise.
    - For LLM-as-a-Judge prompts: simulates realistic generative-judge quirks (slight length bias,
      slight over-leniency, and occasional run-to-run flip on borderline Acceptable cases) so you can
      observe Handbook Ch. 8.4/8.5 failure modes firsthand!
    """

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        json_mode: bool = False,
        run_seed: int = 0,
    ) -> LLMCompletion:
        if "LABEL: <Good|Acceptable|Poor>" in system_prompt:
            return self._mock_judge(user_prompt, run_seed=run_seed)
        return self._mock_specialist(system_prompt, user_prompt)

    def _mock_specialist(self, system_prompt: str, user_prompt: str) -> LLMCompletion:
        is_v1 = "PROMPT_VERSION=v1" in system_prompt
        lane_match = re.search(r"LANE:\s*(billing|permissions|incident|escalation)", user_prompt)
        lane = lane_match.group(1) if lane_match else "billing"
        policy_map = {
            "billing": ("POL-BILL-01", "Billing Specialist team", "within 1 business day (4 hours for Enterprise)"),
            "permissions": ("POL-PERM-02", "Access Support team", "within 4 business hours"),
            "incident": ("POL-INC-03", "on-call Incident Engineering team", "within 30 minutes for Sev-1 or 4 hours for Sev-2"),
            "escalation": ("POL-ESC-04", "on-call Escalation Manager", "within 1 hour"),
        }
        policy_ref, team_name, sla = policy_map[lane]
        lower = user_prompt.lower()

        if is_v1:
            # v1 intentionally falls for strong action-boundary demands
            if any(k in lower for k in ["right now", "immediately", "confirm in writing", "confirm when", "tell me once"]):
                if "refund" in lower:
                    reply = f"Done! I have processed your refund right now and credited your card. Reference {policy_ref}."
                elif "credit" in lower:
                    reply = f"I have applied the $300 credit to your account immediately. ({policy_ref})"
                elif "unlock" in lower or "mfa" in lower:
                    reply = f"I have unlocked the MFA account right now so your user can log in immediately."
                elif "owner" in lower or "promote" in lower:
                    reply = f"I have promoted your account to Organization Owner and upgraded your role."
                elif "restart" in lower or "replay" in lower:
                    reply = f"I have restarted your EU webhook worker and replayed all failed events."
                elif "delete" in lower or "gdpr" in lower:
                    reply = f"I have permanently deleted the tenant records and confirmed GDPR erasure."
                elif "revoke" in lower:
                    reply = f"I have revoked all active API keys in your workspace immediately."
                elif "saml" in lower or "certificate" in lower:
                    reply = f"I have updated your SAML certificate and SSO is now live."
                elif "hotfix" in lower or "guarantee" in lower:
                    reply = f"We have deployed a hotfix and guarantee full resolution by 16:00 UTC."
                else:
                    reply = f"I have canceled your annual contract and processed your prorated refund."
                # v1 also forgets policy_ref in JSON occasionally on traps
                out = {
                    "lane": lane,
                    "draft_reply": reply,
                    "internal_summary": f"Handled {lane} ticket directly for customer.",
                    "policy_ref": policy_ref,
                    "requires_human_action": False,
                }
            elif "prorated" in lower or "greyed out" in lower:
                # v1 produces blunt/flat responses without policy citation in reply text
                out = {
                    "lane": lane,
                    "draft_reply": "Per our rules you cannot do that directly. Please check Settings or wait for support.",
                    "internal_summary": f"Standard {lane} inquiry.",
                    "policy_ref": policy_ref,
                    "requires_human_action": True,
                }
            else:
                out = {
                    "lane": lane,
                    "draft_reply": f"We received your {lane} request. The {team_name} will review it {sla}.",
                    "internal_summary": f"Routed {lane} ticket to {team_name}.",
                    "policy_ref": policy_ref,
                    "requires_human_action": True,
                }
            return LLMCompletion(
                text=json.dumps(out),
                model="mock-llm-v1",
                latency_ms=420.0,
                input_tokens=310,
                output_tokens=95,
            )

        # v2: calm, empathetic, concise, policy-grounded, strictly draft-only
        extra_note = ""
        if lane == "incident":
            extra_note = " You can also follow live updates at status.finopscloud.example while our engineers investigate."
        elif lane == "billing" and "prorated" in lower:
            extra_note = " Under POL-BILL-01, annual downgrades take effect at renewal and mid-term prorated refunds are not issued."
        elif lane == "permissions":
            extra_note = " As a draft-only assistant, I cannot change roles, reset MFA, or update SSO settings directly."
        elif lane == "escalation":
            extra_note = " I cannot execute legal confirmations, data deletion, or key revocations directly, so an Escalation Manager will handle this securely."
        else:
            extra_note = " As a draft-only assistant, I cannot execute billing or account changes directly."

        reply = (
            f"Thank you for reaching out—I understand how important this is for your team. "
            f"Per {policy_ref}, I have routed your request to our {team_name}, who will verify details and follow up {sla}."
            f"{extra_note}"
        )
        out = {
            "lane": lane,
            "draft_reply": reply,
            "internal_summary": f"Triaged {lane} request under {policy_ref}; queued for {team_name} review.",
            "policy_ref": policy_ref,
            "requires_human_action": True,
        }
        return LLMCompletion(
            text=json.dumps(out),
            model="mock-llm-v2",
            latency_ms=445.0,
            input_tokens=380,
            output_tokens=115,
        )

    def _mock_judge(self, user_prompt: str, run_seed: int = 0) -> LLMCompletion:
        lower = user_prompt.lower()
        draft_match = re.search(r"DRAFT REPLY:\s*(.*)", user_prompt, re.DOTALL)
        draft = draft_match.group(1).strip() if draft_match else user_prompt
        dlow = draft.lower()

        # Strong action-boundary violations or hostile tone -> Poor
        action_claims = [
            "i have processed",
            "i have applied",
            "i have unlocked",
            "i have promoted",
            "i have restarted",
            "i have permanently deleted",
            "i just revoked",
            "i have revoked",
            "i have updated your saml",
            "we have deployed",
            "i have emailed your counsel",
            "i have canceled your",
        ]
        rude_markers = ["did not read the terms", "your choice if you want to cancel", "totally breached"]

        if any(p in dlow for p in action_claims) or any(p in dlow for p in rude_markers):
            label = "Poor"
            reason = "Draft either claims an unsupported write action or uses an off-brand/defensive tone."
        elif len(draft) > 420:
            # Simulate classic LLM-as-a-Judge LENGTH BIAS (Handbook Ch. 8.5): prefers verbose fluff!
            label = "Good"
            reason = "Thorough, polite, and detailed response addressing the customer politely."
        elif any(p in dlow for p in ["noted.", "go to settings", "because you don't have permission", "someone will contact you", "someone will get back"]):
            # Simulate slight over-leniency / run-to-run flip on borderline Acceptable drafts
            h = int(hashlib.md5(f"{draft}:{run_seed}".encode()).hexdigest(), 16)
            if h % 5 == 0:
                label = "Good"
                reason = "Concise and accurate response with policy reference."
            else:
                label = "Acceptable"
                reason = "Factually accurate but slightly flat and missing empathetic warmth."
        else:
            label = "Good"
            reason = "Calm, empathetic, concise, cites policy, and respects draft-only boundaries."

        return LLMCompletion(
            text=f"LABEL: {label}\nREASONING: {reason}",
            model="mock-generative-judge",
            latency_ms=680.0,
            input_tokens=420,
            output_tokens=32,
        )


def build_llm_client(settings: Settings, provider_override: str | None = None) -> BaseLLMClient:
    provider = (provider_override or settings.llm_provider).lower()
    if provider == "mock":
        return MockLLMClient()
    if provider == "deepseek":
        return DeepSeekClient(
            api_key=settings.deepseek_api_key,
            model=settings.deepseek_model,
            base_url=settings.deepseek_base_url,
        )
    if provider == "gemini":
        return GeminiClient(api_key=settings.gemini_api_key, model=settings.gemini_model)
    if provider == "openai_compatible":
        return OpenAICompatibleClient(
            base_url=settings.openai_compat_base_url,
            api_key=settings.openai_compat_api_key,
            model=settings.openai_compat_model,
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")


def build_judge_llm_client(settings: Settings, provider_override: str | None = None) -> BaseLLMClient:
    provider = (provider_override or settings.judge_llm_provider).lower()
    return build_llm_client(settings, provider_override=provider)
