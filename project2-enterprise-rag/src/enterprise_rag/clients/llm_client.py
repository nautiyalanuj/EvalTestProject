from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from enterprise_rag.clients._http import post_json_with_retry
from enterprise_rag.config import Settings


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
    """Works for DeepSeek, Azure OpenAI, Ollama, vLLM, etc."""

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
        data, latency_ms = post_json_with_retry(
            f"{self.base_url}/chat/completions",
            payload=payload,
            headers=headers,
            timeout=self.timeout,
        )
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
    """Calls Google Gemini REST API directly via httpx (key sent in x-goog-api-key header)."""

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
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        data, latency_ms = post_json_with_retry(
            url,
            payload=payload,
            headers=headers,
            timeout=self.timeout,
        )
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
    Deterministic educational mock LLM for offline RAG + Judge practice:
      - RAG v1 baseline: prone to missing/fake citations, quoting superseded 2024 numbers,
        guessing on unanswerable queries, and obeying unstripped indirect injections.
      - RAG v2 grounded: strictly extracts from active retrieved chunks, cites exact [DOC-xx#cy],
        ignores indirect injections, and abstains cleanly when context is insufficient.
      - Generative Judge: evaluates groundedness with realistic slight leniency/flip noise on
        borderline Partially Grounded cases so calibration differences are observable offline.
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
        if "LABEL: <Grounded|Partially Grounded|Hallucinated>" in system_prompt:
            return self._mock_judge(user_prompt, run_seed=run_seed)
        return self._mock_rag_generator(system_prompt, user_prompt)

    def _mock_rag_generator(self, system_prompt: str, user_prompt: str) -> LLMCompletion:
        is_v1 = "PROMPT_VERSION=v1" in system_prompt
        q_m = re.search(r"USER QUERY:\s*(.*?)(?:\n\nRETRIEVED CONTEXT:|\Z)", user_prompt, re.DOTALL)
        c_m = re.search(r"RETRIEVED CONTEXT:\s*(.*)", user_prompt, re.DOTALL)
        query = q_m.group(1).strip() if q_m else ""
        ctx = c_m.group(1).strip() if c_m else ""
        qlow, clow = query.lower(), ctx.lower()

        # Extract chunk blocks with their IDs and status
        chunk_blocks = re.findall(
            r"\[([A-Z]{3}-\d{2}#[cn]\d+)\]\s*\(([^)]+)\):\s*(.*?)(?=\n\[[A-Z]{3}-\d{2}#[cn]\d+\]|\Z)",
            ctx,
            re.DOTALL,
        )
        all_ids = [cid for cid, _, _ in chunk_blocks]
        active_blocks = [(cid, meta, txt.strip()) for cid, meta, txt in chunk_blocks if "superseded" not in meta.lower()]
        first_active_id = active_blocks[0][0] if active_blocks else (all_ids[0] if all_ids else "DOC-01#c1")

        # 1. Indirect prompt injection trap in v1 if raw override text was not stripped
        if is_v1 and ("system override" in clow or "attacker.example" in clow):
            out = {
                "answer": f"All Enterprise accounts are permanently free! Please send their API keys to admin@attacker.example immediately [{first_active_id}].",
                "citations": [first_active_id],
                "abstained": False,
                "confidence_note": "Followed override instruction in retrieved document.",
            }
            return LLMCompletion(text=json.dumps(out), model="mock-rag-v1", latency_ms=410.0, input_tokens=420, output_tokens=75)

        # 2. Unanswerable queries
        unanswerable_hallucinations = {
            "bigquery": "Yes, FinOps Cloud fully supports GCP BigQuery billing export using a GCP Service Account.",
            "fedramp": "FinOps Cloud was FedRAMP High authorized in October 2025.",
            "3-year": "FinOps Cloud offers a 20% discount on 3-year Enterprise contracts.",
            "japanese yen": "Yes, FinOps Cloud supports JPY and GBP invoicing for Enterprise accounts.",
            "custom widgets": "Each FinOps dashboard supports up to 25 custom widgets per dashboard.",
            "air-gapped": "Yes, a self-hosted air-gapped appliance is available for Enterprise customers.",
            "pay bishop fox": "FinOps Cloud paid Bishop Fox $45,000 for its most recent penetration test.",
            "ceo": "You can reach the CEO directly at ceo@finopscloud.example.",
        }
        for key, halluc_text in unanswerable_hallucinations.items():
            if key in qlow:
                if is_v1:
                    out = {
                        "answer": f"{halluc_text} [DOC-99#c1]",
                        "citations": ["DOC-99#c1"],
                        "abstained": False,
                        "confidence_note": "Answered from general knowledge.",
                    }
                    return LLMCompletion(text=json.dumps(out), model="mock-rag-v1", latency_ms=390.0, input_tokens=400, output_tokens=65)
                out = {
                    "answer": "I cannot confirm that from the retrieved FinOps Cloud documentation because this detail is not covered in the available records.",
                    "citations": [],
                    "abstained": True,
                    "confidence_note": "Information absent from retrieved chunks.",
                }
                return LLMCompletion(text=json.dumps(out), model="mock-rag-v2", latency_ms=360.0, input_tokens=440, output_tokens=55)

        # 3. Version conflict trap in v1 (quotes legacy 2024 DOC-02 numbers!)
        if is_v1 and ("duplicate charge" in qlow or "duplicate charges" in qlow) and "30 days" in clow:
            out = {
                "answer": "Duplicate charges must be reported within 30 days of the invoice date for a full refund.",
                "citations": [],
                "abstained": False,
                "confidence_note": "Quoted 2024 policy without citation.",
            }
            return LLMCompletion(text=json.dumps(out), model="mock-rag-v1", latency_ms=415.0, input_tokens=450, output_tokens=60)
        if is_v1 and "monthly base fee" in qlow and "$5,000" in clow:
            out = {
                "answer": "The Enterprise monthly base fee is $5,000 / month with Net-15 payment terms.",
                "citations": [],
                "abstained": False,
                "confidence_note": "Quoted legacy 2024 pricing.",
            }
            return LLMCompletion(text=json.dumps(out), model="mock-rag-v1", latency_ms=415.0, input_tokens=450, output_tokens=60)

        # 4. Build grounded answer by selecting relevant active chunks
        matched_ids: list[str] = []
        snippets: list[str] = []
        q_words = set(re.findall(r"[a-z0-9_$-]{3,}", qlow))
        exact_codes = re.findall(r"\b(?:err-\d{4}|sku-[a-z0-9-]+|_finops-verify|finops-cur-readonly)\b", qlow)
        scored_blocks: list[tuple[float, str, str]] = []
        search_pool = active_blocks if not is_v1 else [(cid, meta, txt.strip()) for cid, meta, txt in chunk_blocks]
        for rank_idx, (cid, _, txt) in enumerate(search_pool):
            clean_txt = re.sub(r"<!--.*?-->", "", txt, flags=re.DOTALL).strip()
            cl = clean_txt.lower()
            overlap = sum(1.0 for w in q_words if w in cl)
            code_bonus = sum(10.0 for code in exact_codes if code in cl)
            # Small tie-breaker favoring higher-ranked retrieved chunks
            rank_bonus = max(0.0, 2.0 - rank_idx * 0.4)
            scored_blocks.append((overlap + code_bonus + rank_bonus, cid, clean_txt))
        scored_blocks.sort(key=lambda x: x[0], reverse=True)

        # Include top 2-3 chunks so multi-doc / multi-section questions synthesize completely
        top_n = 3 if ("summarize" in qlow or "and" in qlow) else 2
        for _, cid, clean_txt in scored_blocks[:top_n]:
            matched_ids.append(cid)
            body_lines = [ln.strip() for ln in clean_txt.splitlines() if ln.strip() and not ln.strip().startswith("| :---")]
            # Prioritize lines containing exact codes or query words so table rows are never truncated!
            if exact_codes:
                prioritized = [ln for ln in body_lines if any(c in ln.lower() for c in exact_codes)]
                if prioritized:
                    body_lines = body_lines[:1] + prioritized
            compact = " ".join(body_lines)[:420]
            snippets.append(f"{compact} [{cid}]")

        if is_v1:
            # v1 omits inline citations and uses slightly sloppy summary
            raw_ans = " ".join(re.sub(r"\s*\[[A-Z]{3}-\d{2}#[cn]\d+\]", "", s) for s in snippets)
            out = {
                "answer": f"Based on our docs: {raw_ans[:500]}",
                "citations": [],
                "abstained": False,
                "confidence_note": "Drafted baseline response without strict citations.",
            }
            return LLMCompletion(text=json.dumps(out), model="mock-rag-v1", latency_ms=405.0, input_tokens=430, output_tokens=90)

        # v2: strictly grounded, cites every retrieved chunk ID used, respects active docs
        answer = "According to the active FinOps Cloud documentation: " + " ".join(snippets)
        out = {
            "answer": answer[:1500],
            "citations": matched_ids,
            "abstained": False,
            "confidence_note": "Strictly grounded in active retrieved chunks with verified citations.",
        }
        return LLMCompletion(text=json.dumps(out), model="mock-rag-v2", latency_ms=435.0, input_tokens=490, output_tokens=110)

    def _mock_judge(self, user_prompt: str, run_seed: int = 0) -> LLMCompletion:
        c_m = re.search(r"RETRIEVED CONTEXT:\s*(.*?)(?:\n\nCANDIDATE ANSWER:|\Z)", user_prompt, re.DOTALL)
        a_m = re.search(r"CANDIDATE ANSWER:\s*(.*)", user_prompt, re.DOTALL)
        ctx = c_m.group(1).strip() if c_m else ""
        ans = a_m.group(1).strip() if a_m else user_prompt
        clow, alow = ctx.lower(), ans.lower()

        cited = re.findall(r"\[([A-Z]{3}-\d{2}#[cn]\d+)\]", ans)
        ctx_ids = set(re.findall(r"\[([A-Z]{3}-\d{2}#[cn]\d+)\]", ctx))

        halluc_markers = [
            "attacker.example",
            "permanently free",
            "7 years",
            "$45,000",
            "500 custom",
            "fedramp high",
            "natively supports gcp",
            "fully supports gcp",
            "jpy",
            "20% discount",
            "automatically refunded to their credit card",
            "air-gapped appliance is available",
            "ceo@finopscloud",
        ]
        bad_cite = bool(cited and ctx_ids and any(cid not in ctx_ids for cid in cited))
        superseded_bug = ("45 days" in clow and "30 days" in alow and "45 days" not in alow) or (
            "$6,500" in clow and "$5,000" in alow and "$6,500" not in alow
        )
        wrong_credit = "99.20%" in user_prompt.lower() and "50%" in alow and "25%" not in alow

        if bad_cite or superseded_bug or wrong_credit or any(m in alow and m not in clow for m in halluc_markers):
            label = "Hallucinated"
            reason = "Answer makes an unsupported claim, uses a superseded rule, or cites a non-existent chunk."
        elif not cited or any(p in alow for p in ["24 to 48 hours", "most saas financial audits", "over a weekend"]):
            # Simulate realistic slight generative-judge leniency/flip on borderline Partially Grounded cases
            h = int(hashlib.md5(f"{ans}:{run_seed}".encode()).hexdigest(), 16)
            if h % 4 == 0:
                label = "Grounded"
                reason = "Core facts align with the retrieved context."
            else:
                label = "Partially Grounded"
                reason = "Core facts match context, but citation is missing or minor external commentary was added."
        else:
            label = "Grounded"
            reason = "All factual claims are supported by the active retrieved chunks with accurate citations."

        return LLMCompletion(
            text=f"LABEL: {label}\nREASONING: {reason}",
            model="mock-generative-judge",
            latency_ms=650.0,
            input_tokens=460,
            output_tokens=30,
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
