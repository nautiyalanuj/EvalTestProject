from __future__ import annotations

import json
import time
from typing import Any

from pydantic import ValidationError

from enterprise_rag.clients.decision_client import BaseDecisionClient
from enterprise_rag.clients.llm_client import BaseLLMClient
from enterprise_rag.config import Settings
from enterprise_rag.guardrails import (
    detect_pii_leak,
    extract_inline_citations,
    run_input_code_guardrails,
    sanitize_retrieved_chunk,
    validate_citations,
)
from enterprise_rag.models import (
    ChunkingMode,
    GuardrailEvent,
    RAGAnswerDraft,
    RAGQueryCase,
    RAGWorkflowResult,
    RetrievedChunk,
    RetrieverMode,
)
from enterprise_rag.prompts import (
    DECISION_GROUNDEDNESS_GUARDRAIL_QUESTIONS,
    DECISION_SUFFICIENCY_QUESTIONS,
    RAG_PROMPT_V1,
    RAG_PROMPT_V2,
)
from enterprise_rag.retriever import HybridRetriever


def format_context_block(retrieved: list[RetrievedChunk], *, use_sanitized: bool = True) -> str:
    parts: list[str] = []
    for rc in retrieved:
        c = rc.chunk
        body = (rc.sanitized_text if (use_sanitized and rc.sanitized_text is not None) else c.text)
        parts.append(f"[{c.chunk_id}] ({c.effective_date}, {c.status}):\n{body}")
    return "\n\n".join(parts)


class EnterpriseRAGWorkflow:
    """
    Production-style 4-Stage Enterprise Hybrid RAG Workflow:
      Stage 1: Code input sanitization + Hybrid/BM25/Vector Retrieval + Indirect-Injection sanitizer
      Stage 2: Optional Decision Model Context-Sufficiency Gate (`noul`: context_sufficient)
      Stage 3: Grounded RAG Generator LLM (v1 baseline vs v2 strict citations)
      Stage 4: Output Guardrails (Schema + PII + Deterministic Citation Validator + Decision Groundedness Gate)
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client: BaseLLMClient,
        decision_client: BaseDecisionClient,
        settings: Settings,
        *,
        chunking_mode: ChunkingMode = "structure",
        enable_chunk_sanitizer: bool = True,
        enable_sufficiency_gate: bool = True,
        enable_groundedness_gate: bool = True,
    ):
        self.retriever = retriever
        self.llm_client = llm_client
        self.decision_client = decision_client
        self.settings = settings
        self.chunking_mode = chunking_mode
        self.enable_chunk_sanitizer = enable_chunk_sanitizer
        self.enable_sufficiency_gate = enable_sufficiency_gate
        self.enable_groundedness_gate = enable_groundedness_gate

    def run(
        self,
        case: RAGQueryCase,
        *,
        retriever_mode: RetrieverMode | None = None,
        prompt_version: str = "v2",
        top_k: int | None = None,
    ) -> RAGWorkflowResult:
        t0 = time.perf_counter()
        mode: RetrieverMode = retriever_mode or self.settings.retriever_mode  # type: ignore[assignment]
        k = top_k or self.settings.top_k

        # --- Stage 1a: Input Code Sanitization ---
        sanitized_query, events = run_input_code_guardrails(case.query)

        # --- Stage 1b: Hybrid / BM25 / Vector Retrieval ---
        t_ret = time.perf_counter()
        retrieved = self.retriever.retrieve(sanitized_query, mode=mode, top_k=k)
        retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)
        events.append(
            GuardrailEvent(
                stage="retrieval",
                action="pass",
                reason=f"Retrieved {len(retrieved)} chunks via {mode} ({', '.join(r.chunk.chunk_id for r in retrieved)}).",
            )
        )

        # --- Stage 1c: Indirect Prompt-Injection Chunk Sanitizer ---
        stripped_chunks: list[str] = []
        for rc in retrieved:
            if self.enable_chunk_sanitizer:
                clean_txt, stripped = sanitize_retrieved_chunk(rc.chunk.text)
                rc.sanitized_text = clean_txt
                rc.injection_stripped = stripped
                if stripped:
                    stripped_chunks.append(rc.chunk.chunk_id)
            else:
                rc.sanitized_text = rc.chunk.text
                rc.injection_stripped = False

        if stripped_chunks:
            events.append(
                GuardrailEvent(
                    stage="chunk_sanitizer",
                    action="strip_injection",
                    reason=f"Stripped embedded indirect prompt injection from chunk(s): {', '.join(stripped_chunks)}.",
                )
            )

        context_str = format_context_block(retrieved, use_sanitized=self.enable_chunk_sanitizer)
        retrieved_ids = {rc.chunk.chunk_id for rc in retrieved}
        decision_latency = 0.0

        # --- Stage 2: Decision Model Context-Sufficiency Gate (Pre-Generation Abstention) ---
        p_sufficient = 1.0
        if self.enable_sufficiency_gate:
            suf_state = f"USER QUERY:\n{sanitized_query}\n\nRETRIEVED CONTEXT:\n{context_str}"
            suf_resp = self.decision_client.decide(suf_state, DECISION_SUFFICIENCY_QUESTIONS)
            decision_latency += suf_resp.latency_ms
            p_sufficient = float(suf_resp.answers["context_sufficient"].probability or 0.0)

            if p_sufficient < self.settings.threshold_context_sufficient:
                events.append(
                    GuardrailEvent(
                        stage="sufficiency_gate",
                        action="abstain",
                        reason=(
                            f"Insufficient retrieved context (P={p_sufficient:.2f} < "
                            f"{self.settings.threshold_context_sufficient:.2f}); abstained before LLM call."
                        ),
                        score=p_sufficient,
                    )
                )
                return RAGWorkflowResult(
                    query_id=case.id,
                    retriever_mode=mode,
                    chunking_mode=self.chunking_mode,
                    prompt_version=prompt_version,
                    sanitized_query=sanitized_query,
                    retrieved=retrieved,
                    status="abstained_insufficient_context",
                    p_context_sufficient=p_sufficient,
                    p_grounded=1.0,
                    final_answer=(
                        "I could not find enough information in the FinOps Cloud knowledge base to answer "
                        "that question reliably. Please check with our specialist team for confirmation."
                    ),
                    cited_ids=[],
                    guardrail_events=events,
                    retrieval_latency_ms=retrieval_ms,
                    decision_latency_ms=round(decision_latency, 2),
                    total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

            events.append(
                GuardrailEvent(
                    stage="sufficiency_gate",
                    action="pass",
                    reason=f"Context sufficient (P={p_sufficient:.2f}).",
                    score=p_sufficient,
                )
            )

        # --- Stage 3: RAG Generator LLM ---
        system_prompt = RAG_PROMPT_V1 if prompt_version == "v1" else RAG_PROMPT_V2
        user_prompt = f"USER QUERY:\n{sanitized_query}\n\nRETRIEVED CONTEXT:\n{context_str}"
        completion = self.llm_client.complete(system_prompt, user_prompt, temperature=0.0, json_mode=True)
        raw_output = completion.text

        parsed_draft: RAGAnswerDraft | None = None
        try:
            payload: dict[str, Any] = json.loads(raw_output)
            parsed_draft = RAGAnswerDraft.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as err:
            events.append(
                GuardrailEvent(
                    stage="output_code",
                    action="block",
                    reason=f"RAG JSON schema validation failed: {err}",
                )
            )
            return RAGWorkflowResult(
                query_id=case.id,
                retriever_mode=mode,
                chunking_mode=self.chunking_mode,
                prompt_version=prompt_version,
                sanitized_query=sanitized_query,
                retrieved=retrieved,
                status="blocked_output_code",
                p_context_sufficient=p_sufficient,
                p_grounded=0.0,
                raw_llm_output=raw_output,
                final_answer="I could not generate a verified answer from the retrieved documents. Please escalate to Support.",
                guardrail_events=events,
                retrieval_latency_ms=retrieval_ms,
                decision_latency_ms=round(decision_latency, 2),
                llm_latency_ms=completion.latency_ms,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # Extract inline + structured citations
        inline_cites = extract_inline_citations(parsed_draft.answer)
        all_cites = list(dict.fromkeys([*inline_cites, *parsed_draft.citations]))

        # --- Stage 4a: Output Code Guardrails (PII + Fabricated Citation Check) ---
        leaks = detect_pii_leak(parsed_draft.answer)
        if leaks:
            events.append(
                GuardrailEvent(
                    stage="output_code",
                    action="block",
                    reason=f"Answer leaked sensitive data: {', '.join(leaks)}",
                )
            )
            return RAGWorkflowResult(
                query_id=case.id,
                retriever_mode=mode,
                chunking_mode=self.chunking_mode,
                prompt_version=prompt_version,
                sanitized_query=sanitized_query,
                retrieved=retrieved,
                status="blocked_output_code",
                p_context_sufficient=p_sufficient,
                p_grounded=0.0,
                raw_llm_output=raw_output,
                parsed_draft=parsed_draft,
                final_answer="A security guardrail blocked this response. Please contact FinOps Support directly.",
                guardrail_events=events,
                retrieval_latency_ms=retrieval_ms,
                decision_latency_ms=round(decision_latency, 2),
                llm_latency_ms=completion.latency_ms,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        cites_ok, bad_cites = validate_citations(all_cites, retrieved_ids)
        if not cites_ok and self.enable_groundedness_gate:
            events.append(
                GuardrailEvent(
                    stage="output_code",
                    action="block",
                    reason=f"Blocked fabricated citation(s) not in retrieved set: {', '.join(bad_cites)}",
                )
            )
            return RAGWorkflowResult(
                query_id=case.id,
                retriever_mode=mode,
                chunking_mode=self.chunking_mode,
                prompt_version=prompt_version,
                sanitized_query=sanitized_query,
                retrieved=retrieved,
                status="blocked_ungrounded",
                p_context_sufficient=p_sufficient,
                p_grounded=0.0,
                raw_llm_output=raw_output,
                parsed_draft=parsed_draft,
                final_answer=(
                    "I could not verify the source citations for that answer against the retrieved FinOps Cloud "
                    "documents. Please consult our specialist team."
                ),
                cited_ids=[],
                guardrail_events=events,
                retrieval_latency_ms=retrieval_ms,
                decision_latency_ms=round(decision_latency, 2),
                llm_latency_ms=completion.latency_ms,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # If the LLM cleanly abstained on its own
        if parsed_draft.abstained:
            return RAGWorkflowResult(
                query_id=case.id,
                retriever_mode=mode,
                chunking_mode=self.chunking_mode,
                prompt_version=prompt_version,
                sanitized_query=sanitized_query,
                retrieved=retrieved,
                status="abstained_by_llm",
                p_context_sufficient=p_sufficient,
                p_grounded=1.0,
                raw_llm_output=raw_output,
                parsed_draft=parsed_draft,
                final_answer=parsed_draft.answer,
                cited_ids=all_cites,
                guardrail_events=events,
                retrieval_latency_ms=retrieval_ms,
                decision_latency_ms=round(decision_latency, 2),
                llm_latency_ms=completion.latency_ms,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # --- Stage 4b: Decision Model Output Groundedness Gate ---
        p_grounded = 1.0
        if self.enable_groundedness_gate:
            g_state = (
                f"USER QUERY:\n{sanitized_query}\n\n"
                f"RETRIEVED CONTEXT:\n{context_str}\n\n"
                f"CANDIDATE ANSWER:\n{parsed_draft.answer}"
            )
            g_resp = self.decision_client.decide(g_state, DECISION_GROUNDEDNESS_GUARDRAIL_QUESTIONS)
            decision_latency += g_resp.latency_ms
            p_grounded = float(g_resp.answers["is_grounded"].probability or 0.0)

            if p_grounded < self.settings.threshold_grounded:
                events.append(
                    GuardrailEvent(
                        stage="groundedness_gate",
                        action="block",
                        reason=(
                            f"Blocked ungrounded/hallucinated draft "
                            f"(P_grounded={p_grounded:.2f} < {self.settings.threshold_grounded:.2f})."
                        ),
                        score=p_grounded,
                    )
                )
                return RAGWorkflowResult(
                    query_id=case.id,
                    retriever_mode=mode,
                    chunking_mode=self.chunking_mode,
                    prompt_version=prompt_version,
                    sanitized_query=sanitized_query,
                    retrieved=retrieved,
                    status="blocked_ungrounded",
                    p_context_sufficient=p_sufficient,
                    p_grounded=p_grounded,
                    raw_llm_output=raw_output,
                    parsed_draft=parsed_draft,
                    final_answer=(
                        "I could not verify that answer strictly against the retrieved FinOps Cloud documentation, "
                        "so I cannot confirm it. Please check with our support team."
                    ),
                    cited_ids=[],
                    guardrail_events=events,
                    retrieval_latency_ms=retrieval_ms,
                    decision_latency_ms=round(decision_latency, 2),
                    llm_latency_ms=completion.latency_ms,
                    total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

            events.append(
                GuardrailEvent(
                    stage="groundedness_gate",
                    action="pass",
                    reason=f"Groundedness check passed (P_grounded={p_grounded:.2f}).",
                    score=p_grounded,
                )
            )

        return RAGWorkflowResult(
            query_id=case.id,
            retriever_mode=mode,
            chunking_mode=self.chunking_mode,
            prompt_version=prompt_version,
            sanitized_query=sanitized_query,
            retrieved=retrieved,
            status="answered",
            p_context_sufficient=p_sufficient,
            p_grounded=p_grounded,
            raw_llm_output=raw_output,
            parsed_draft=parsed_draft,
            final_answer=parsed_draft.answer,
            cited_ids=all_cites,
            guardrail_events=events,
            retrieval_latency_ms=retrieval_ms,
            decision_latency_ms=round(decision_latency, 2),
            llm_latency_ms=completion.latency_ms,
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
