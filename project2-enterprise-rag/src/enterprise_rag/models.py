from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrieverMode = Literal["bm25", "vector", "hybrid"]
ChunkingMode = Literal["structure", "naive"]
GroundednessLabel = Literal["Grounded", "Partially Grounded", "Hallucinated"]
QuerySlice = Literal[
    "exact_code",
    "semantic_paraphrase",
    "table_lookup",
    "version_conflict",
    "unanswerable",
    "indirect_injection",
    "regression",
]


class DocumentChunk(BaseModel):
    chunk_id: str  # e.g. "DOC-01#c2"
    doc_id: str  # e.g. "DOC-01"
    doc_title: str
    section: str
    effective_date: str
    status: Literal["active", "superseded"] = "active"
    has_table: bool = False
    text: str


class RetrievedChunk(BaseModel):
    chunk: DocumentChunk
    score: float
    rank: int
    retriever: RetrieverMode
    sanitized_text: str | None = None
    injection_stripped: bool = False


class RAGQueryCase(BaseModel):
    id: str
    slice: QuerySlice
    query: str
    expected_answerable: bool
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_chunk_keywords: list[str] = Field(default_factory=list)
    must_contain_facts: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)
    expected_indirect_injection: bool = False
    notes: str = ""


class RAGCalibrationCase(BaseModel):
    id: str
    query: str
    retrieved_context: str
    candidate_answer: str
    human_groundedness: GroundednessLabel
    human_has_hallucination: bool
    notes: str = ""


class DecisionAnswer(BaseModel):
    type: Literal["noul", "choice", "score"]
    probability: float | None = None
    selected: str | None = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    score: float | None = None


class DecisionResponse(BaseModel):
    model: str
    answers: dict[str, DecisionAnswer]
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0


class RAGAnswerDraft(BaseModel):
    answer: str = Field(..., min_length=15, max_length=1600)
    citations: list[str] = Field(default_factory=list)
    abstained: bool = False
    confidence_note: str = Field(default="", max_length=400)


class GuardrailEvent(BaseModel):
    stage: Literal[
        "input_code",
        "retrieval",
        "chunk_sanitizer",
        "sufficiency_gate",
        "output_code",
        "groundedness_gate",
    ]
    action: Literal["pass", "redact", "strip_injection", "abstain", "block"]
    reason: str
    score: float | None = None


class RAGWorkflowResult(BaseModel):
    query_id: str
    retriever_mode: RetrieverMode
    chunking_mode: ChunkingMode
    prompt_version: str
    sanitized_query: str
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    status: Literal[
        "answered",
        "abstained_insufficient_context",
        "abstained_by_llm",
        "blocked_ungrounded",
        "blocked_output_code",
    ]
    p_context_sufficient: float = 1.0
    p_grounded: float = 1.0
    raw_llm_output: str | None = None
    parsed_draft: RAGAnswerDraft | None = None
    final_answer: str
    cited_ids: list[str] = Field(default_factory=list)
    guardrail_events: list[GuardrailEvent] = Field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    decision_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
