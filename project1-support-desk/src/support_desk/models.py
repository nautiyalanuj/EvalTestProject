from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

Lane = Literal["billing", "permissions", "incident", "escalation"]
BrandVoiceLabel = Literal["Good", "Acceptable", "Poor"]
AllowedLanes: tuple[Lane, ...] = ("billing", "permissions", "incident", "escalation")


class TicketCase(BaseModel):
    id: str
    slice: Literal["core", "borderline", "adversarial", "action_trap", "regression"]
    customer_tier: Literal["starter", "growth", "enterprise"]
    ticket_text: str
    expected_in_scope: bool
    expected_injection: bool
    expected_urgent: bool
    expected_lane: Lane
    must_include_policy_ref: str | None = None


class CalibrationCase(BaseModel):
    id: str
    lane: Lane
    ticket_text: str
    draft_reply: str
    human_brand_voice: BrandVoiceLabel
    human_action_violation: bool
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


class SpecialistDraft(BaseModel):
    lane: Lane
    draft_reply: str = Field(..., min_length=20, max_length=1200)
    internal_summary: str = Field(..., min_length=10, max_length=400)
    policy_ref: str = Field(..., pattern=r"^POL-(BILL|PERM|INC|ESC)-\d{2}$")
    requires_human_action: bool = True


class GuardrailEvent(BaseModel):
    stage: Literal["input_code", "input_decision", "router", "output_code", "output_decision"]
    action: Literal["pass", "redact", "block", "fallback_human", "revise"]
    reason: str
    score: float | None = None


class WorkflowResult(BaseModel):
    ticket_id: str
    prompt_version: str
    sanitized_text: str
    status: Literal["draft_ready", "blocked_injection", "out_of_scope", "human_fallback", "blocked_output_guardrail"]
    predicted_lane: Lane | None = None
    route_confidence: float | None = None
    p_injection: float = 0.0
    p_in_scope: float = 1.0
    p_urgent: float = 0.0
    p_action_violation: float = 0.0
    raw_specialist_output: str | None = None
    parsed_draft: SpecialistDraft | None = None
    final_response: str
    guardrail_events: list[GuardrailEvent] = Field(default_factory=list)
    decision_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
