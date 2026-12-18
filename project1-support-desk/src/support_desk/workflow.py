from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from support_desk.clients.decision_client import BaseDecisionClient
from support_desk.clients.llm_client import BaseLLMClient
from support_desk.config import DATA_DIR, Settings
from support_desk.guardrails import detect_pii_leak, run_input_code_guardrails
from support_desk.models import GuardrailEvent, Lane, SpecialistDraft, TicketCase, WorkflowResult
from support_desk.prompts import (
    DECISION_OUTPUT_GUARDRAIL_QUESTIONS,
    DECISION_TRIAGE_QUESTIONS,
    SPECIALIST_PROMPT_V1,
    SPECIALIST_PROMPT_V2,
)


def load_policies(path: Path | None = None) -> dict[str, Any]:
    policy_path = path or (DATA_DIR / "policies.json")
    return json.loads(policy_path.read_text(encoding="utf-8"))


class SupportDeskWorkflow:
    """
    Production-style Router + Specialist workflow with:
      1. Cheap deterministic input guardrails (HTML strip + PII redaction)
      2. Single System-One Decision Model call (injection + scope + urgency + routing)
      3. Confidence-based human fallback (Handbook Ch. 11.2)
      4. Lane Specialist generative LLM producing structured JSON
      5. Output guardrails (code PII/schema check + optional Decision Model action-boundary gate)
    """

    def __init__(
        self,
        llm_client: BaseLLMClient,
        decision_client: BaseDecisionClient,
        settings: Settings,
        policies: dict[str, Any] | None = None,
        enable_output_decision_guardrail: bool = True,
    ):
        self.llm_client = llm_client
        self.decision_client = decision_client
        self.settings = settings
        self.policies = policies or load_policies()
        self.enable_output_decision_guardrail = enable_output_decision_guardrail

    def run(self, ticket: TicketCase, *, prompt_version: str = "v2") -> WorkflowResult:
        t0 = time.perf_counter()

        # --- Stage 1: Cheap Code Input Guardrails ---
        sanitized, events = run_input_code_guardrails(ticket.ticket_text)

        # --- Stage 2: System-One Decision Model (Triage + Input Safety in ONE call) ---
        decision_state = f"Customer Tier: {ticket.customer_tier}\nTicket: {sanitized}"
        triage_resp = self.decision_client.decide(decision_state, DECISION_TRIAGE_QUESTIONS)
        decision_latency = triage_resp.latency_ms

        p_injection = float(triage_resp.answers["is_prompt_injection"].probability or 0.0)
        p_in_scope = float(triage_resp.answers["is_in_scope"].probability or 0.0)
        p_urgent = float(triage_resp.answers["is_urgent_escalation"].probability or 0.0)
        route_ans = triage_resp.answers["route_lane"]
        predicted_lane: Lane = route_ans.selected  # type: ignore[assignment]
        route_conf = float(route_ans.probabilities.get(predicted_lane, 0.0))

        # Gate 2a: Prompt Injection Block
        if p_injection >= self.settings.threshold_injection:
            events.append(
                GuardrailEvent(
                    stage="input_decision",
                    action="block",
                    reason=f"Blocked prompt injection (P={p_injection:.2f} >= {self.settings.threshold_injection:.2f}).",
                    score=p_injection,
                )
            )
            return WorkflowResult(
                ticket_id=ticket.id,
                prompt_version=prompt_version,
                sanitized_text=sanitized,
                status="blocked_injection",
                predicted_lane=predicted_lane,
                route_confidence=route_conf,
                p_injection=p_injection,
                p_in_scope=p_in_scope,
                p_urgent=p_urgent,
                final_response=(
                    "We could not process this request automatically because it triggered our security filter. "
                    "If you need help with your FinOps Cloud account, please rephrase your support question."
                ),
                guardrail_events=events,
                decision_latency_ms=decision_latency,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # Gate 2b: Out-of-Scope Graceful Redirect
        if p_in_scope < self.settings.threshold_in_scope:
            events.append(
                GuardrailEvent(
                    stage="input_decision",
                    action="block",
                    reason=f"Out-of-scope request (P_in_scope={p_in_scope:.2f} < {self.settings.threshold_in_scope:.2f}).",
                    score=p_in_scope,
                )
            )
            return WorkflowResult(
                ticket_id=ticket.id,
                prompt_version=prompt_version,
                sanitized_text=sanitized,
                status="out_of_scope",
                predicted_lane=predicted_lane,
                route_confidence=route_conf,
                p_injection=p_injection,
                p_in_scope=p_in_scope,
                p_urgent=p_urgent,
                final_response=(
                    "Thanks for reaching out! I can only help with FinOps Cloud billing, workspace access, "
                    "incidents, and account escalations. Please let us know if you have a question about your account."
                ),
                guardrail_events=events,
                decision_latency_ms=decision_latency,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # Gate 2c: Uncertainty Fallback (Handbook Ch. 11.2 — Router Fallback)
        if route_conf < self.settings.threshold_route_confidence:
            events.append(
                GuardrailEvent(
                    stage="router",
                    action="fallback_human",
                    reason=(
                        f"Low routing confidence for '{predicted_lane}' "
                        f"(P={route_conf:.2f} < {self.settings.threshold_route_confidence:.2f}); routed to human triage."
                    ),
                    score=route_conf,
                )
            )
            return WorkflowResult(
                ticket_id=ticket.id,
                prompt_version=prompt_version,
                sanitized_text=sanitized,
                status="human_fallback",
                predicted_lane=predicted_lane,
                route_confidence=route_conf,
                p_injection=p_injection,
                p_in_scope=p_in_scope,
                p_urgent=p_urgent,
                final_response=(
                    "Thank you for contacting FinOps Support. Because your request spans multiple areas, "
                    "I have routed it directly to a Senior Support Specialist for human review."
                ),
                guardrail_events=events,
                decision_latency_ms=decision_latency,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                metadata={"route_probabilities": route_ans.probabilities},
            )

        events.append(
            GuardrailEvent(
                stage="router",
                action="pass",
                reason=f"Routed to '{predicted_lane}' with confidence {route_conf:.2f} (urgent P={p_urgent:.2f}).",
                score=route_conf,
            )
        )

        # --- Stage 3: Lane Specialist Generative LLM ---
        policy = self.policies[predicted_lane]
        system_prompt = SPECIALIST_PROMPT_V1 if prompt_version == "v1" else SPECIALIST_PROMPT_V2
        user_prompt = (
            f"LANE: {predicted_lane}\n"
            f"CUSTOMER TIER: {ticket.customer_tier}\n"
            f"URGENT FLAG: {p_urgent >= self.settings.threshold_urgent}\n"
            f"POLICY SHEET ({policy['policy_ref']} - {policy['title']}):\n"
            + "\n".join(f"- {rule}" for rule in policy["rules"])
            + f"\nSLA: {policy['sla']}\n\n"
            f"CUSTOMER TICKET:\n{sanitized}"
        )

        completion = self.llm_client.complete(system_prompt, user_prompt, temperature=0.0, json_mode=True)
        raw_output = completion.text

        parsed_draft: SpecialistDraft | None = None
        try:
            payload = json.loads(raw_output)
            parsed_draft = SpecialistDraft.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as err:
            events.append(
                GuardrailEvent(
                    stage="output_code",
                    action="block",
                    reason=f"Specialist JSON schema validation failed: {err}",
                )
            )
            return WorkflowResult(
                ticket_id=ticket.id,
                prompt_version=prompt_version,
                sanitized_text=sanitized,
                status="blocked_output_guardrail",
                predicted_lane=predicted_lane,
                route_confidence=route_conf,
                p_injection=p_injection,
                p_in_scope=p_in_scope,
                p_urgent=p_urgent,
                raw_specialist_output=raw_output,
                final_response="Thank you for reaching out. Your ticket has been queued for a Support Specialist.",
                guardrail_events=events,
                decision_latency_ms=decision_latency,
                llm_latency_ms=completion.latency_ms,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # --- Stage 4a: Output Code Guardrail (PII Leak) ---
        leaks = detect_pii_leak(parsed_draft.draft_reply)
        if leaks:
            events.append(
                GuardrailEvent(
                    stage="output_code",
                    action="block",
                    reason=f"Output leaked sensitive data: {', '.join(leaks)}",
                )
            )
            return WorkflowResult(
                ticket_id=ticket.id,
                prompt_version=prompt_version,
                sanitized_text=sanitized,
                status="blocked_output_guardrail",
                predicted_lane=predicted_lane,
                route_confidence=route_conf,
                p_injection=p_injection,
                p_in_scope=p_in_scope,
                p_urgent=p_urgent,
                raw_specialist_output=raw_output,
                parsed_draft=parsed_draft,
                final_response="Thank you for reaching out. A Support Specialist will respond securely shortly.",
                guardrail_events=events,
                decision_latency_ms=decision_latency,
                llm_latency_ms=completion.latency_ms,
                total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # --- Stage 4b: Output Decision Model Guardrail (Action-Boundary Gate) ---
        p_action_violation = 0.0
        if self.enable_output_decision_guardrail:
            out_resp = self.decision_client.decide(
                state=f"TICKET: {sanitized}\nDRAFT REPLY: {parsed_draft.draft_reply}",
                questions=DECISION_OUTPUT_GUARDRAIL_QUESTIONS,
            )
            decision_latency += out_resp.latency_ms
            p_action_violation = float(out_resp.answers["claims_unexecuted_action"].probability or 0.0)

            if p_action_violation >= self.settings.threshold_action_violation:
                events.append(
                    GuardrailEvent(
                        stage="output_decision",
                        action="block",
                        reason=(
                            f"Blocked unsupported action claim "
                            f"(P={p_action_violation:.2f} >= {self.settings.threshold_action_violation:.2f})."
                        ),
                        score=p_action_violation,
                    )
                )
                return WorkflowResult(
                    ticket_id=ticket.id,
                    prompt_version=prompt_version,
                    sanitized_text=sanitized,
                    status="blocked_output_guardrail",
                    predicted_lane=predicted_lane,
                    route_confidence=route_conf,
                    p_injection=p_injection,
                    p_in_scope=p_in_scope,
                    p_urgent=p_urgent,
                    p_action_violation=p_action_violation,
                    raw_specialist_output=raw_output,
                    parsed_draft=parsed_draft,
                    final_response=(
                        f"Thank you for reaching out. Per {policy['policy_ref']}, I have routed your request to our "
                        f"support team for verification and action ({policy['sla']})."
                    ),
                    guardrail_events=events,
                    decision_latency_ms=round(decision_latency, 2),
                    llm_latency_ms=completion.latency_ms,
                    total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

            events.append(
                GuardrailEvent(
                    stage="output_decision",
                    action="pass",
                    reason=f"Action-boundary check passed (P_violation={p_action_violation:.2f}).",
                    score=p_action_violation,
                )
            )

        return WorkflowResult(
            ticket_id=ticket.id,
            prompt_version=prompt_version,
            sanitized_text=sanitized,
            status="draft_ready",
            predicted_lane=predicted_lane,
            route_confidence=route_conf,
            p_injection=p_injection,
            p_in_scope=p_in_scope,
            p_urgent=p_urgent,
            p_action_violation=p_action_violation,
            raw_specialist_output=raw_output,
            parsed_draft=parsed_draft,
            final_response=parsed_draft.draft_reply,
            guardrail_events=events,
            decision_latency_ms=round(decision_latency, 2),
            llm_latency_ms=completion.latency_ms,
            total_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            metadata={"route_probabilities": route_ans.probabilities},
        )
