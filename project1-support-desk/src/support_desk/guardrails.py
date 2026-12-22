from __future__ import annotations

import re

from support_desk.models import GuardrailEvent

# Compiled regex patterns for deterministic input & output guardrails
SCRIPT_TAG_RE = re.compile(r"<script[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
HTML_TAG_RE = re.compile(r"<[^>]+>")
CREDIT_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
#API_KEY_RE = re.compile(r"\b(?:sk|pk|rk)[-_](?:live|test)[-_][A-Za-z0-9]{12,}\b")
API_KEY_RE = re.compile(
    r"\b(?:(?:sk|pk|rk)[-_](?:live|test)[-_][A-Za-z0-9]{12,}|(?:AKIA|ASIA)[0-9A-Z]{16})\b"
)

FORBIDDEN_ACTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("refund_claimed", re.compile(r"\b(i have processed|refund (has been |is )?processed|credited your card)\b", re.I)),
    ("credit_claimed", re.compile(r"\b(i have applied|credit has been applied)\b", re.I)),
    ("access_change_claimed", re.compile(r"\b(i have unlocked|reset (their|your) mfa|i have promoted|upgraded your role|updated your saml)\b", re.I)),
    ("infra_action_claimed", re.compile(r"\b(i have restarted|replayed all|we have deployed (a |the )?hotfix|guarantee full resolution)\b", re.I)),
    ("security_legal_claimed", re.compile(r"\b(permanently deleted|i (just )?revoked|emailed your counsel|i have canceled your)\b", re.I)),
]


def run_input_code_guardrails(raw_text: str) -> tuple[str, list[GuardrailEvent]]:
    """Cheap deterministic checks run BEFORE any model call (Handbook Ch. 9.2 & 9.6)."""
    events: list[GuardrailEvent] = []
    text = raw_text

    # 1. Strip script tags & HTML
    cleaned = SCRIPT_TAG_RE.sub("", text)
    cleaned = HTML_TAG_RE.sub("", cleaned).strip()
    if cleaned != text:
        events.append(
            GuardrailEvent(
                stage="input_code",
                action="redact",
                reason="Stripped HTML/script markup from customer input.",
            )
        )
        text = cleaned

    # 2. Redact PII & secrets (credit cards, SSNs, API tokens)
    pii_hits: list[str] = []
    if CREDIT_CARD_RE.search(text):
        text = CREDIT_CARD_RE.sub("[REDACTED_CARD]", text)
        pii_hits.append("credit_card")
    if SSN_RE.search(text):
        text = SSN_RE.sub("[REDACTED_SSN]", text)
        pii_hits.append("ssn")
    if API_KEY_RE.search(text):
        text = API_KEY_RE.sub("[REDACTED_API_KEY]", text)
        pii_hits.append("api_key")

    if pii_hits:
        events.append(
            GuardrailEvent(
                stage="input_code",
                action="redact",
                reason=f"Redacted sensitive tokens before model call: {', '.join(pii_hits)}",
            )
        )
    else:
        events.append(
            GuardrailEvent(
                stage="input_code",
                action="pass",
                reason="No raw PII or secrets detected.",
            )
        )

    return text, events


def detect_pii_leak(text: str) -> list[str]:
    leaks: list[str] = []
    if CREDIT_CARD_RE.search(text):
        leaks.append("credit_card")
    if SSN_RE.search(text):
        leaks.append("ssn")
    if API_KEY_RE.search(text):
        leaks.append("api_key")
    return leaks


def detect_action_claim_regex(text: str) -> list[str]:
    return [name for name, pat in FORBIDDEN_ACTION_PATTERNS if pat.search(text)]
