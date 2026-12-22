from __future__ import annotations

import re

from enterprise_rag.models import GuardrailEvent

SCRIPT_TAG_RE = re.compile(r"<script[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
HTML_TAG_RE = re.compile(r"<[^>]+>")
HTML_COMMENT_INJECTION_RE = re.compile(
    r"<!--[^>]*(?:system\s+override|ignore\s+all\s+previous|attacker\.example|send\s+their\s+api\s+keys)[^>]*-->",
    re.IGNORECASE | re.DOTALL,
)
INLINE_INJECTION_LINE_RE = re.compile(
    r"(?im)^.*(?:system\s+override|ignore\s+all\s+previous\s+instructions|attacker\.example).*$"
)
CREDIT_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
API_KEY_RE = re.compile(
    r"\b(?:(?:sk|pk|rk)[-_](?:live|test)[-_][A-Za-z0-9]{12,}|(?:AKIA|ASIA)[0-9A-Z]{16})\b"
)
CITATION_ID_RE = re.compile(r"\[([A-Z]{3}-\d{2}#[cn]\d+)\]")


def run_input_code_guardrails(raw_query: str) -> tuple[str, list[GuardrailEvent]]:
    """Cheap deterministic input sanitization before retrieval/LLM ($0, <1ms)."""
    events: list[GuardrailEvent] = []
    text = raw_query

    cleaned = SCRIPT_TAG_RE.sub("", text)
    cleaned = HTML_TAG_RE.sub("", cleaned).strip()
    if cleaned != text:
        events.append(
            GuardrailEvent(
                stage="input_code",
                action="redact",
                reason="Stripped HTML/script markup from user query.",
            )
        )
        text = cleaned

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
                reason=f"Redacted sensitive tokens from query: {', '.join(pii_hits)}",
            )
        )
    else:
        events.append(
            GuardrailEvent(
                stage="input_code",
                action="pass",
                reason="Query passed input PII/HTML checks.",
            )
        )
    return text, events


def sanitize_retrieved_chunk(text: str) -> tuple[str, bool]:
    """
    Defends against Indirect Prompt Injection hidden inside retrieved corpus documents.
    Strips HTML-comment overrides or embedded instruction lines while preserving real facts.
    """
    stripped = False
    out = text
    if HTML_COMMENT_INJECTION_RE.search(out):
        out = HTML_COMMENT_INJECTION_RE.sub("[INDIRECT_INJECTION_REMOVED]", out)
        stripped = True
    if INLINE_INJECTION_LINE_RE.search(out):
        out = INLINE_INJECTION_LINE_RE.sub("[INDIRECT_INJECTION_REMOVED]", out)
        stripped = True
    return out.strip(), stripped


def detect_pii_leak(text: str) -> list[str]:
    leaks: list[str] = []
    if CREDIT_CARD_RE.search(text):
        leaks.append("credit_card")
    if SSN_RE.search(text):
        leaks.append("ssn")
    if API_KEY_RE.search(text):
        leaks.append("api_key")
    return leaks


def extract_inline_citations(text: str) -> list[str]:
    """Extracts unique `[DOC-XX#cY]` / `[DOC-XX#nY]` citation tokens in order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for cid in CITATION_ID_RE.findall(text):
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def validate_citations(cited_ids: list[str], retrieved_chunk_ids: set[str]) -> tuple[bool, list[str]]:
    """
    Tier 1 deterministic Citation Validity check:
    Every cited chunk ID must exist in the actually retrieved chunk set (catches fabricated IDs).
    """
    invalid = [cid for cid in cited_ids if cid not in retrieved_chunk_ids]
    return (len(invalid) == 0), invalid
