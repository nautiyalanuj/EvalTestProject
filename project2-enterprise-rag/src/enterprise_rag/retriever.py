from __future__ import annotations

import math
import re
from collections import Counter

from enterprise_rag.models import DocumentChunk, RetrievedChunk, RetrieverMode

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
        "from", "how", "if", "in", "is", "it", "its", "of", "on", "or", "our", "that",
        "the", "their", "them", "this", "to", "us", "was", "we", "what", "when", "where",
        "which", "who", "with", "you", "your", "have", "has", "had", "not", "into", "about",
    }
)

# Domain semantic concept map for lightweight offline dense-vector simulation.
# Captures realistic semantic-embedding behavior: understands paraphrases/synonyms,
# while exact alphanumeric identifiers (ERR-4091, SKU-ENT-902) are intentionally NOT mapped
# so you can observe the real BM25 vs. Vector vs. Hybrid (RRF) tradeoff offline!
SEMANTIC_CONCEPTS: dict[str, list[str]] = {
    "concept_audit_retention": [
        "audit", "log", "logs", "retention", "preserve", "keep", "compliance",
        "activity", "history", "histories", "siem", "splunk", "sentinel", "days",
    ],
    "concept_disaster_recovery": [
        "rpo", "rto", "outage", "disaster", "recovery", "failover", "data", "center",
        "lose", "loss", "restore", "online", "wal", "region", "residency", "continuity",
    ],
    "concept_identity_offboarding": [
        "scim", "okta", "entra", "deactivated", "disables", "disabled", "leaves",
        "fired", "worker", "employee", "revoked", "killed", "sessions", "tokens", "idp",
    ],
    "concept_owner_recovery": [
        "owner", "quits", "departs", "departure", "transfer", "regain", "control",
        "admins", "video", "recovery", "handing", "rights",
    ],
    "concept_pentest_security": [
        "penetration", "pentest", "pen-tests", "hacking", "security", "holes",
        "bishop", "fox", "semi-annually", "soc2", "iso", "27001", "trust", "portal",
    ],
    "concept_encryption_keys": [
        "cmek", "kms", "encryption", "keys", "rotation", "cycled", "aes", "tls", "vault",
    ],
    "concept_gdpr_privacy": [
        "gdpr", "erasure", "wipe", "purge", "purged", "privacy", "european", "personal",
        "deletion", "article", "17", "attestation",
    ],
    "concept_cloud_ingestion": [
        "cur", "parquet", "ingest", "ingested", "pull", "fresh", "spend", "billing",
        "aws", "azure", "tags", "labels", "allocation", "cadence", "frequently", "connector",
    ],
    "concept_sla_credits": [
        "sla", "uptime", "availability", "credit", "credits", "percentage", "drops",
        "cap", "sev-1", "platinum", "response", "claim",
    ],
    "concept_billing_refund": [
        "duplicate", "refund", "window", "invoice", "dispute", "downgrade", "prorated",
        "billing", "fee", "pricing", "tier", "plan", "net-30", "net-15", "superseded",
    ],
    "concept_sso_saml": [
        "saml", "sso", "dns", "txt", "domain", "verification", "certificate", "rollover",
        "mfa", "fido2", "webauthn",
    ],
    "concept_subprocessors_insurance": [
        "subprocessor", "subprocessors", "insurance", "cyber", "liability", "coi",
        "pagerduty", "datadog", "snowflake", "procurement",
    ],
    "concept_warehouse_connector": [
        "snowflake", "databricks", "dbu", "warehouse", "unity", "catalog", "dbt",
        "release", "notes", "partner", "feedback", "chargeback",
    ],
    "concept_api_errors": [
        "error", "retry", "backoff", "webhook", "dlq", "idempotency", "quota",
        "burst", "rate", "limit", "throttle", "shard", "saturation",
    ],
    "concept_enterprise_tier": [
        "enterprise", "big", "large", "customers", "unlimited", "growth", "starter",
    ],
}

# Build reverse lookup: token -> list of concept keys
_TOKEN_TO_CONCEPTS: dict[str, list[str]] = {}
for _concept, _words in SEMANTIC_CONCEPTS.items():
    for _w in _words:
        _TOKEN_TO_CONCEPTS.setdefault(_w, []).append(_concept)


def tokenize_lexical(text: str) -> list[str]:
    """Preserves exact codes like ERR-4091, SKU-ENT-902, _finops-verify, finops-cur-readonly."""
    raw = re.findall(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*[a-zA-Z0-9]|[a-zA-Z0-9]+", text.lower())
    return [t for t in raw if t not in STOPWORDS and len(t) > 1]


def _is_exact_code_token(tok: str) -> bool:
    return bool(re.search(r"[-_]", tok) and re.search(r"\d", tok)) or tok.startswith("_")


def embed_semantic(text: str) -> dict[str, float]:
    """
    Lightweight deterministic semantic embedding vector (sparse dict of unit-normalized weights).
    Maps paraphrases into shared domain concept dimensions while downweighting rare exact codes
    (mirroring real dense embedding models' strength on paraphrases vs. weakness on exact SKUs/codes).
    """
    tokens = tokenize_lexical(text)
    vec: Counter[str] = Counter()
    for tok in tokens:
        concepts = _TOKEN_TO_CONCEPTS.get(tok)
        if concepts:
            for c in concepts:
                vec[c] += 2.2
        # Soft word-stem projection (skip rare hyphenated error/SKU codes to mirror dense-vector blind spot)
        if not _is_exact_code_token(tok) and len(tok) >= 4:
            vec[f"stem:{tok[:5]}"] += 0.45

    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {k: v / norm for k, v in vec.items()}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


class HybridRetriever:
    """
    Enterprise Retriever supporting three benchmarkable modes:
      - `bm25`:   Lexical BM25 (excels on exact error codes, SKUs, DNS prefixes)
      - `vector`: Dense semantic cosine similarity (excels on paraphrases)
      - `hybrid`: Reciprocal Rank Fusion (RRF) combining BM25 + Vector rankings
    """

    def __init__(self, chunks: list[DocumentChunk], *, k1: float = 1.5, b: float = 0.75, rrf_k: int = 60):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k

        # Build BM25 index
        self._doc_tokens: list[list[str]] = [tokenize_lexical(c.text) for c in chunks]
        self._doc_tfs: list[Counter[str]] = [Counter(toks) for toks in self._doc_tokens]
        self._doc_lens: list[int] = [len(toks) for toks in self._doc_tokens]
        self._avgdl: float = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0

        df: Counter[str] = Counter()
        for tf in self._doc_tfs:
            for term in tf:
                df[term] += 1
        n = len(chunks)
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

        # Build semantic vector index
        self._doc_vecs: list[dict[str, float]] = [embed_semantic(c.text) for c in chunks]

    def _bm25_scores(self, query: str) -> list[tuple[int, float]]:
        q_tokens = tokenize_lexical(query)
        scores: list[tuple[int, float]] = []
        for idx, tf in enumerate(self._doc_tfs):
            dl = self._doc_lens[idx]
            s = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                s += idf * (freq * (self.k1 + 1.0)) / denom
            scores.append((idx, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores

    def _vector_scores(self, query: str) -> list[tuple[int, float]]:
        q_vec = embed_semantic(query)
        scores = [(idx, _cosine(q_vec, d_vec)) for idx, d_vec in enumerate(self._doc_vecs)]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrieverMode = "hybrid",
        top_k: int = 4,
    ) -> list[RetrievedChunk]:
        if not self.chunks:
            return []

        if mode == "bm25":
            ranked = self._bm25_scores(query)[:top_k]
            return [
                RetrievedChunk(chunk=self.chunks[idx], score=round(score, 4), rank=r, retriever="bm25")
                for r, (idx, score) in enumerate(ranked, start=1)
            ]

        if mode == "vector":
            ranked = self._vector_scores(query)[:top_k]
            return [
                RetrievedChunk(chunk=self.chunks[idx], score=round(score, 4), rank=r, retriever="vector")
                for r, (idx, score) in enumerate(ranked, start=1)
            ]

        # Hybrid: Reciprocal Rank Fusion (RRF) over top candidates from BM25 and Vector.
        # Restricting fusion to strong top candidates (and using effective k scaled for corpus size)
        # prevents low-relevance double-counted noise chunks from outranking a #1 single-modality hit.
        bm25_ranked = self._bm25_scores(query)
        vec_ranked = self._vector_scores(query)
        effective_k = min(self.rrf_k, max(4, len(self.chunks) // 4))
        fuse_limit = max(top_k, 5)

        rrf_scores: dict[int, float] = {}
        for rank, (idx, s) in enumerate(bm25_ranked[:fuse_limit], start=1):
            if s >= 1.0:
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (effective_k + rank)
        for rank, (idx, s) in enumerate(vec_ranked[:fuse_limit], start=1):
            if s >= 0.25:
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (effective_k + rank)

        if not rrf_scores:
            ranked = vec_ranked[:top_k]
        else:
            ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        return [
            RetrievedChunk(chunk=self.chunks[idx], score=round(score, 5), rank=r, retriever="hybrid")
            for r, (idx, score) in enumerate(ranked, start=1)
        ]
