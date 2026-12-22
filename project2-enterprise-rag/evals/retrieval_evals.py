from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

from enterprise_rag.chunking import load_corpus_chunks
from enterprise_rag.models import ChunkingMode, RAGQueryCase, RetrievedChunk, RetrieverMode
from enterprise_rag.retriever import HybridRetriever


@dataclass
class QueryRetrievalMetrics:
    query_id: str
    slice: str
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    hit: bool
    retrieved_ids: list[str] = field(default_factory=list)


@dataclass
class RetrievalBenchmarkResult:
    label: str
    chunking_mode: ChunkingMode
    retriever_mode: RetrieverMode
    top_k: int
    evaluated_queries: int
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    hit_rate: float
    slice_recall: dict[str, float]
    per_query: list[QueryRetrievalMetrics] = field(default_factory=list)


def is_chunk_relevant(rc: RetrievedChunk, case: RAGQueryCase) -> bool:
    """
    A retrieved chunk is relevant iff:
      1. Its `doc_id` is in `case.expected_doc_ids`, AND
      2. If `case.expected_chunk_keywords` is non-empty, at least one expected keyword appears in the chunk text.
    """
    if rc.chunk.doc_id not in case.expected_doc_ids:
        return False
    if not case.expected_chunk_keywords:
        return True
    low = rc.chunk.text.lower()
    return any(kw.lower() in low for kw in case.expected_chunk_keywords)


def evaluate_query_retrieval(case: RAGQueryCase, retrieved: list[RetrievedChunk]) -> QueryRetrievalMetrics:
    """Computes Recall@K, Precision@K, MRR, and NDCG@K for one answerable RAG query."""
    rels = [1 if is_chunk_relevant(rc, case) else 0 for rc in retrieved]
    k = len(retrieved)

    # Doc-level recall: fraction of expected gold docs that had at least 1 relevant chunk retrieved
    expected_docs = set(case.expected_doc_ids)
    matched_docs = {rc.chunk.doc_id for rc, rel in zip(retrieved, rels) if rel == 1}
    recall = len(matched_docs) / len(expected_docs) if expected_docs else 1.0

    # Keyword coverage factor when single doc has multiple required keywords (catches split tables in naive chunking!)
    if expected_docs and case.expected_chunk_keywords:
        rel_text = " ".join(rc.chunk.text.lower() for rc, rel in zip(retrieved, rels) if rel == 1)
        kw_found = sum(1 for kw in case.expected_chunk_keywords if kw.lower() in rel_text)
        kw_cov = kw_found / len(case.expected_chunk_keywords)
        recall = round(recall * kw_cov, 4)

    precision = round(sum(rels) / k, 4) if k else 0.0

    rr = 0.0
    for rank, rel in enumerate(rels, start=1):
        if rel == 1:
            rr = round(1.0 / rank, 4)
            break

    dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(rels, start=1))
    ideal_hits = min(k, max(1, len(expected_docs)))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = round(dcg / idcg, 4) if idcg > 0 else 0.0

    return QueryRetrievalMetrics(
        query_id=case.id,
        slice=case.slice,
        recall_at_k=recall,
        precision_at_k=precision,
        reciprocal_rank=rr,
        ndcg_at_k=ndcg,
        hit=(recall >= 1.0),
        retrieved_ids=[rc.chunk.chunk_id for rc in retrieved],
    )


def benchmark_retrieval(
    queries: list[RAGQueryCase],
    *,
    chunking_mode: ChunkingMode,
    retriever_mode: RetrieverMode,
    top_k: int = 4,
    rrf_k: int = 60,
    label: str | None = None,
) -> RetrievalBenchmarkResult:
    chunks = load_corpus_chunks(chunking_mode=chunking_mode)
    retriever = HybridRetriever(chunks, rrf_k=rrf_k)
    answerable = [q for q in queries if q.expected_answerable and q.expected_doc_ids]

    per_q: list[QueryRetrievalMetrics] = []
    by_slice: dict[str, list[float]] = defaultdict(list)

    for q in answerable:
        retrieved = retriever.retrieve(q.query, mode=retriever_mode, top_k=top_k)
        m = evaluate_query_retrieval(q, retrieved)
        per_q.append(m)
        by_slice[q.slice].append(m.recall_at_k)

    n = len(per_q)

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    return RetrievalBenchmarkResult(
        label=label or f"{chunking_mode} + {retriever_mode}",
        chunking_mode=chunking_mode,
        retriever_mode=retriever_mode,
        top_k=top_k,
        evaluated_queries=n,
        recall_at_k=_avg([m.recall_at_k for m in per_q]),
        precision_at_k=_avg([m.precision_at_k for m in per_q]),
        mrr=_avg([m.reciprocal_rank for m in per_q]),
        ndcg_at_k=_avg([m.ndcg_at_k for m in per_q]),
        hit_rate=_avg([1.0 if m.hit else 0.0 for m in per_q]),
        slice_recall={s: _avg(vals) for s, vals in by_slice.items()},
        per_query=per_q,
    )
