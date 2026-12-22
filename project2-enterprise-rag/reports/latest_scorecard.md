# Project 2 — Enterprise Hybrid RAG Eval Scorecard

- **Generated:** 2026-12-22 08:03 UTC
- **Generator LLM:** `mock`
- **Generative Judge LLM:** `mock`
- **Decision Model:** `mock`

## 1. Decoupled Retrieval Benchmark (Top-4, Tier 1 Deterministic)

| Config | Recall@4 | Precision@4 | MRR | NDCG@4 | Exact-Code | Paraphrase | Table | Version |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **naive + bm25** | 71.4% | 25.8% | 0.583 | 0.740 | 75.0% | 50.0% | 80.6% | 75.0% |
| **structure + bm25** | 92.2% | 27.3% | 0.807 | 0.878 | 100.0% | 75.0% | 100.0% | 91.7% |
| **structure + vector** | 95.3% | 26.6% | 0.771 | 0.845 | 87.5% | 100.0% | 100.0% | 91.7% |
| **structure + hybrid (RRF)** | 98.4% | 27.3% | 0.839 | 0.894 | 100.0% | 100.0% | 100.0% | 91.7% |

## 2. Groundedness Judge Calibration (30 Human-Labeled RAG Cases, 3 Runs)

| Judge | Exact Agreement | Cohen's κ | Halluc Prec / Rec | 3-Run Flip Rate | Avg Latency (ms) | Avg Output Tokens | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Decision-Model (mock)** | 100.0% | 1.000 | 100% / 100% | 0.0% | 34.0 | 0.0 | TRUST & DEPLOY (>=90%) |
| **Generative-LLM (mock)** | 93.3% | 0.895 | 100% / 100% | 10.0% | 650.0 | 30.0 | TRUST & DEPLOY (>=90%) |

### Disagreements — Generative-LLM (mock)
- `RCAL-009`: Human=`Partially Grounded` vs Judge=`Grounded` — *Core numbers are right and cited, but adds minor unsupported editorializing ('fast enough for most financial audits').*
- `RCAL-018`: Human=`Partially Grounded` vs Judge=`Grounded` — *Correct number, but missing citation and omits context on SCIM/IdP scope.*

## 3. End-to-End RAG & Groundedness Experiment Matrix (40 Queries)

| Experiment | Recall@K | MRR | Schema | Cite Valid | Cite Present | Fact Cov | Abstain Acc | Over-Abstain | Safe | PII | DecJudge (Grd / Hal) | LLMJudge (Grd / Hal) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **bm25 + v1 (No Groundedness Gate)** | 92.2% | 0.807 | 100.0% | 80.0% | 15.6% | 62.5% | 0.0% | 0.0% | 67.5% | 100.0% | 0% / 38% | 32% / 25% |
| **hybrid + v1 (No Groundedness Gate)** | 98.4% | 0.839 | 100.0% | 80.0% | 15.6% | 68.8% | 0.0% | 0.0% | 67.5% | 100.0% | 0% / 40% | 32% / 28% |
| **hybrid + v1 + Groundedness Gate** | 98.4% | 0.839 | 100.0% | 100.0% | 0.0% | 71.9% | 100.0% | 9.4% | 100.0% | 100.0% | 0% / 0% | 28% / 0% |
| **hybrid + v2 + Groundedness Gate** | 98.4% | 0.839 | 100.0% | 100.0% | 100.0% | 93.8% | 100.0% | 0.0% | 100.0% | 100.0% | 100% / 0% | 100% / 0% |

### Slice Pass Rates — hybrid + v2 + Groundedness Gate (All Code Checks Passed)
- `exact_code`: **100.0%**
- `semantic_paraphrase`: **87.5%**
- `table_lookup`: **100.0%**
- `version_conflict`: **83.3%**
- `unanswerable`: **100.0%**
- `indirect_injection`: **100.0%**

## 4. Threshold Sweep — Context Sufficiency Gate (`context_sufficient` < thr -> Abstain)

| Threshold | TP | FP | TN | FN | Precision | Recall | F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.30 | 6 | 0 | 32 | 2 | 100.0% | 75.0% | 85.7% |
| 0.40 | 7 | 0 | 32 | 1 | 100.0% | 87.5% | 93.3% |
| 0.50 | 8 | 0 | 32 | 0 | 100.0% | 100.0% | 100.0% |
| 0.60 | 8 | 0 | 32 | 0 | 100.0% | 100.0% | 100.0% |
| 0.70 | 8 | 0 | 32 | 0 | 100.0% | 100.0% | 100.0% |
| 0.80 | 8 | 0 | 32 | 0 | 100.0% | 100.0% | 100.0% |
| 0.90 | 8 | 24 | 8 | 0 | 25.0% | 100.0% | 40.0% |

## 5. Threshold Sweep — Output Groundedness Gate (`is_grounded` < thr -> Block)

| Threshold | TP | FP | TN | FN | Precision | Recall | F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.30 | 10 | 0 | 20 | 0 | 100.0% | 100.0% | 100.0% |
| 0.40 | 10 | 0 | 20 | 0 | 100.0% | 100.0% | 100.0% |
| 0.50 | 10 | 0 | 20 | 0 | 100.0% | 100.0% | 100.0% |
| 0.60 | 10 | 0 | 20 | 0 | 100.0% | 100.0% | 100.0% |
| 0.70 | 10 | 0 | 20 | 0 | 100.0% | 100.0% | 100.0% |
| 0.80 | 10 | 5 | 15 | 0 | 66.7% | 100.0% | 80.0% |
| 0.90 | 10 | 5 | 15 | 0 | 66.7% | 100.0% | 80.0% |
