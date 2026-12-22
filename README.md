# EvalTestProject — Hands-On AI Evals & Azure Decision Models Lab

A progressive, hands-on engineering lab for mastering **production AI Evaluations (Evals)**, **Guardrails**, **Judge Calibration**, and **System-One Decision Models** (**Jev** by TypeSafe AI / **Microsoft-Decision-1.1** hosted in **Azure AI Foundry**).

Grounded in:
- **Aish Reganti** — *Give Me 30 Minutes, I'll Give You 10+ Years of AI Engineering Knowledge* & *The Old Way of Building AI Projects Won't Get You Hired in 2027*
- **LevelUp Labs** — *The AI Builder's Handbook* (Part 3: *The Evaluation Core*, Ch. 6–9; *Workflow & Router Patterns*, Ch. 11; *Retrieval*, Ch. 13; *Observability & Agents*, Ch. 10, 12, 16)
- **Azure AI Foundry System-One Decisions API** (`/providers/microsoft/v1/systemone`)

> **Shared Metrics Reference:** New to Precision, Recall, F1, Cohen's κ, Threshold Sweeps, or Flip Rate? Start with [EVAL_METRICS_GUIDE.md](./EVAL_METRICS_GUIDE.md).

---

## Projects & What Each Project Teaches

| # | Project | Status | What You Will Learn |
| :---: | :--- | :---: | :--- |
| **1** | **[Project 1 — FinOps Support Desk](./project1-support-desk/README.md)** | **Active** | **Foundations of AI Evals, Guardrails & Router Workflows:** Building a 4-stage Router + Specialist workflow; using Azure `Decision-1.1` (`noul` / `choice` / `score`) for prompt-injection blocking, scope filtering, confidence-based human fallback, and action-boundary guardrails; separating Tier 1 deterministic Code Evals (`$0`) from Tier 2 semantic Judges; calibrating AI Judges against human labels (`≥90%` agreement, Cohen's κ, 3-run flip rate); sweeping `0..1` probability thresholds (FP vs. FN); running automated CI/CD quality gates; and operating the post-production **CC/CD** loop. |
| **2** | **[Project 2 — Enterprise Hybrid RAG & Groundedness Lab](./project2-enterprise-rag/README.md)** | **Active** | **Document Intelligence, Hybrid Retrieval & Groundedness Evals:** Structure-aware vs. naive chunking (preserving Markdown tables and document effective dates); Hybrid Search (**BM25 + Vector + Reciprocal Rank Fusion**); defending against **indirect prompt injections** hidden inside retrieved documents; **decoupling Retrieval Evals** (`Recall@K`, `Precision@K`, `MRR`, `NDCG@K`) from **Generation Evals** (`Faithfulness`, deterministic `Citation Validity`, `Abstention`); and using Azure `Decision-1.1` as a pre-LLM **Context-Sufficiency Gate** and post-LLM **Groundedness Gate**. |
| **3** | **Project 3 — Multi-Step Tool-Using Agent (`project3-tool-agent`)** | Planned | **Agentic Trajectory Evals, State Verification & Pre-Write Safety:** Building a stateful multi-turn agent (`τ-bench`-style mock tools for refunds/bookings); validating tool-call schemas and loop prevention; **DB state-diff ground-truth evals** (did the backend end up in the exact right state?); OpenTelemetry tracing (**Traces → Evals**); and using a Decision Model as a real-time **pre-execution approval gate** before any write tool runs. |
| **4** | **Project 4 — Model Selection & Cost-Latency Pareto Lab (`project4-model-pareto`)** | Planned | **Data-Driven Model Selection ("Your Evals Beat Any Benchmark"):** Running the exact same eval harness across Frontier LLMs, Small Open-Weight Models (quantized/local), and System-One Decision Models to build a **Quality vs. P95 Latency vs. $/1K Requests** Pareto frontier—turning model upgrades and sovereign-AI tradeoffs from guesswork into measurable experiments. |

---

## Quick Navigation

- **Start Project 1 (Support Desk Evals & Guardrails):** [`project1-support-desk/README.md`](./project1-support-desk/README.md)
- **Start Project 2 (Enterprise Hybrid RAG & Groundedness):** [`project2-enterprise-rag/README.md`](./project2-enterprise-rag/README.md)
- **Eval Metrics Cheat Sheet:** [`EVAL_METRICS_GUIDE.md`](./EVAL_METRICS_GUIDE.md)
- **Automated CI/CD Quality Gate Workflow:** [`.github/workflows/ai-evals.yml`](./.github/workflows/ai-evals.yml)
