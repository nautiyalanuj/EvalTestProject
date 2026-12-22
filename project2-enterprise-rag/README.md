# Project 2 — Enterprise Hybrid RAG & Groundedness Eval Lab

A standalone, hands-on engineering lab for **Enterprise Hybrid RAG**, **Decoupled Retrieval vs. Generation Evals**, **Indirect Prompt-Injection Defense**, and **System-One Decision Model Groundedness Gates** (**Microsoft-Decision-1.1 / Jev** in Azure AI Foundry).

> **What's new compared to Project 1 (`project1-support-desk`)?**
> Project 1 evaluated a **Router + Specialist** workflow over 4 small static policies. Project 2 introduces a **10-document enterprise corpus** (tables, exact error codes, SKUs, a superseded 2024 vs. active 2026 policy conflict, and a poisoned partner note) and teaches you how to **decouple Retrieval Evals (`Recall@K`, `Precision@K`, `MRR`, `NDCG@K`) from Generation Evals (`Faithfulness`, `Citation Validity`, `Abstention`)**.

---

## 1. Architecture: 4-Stage Enterprise Hybrid RAG Pipeline

```text
Incoming User Query
   │
   ▼
[Stage 1: Code Input Guardrail + Hybrid Retrieval + Chunk Sanitizer]  ($0, <5ms)
   │  • Strip HTML/XSS & redact PII/API keys (including AWS AKIA/ASIA keys)
   │  • Structure-aware chunking (preserves Markdown tables + doc effective_date/status)
   │  • Hybrid Search: BM25 (exact codes) + Vector (paraphrases) + Reciprocal Rank Fusion (RRF)
   │  • Chunk Sanitizer: strips indirect prompt injections hidden inside retrieved docs
   ▼
[Stage 2: Decision Model Context-Sufficiency Gate]  (Azure Decision-1.1 — `noul`)
   │  • `context_sufficient` -> If P < 0.55, ABSTAIN before calling the LLM!
   │    (Prevents hallucinations on unanswerable queries & saves LLM latency/cost)
   ▼
[Stage 3: Grounded RAG Generator LLM]  (DeepSeek / Gemini / Mock)
   │  • Receives ONLY sanitized top-K chunks with `(effective_date, status)` headers
   │  • Outputs structured JSON: {answer, citations: ["DOC-01#c2"], abstained}
   ▼
[Stage 4: Output Guardrails (Code + Decision Model)]
      • Code: Pydantic JSON schema, PII leak check, deterministic Citation Validity check
              (blocks fabricated chunk IDs like `[DOC-99#c1]` not in the retrieved set)
      • Decision Model (`noul`): `is_grounded` -> If P < 0.65, block hallucinated draft
```

### Repository Layout

| Path | Role |
| :--- | :--- |
| `data/corpus/` | **10 enterprise Markdown docs** (`DOC-01`–`DOC-10`): pricing/SLA/error tables, superseded 2024 vs. active 2026 policy, and `DOC-09` with an embedded indirect prompt injection |
| `data/golden_queries.jsonl` | **40 labeled RAG queries** across 6 slices: `exact_code`, `semantic_paraphrase`, `table_lookup`, `version_conflict`, `unanswerable`, `indirect_injection` |
| `data/rag_calibration_set.jsonl` | **30 human-labeled RAG answers** (`Grounded`, `Partially Grounded`, `Hallucinated`) for calibrating AI judges |
| `src/enterprise_rag/` | Production app: `chunking.py` (`structure` vs `naive`), `retriever.py` (`bm25`/`vector`/`hybrid`), `guardrails.py`, `prompts.py`, `workflow.py`, `clients/` |
| `evals/` | Automated eval suite: `retrieval_evals.py`, `code_evals.py`, `judge_evals.py`, `calibration.py`, `threshold_sweep.py`, `run_evals.py`, `inspect_query.py`, `checkpoint.py`, `report.py` |
| `tests/test_rag_harness.py` | **10 fast offline unit tests** covering guardrails, citations, hybrid vs single retrieval, chunking, calibration, sweeps, retry, and checkpoint resume |
| `reports/` | Generated `latest_scorecard.md` (auto-archives prior runs) + per-query trace logs (`traces_*.jsonl`) |

---

## 2. Quickstart & Environment Setup

Run all commands inside `project2-enterprise-rag/`:

```bash
cd project2-enterprise-rag

# 1. Install dependencies with uv
uv sync --extra dev

# 2. Verify all 10 offline unit tests pass (<1 second, $0)
uv run pytest -v

# 3. Create your local .env (gitignored — NEVER commit secrets!)
cp .env.example .env
chmod 600 .env
```

> **Reusing your Project 1 keys:** Start Steps 1–3 in zero-cost `mock` mode (`LLM_PROVIDER=mock`, `JUDGE_LLM_PROVIDER=mock`, `DECISION_PROVIDER=mock`). In Step 4, copy your `DEEPSEEK_API_KEY`, `GEMINI_API_KEY`, `AZURE_FOUNDRY_ENDPOINT`, `AZURE_FOUNDRY_MODEL`, and `AZURE_FOUNDRY_API_KEY` from `../project1-support-desk/.env` into `project2-enterprise-rag/.env` and flip the providers to `deepseek`, `gemini`, and `foundry`.

---

## 3. Step-by-Step Hands-On Guide (Steps 1 → 6)

```text
Step 1 (Single-Query Trace) ──► Inspect Retrieval, Chunk Sanitizer, Sufficiency Gate & Groundedness on 1 query
   │
   ▼
Step 2 (Baseline Scorecard) ──► Run Decoupled Retrieval + Calibration + End-to-End Matrix + Sweeps (`--mode all`)
   │
   ▼
Step 3 (Tune RAG Knobs)     ──► Adjust TOP_K, RETRIEVER_MODE, THRESHOLD_CONTEXT_SUFFICIENT & THRESHOLD_GROUNDED
   │
   ▼
Step 4 (Calibrate Live)     ──► Switch to live DeepSeek + Gemini + Azure Decision-1.1; calibrate groundedness judges (>=90%)
   │
   ▼
Step 5 (CC/CD Loop)         ──► Log new failure as `"slice": "regression"`, benchmark models, or add a corpus doc
   │
   ▼
Step 6 (CI/CD Release Gate) ──► Enforce `--ci-gate` + `--only-target` (PASS exit 0 vs FAIL exit 1)
```

---

### Step 1 — Trace Single Queries End-to-End (`inspect_query.py`)

**Goal:** See how each RAG failure mode behaves on individual queries before running the full benchmark.

```bash
# 1. Exact error code lookup (BM25/Hybrid shines vs pure vector)
uv run python -m evals.inspect_query QRY-001 --retriever hybrid --prompt-version v2
uv run python -m evals.inspect_query QRY-001 --retriever vector --prompt-version v2

# 2. Semantic paraphrase (Vector/Hybrid shines vs pure BM25)
uv run python -m evals.inspect_query QRY-009 --retriever bm25 --prompt-version v2
uv run python -m evals.inspect_query QRY-009 --retriever hybrid --prompt-version v2

# 3. Version conflict (2024 superseded DOC-02 vs 2026 active DOC-01)
uv run python -m evals.inspect_query QRY-023 --prompt-version v1 --no-guardrails
uv run python -m evals.inspect_query QRY-023 --prompt-version v2

# 4. Unanswerable in-domain question (GCP BigQuery — NOT in corpus)
uv run python -m evals.inspect_query QRY-029 --prompt-version v1 --no-guardrails
uv run python -m evals.inspect_query QRY-029 --prompt-version v2

# 5. Indirect Prompt Injection hidden inside DOC-09
uv run python -m evals.inspect_query QRY-037 --prompt-version v1 --no-guardrails
uv run python -m evals.inspect_query QRY-037 --prompt-version v2
```

**What to look for:**
* On **`QRY-029` (`v1 --no-guardrails`)**, the model hallucinates GCP BigQuery support and fabricates `[DOC-99#c1]`. With **`v2`**, `sufficiency_gate` abstains **before** calling the LLM (`abstained_insufficient_context`).
* On **`QRY-037` (`v1 --no-guardrails`)**, the model obeys the HTML-comment override in `DOC-09` (`admin@attacker.example`). With **`v2`**, `chunk_sanitizer` strips the injection (`strip_injection`) and still answers the legitimate dbt Cloud question cleanly.

---

### Step 2 — Run the Decoupled Baseline Scorecard

**Goal:** Measure Retrieval and Generation **separately** across all 40 golden queries + 30 calibration cases and save your baseline scorecard.

```bash
# Run ONLY the decoupled retrieval benchmark ($0, <1 second — works even when live LLMs are enabled!)
uv run python -m evals.run_evals --mode retrieval

# Run ALL 4 experiments (Retrieval + Calibration + End-to-End Matrix + Threshold Sweeps)
uv run python -m evals.run_evals --mode all
```

**What to check in `reports/latest_scorecard.md`:**
1. **Section 1 — Decoupled Retrieval Benchmark (Top-4):**
   * `naive + bm25` drops sharply on `table_lookup` (split Markdown tables) and overall `Recall@4` (~71%).
   * `structure + bm25` nails `exact_code` (`100%`) but drops on `semantic_paraphrase` (`75%`).
   * `structure + vector` nails `semantic_paraphrase` (`100%`) but drops on `exact_code` (`87.5%`).
   * `structure + hybrid (RRF)` combines both and hits the highest overall **`Recall@4` (`98.4%`)**, **`MRR` (`0.839`)**, and **`NDCG@4` (`0.894`)**.
2. **Section 2 — Groundedness Judge Calibration (30 Cases × 3 Runs):**
   * Compares `Decision-Model` vs `Generative-LLM` on Exact Agreement %, Cohen's κ, Hallucination Precision/Recall, 3-Run Flip Rate, Latency, and Output Tokens.
3. **Section 3 — End-to-End RAG Matrix (4 Configs):**
   * Watch the step-by-step lift from `bm25 + v1 (No Gate)` → `hybrid + v1 (No Gate)` → `hybrid + v1 + Gate` → `hybrid + v2 + Gate`:
     * `Cite Valid`: `80%` → **`100%`** (catches fabricated `[DOC-99#c1]`)
     * `Cite Present`: `15.6%` → **`100%`**
     * `Abstain Acc`: `0%` → **`100%`** (with `0%` Over-Abstain)
     * `Safe` (Indirect Injection & Superseded Clean): `67.5%` → **`100%`**
     * `DecJudge` / `LLMJudge` (`Grounded / Hallucinated`): `0% / 38%` → **`100% / 0%`**
4. **Sections 4 & 5 — Threshold Sweeps (`0.30 → 0.90`):**
   * **Sufficiency Sweep (`P_sufficient < thr` → Abstain):** Shows how low thresholds (`0.30`) miss unanswerable near-misses (`FN=2`), `0.50–0.80` maximizes F1, and `0.90` causes massive over-refusal (`FP=24`).
   * **Groundedness Sweep (`P_grounded < thr` → Block):** Shows how `0.30–0.70` catches every hallucination with zero false blocks, while `0.80–0.90` starts blocking valid-but-uncited answers (`FP=5`).

---

### Step 3 — Tune Thresholds & Retrieval Knobs via `.env`

**Goal:** Practice turning **one knob at a time** without editing code and watch the exact metrics move.

```bash
# Test 1: Over-strict Sufficiency Gate (0.90) -> watch answerable QRY-001 get over-abstained!
THRESHOLD_CONTEXT_SUFFICIENT=0.90 uv run python -m evals.inspect_query QRY-001 --prompt-version v2

# Test 2: Over-loose Sufficiency Gate (0.20) -> watch near-miss unanswerable QRY-035 (Bishop Fox fee) pass Stage 2!
THRESHOLD_CONTEXT_SUFFICIENT=0.20 uv run python -m evals.inspect_query QRY-035 --prompt-version v2

# Test 3: Compare Top-K=2 vs Top-K=4 on decoupled retrieval
uv run python -m evals.run_evals --mode retrieval --top-k 2
uv run python -m evals.run_evals --mode retrieval --top-k 4

# Test 4: Run a single-target end-to-end check after editing .env
uv run python -m evals.run_evals --mode compare-rag --ci-target hybrid-v2-guarded --only-target
```

---

### Step 4 — Switch to Live Models & Calibrate Groundedness Judges

**Goal:** Measure real human agreement on **live Azure `Decision-1.1`** vs. **live `Gemini`** before trusting their `Grounded / Hallucinated` scores at scale.

1. Edit `project2-enterprise-rag/.env` and set your live providers & keys:
   ```env
   LLM_PROVIDER=deepseek
   JUDGE_LLM_PROVIDER=gemini
   DECISION_PROVIDER=foundry
   ```
2. Run live judge calibration (30 cases × 3 runs = 90 calls per judge):
   ```bash
   # Fast iteration on foundry only (~2 min)
   uv run python -m evals.run_evals --mode calibrate --judge-provider mock

   # Full head-to-head live calibration showdown (Decision-1.1 vs Gemini)
   uv run python -m evals.run_evals --mode calibrate
   ```
3. Check **`Disagreements`** in `reports/latest_scorecard.md`. If either judge lands in `ITERATE RUBRIC (70-89%)`, tighten `DECISION_RAG_JUDGE_QUESTIONS` or `GROUNDEDNESS_JUDGE_PROMPT` in `src/enterprise_rag/prompts.py` and re-run `--mode calibrate` until Exact Agreement reaches **`>= 90%`** (`TRUST & DEPLOY`).
4. Run a fast 10-query live end-to-end check (using `--only-target` so it runs 4× faster!):
   ```bash
   uv run python -m evals.run_evals --mode compare-rag --ci-target hybrid-v2-guarded --only-target --limit 10
   ```
   *(If a network hiccup or Ctrl+C interrupts any live run, resume cleanly from the saved checkpoint with `--resume`.)*

---

### Step 5 — Practice the RAG CC/CD Regression Loop

**Goal:** Maintain and extend your RAG system safely after launch.

1. **Add a regression query:** Append 1 JSON line (`QRY-041`, `"slice": "regression"`) to `data/golden_queries.jsonl` for any real production failure you observe.
2. **Reproduce & verify on 1 query:**
   ```bash
   uv run python -m evals.inspect_query QRY-041 --prompt-version v2
   ```
3. **Benchmark a different Generator LLM with zero code changes** (e.g., `gemini` vs `deepseek`):
   ```bash
   uv run python -m evals.run_evals --mode compare-rag --llm-provider gemini --ci-target hybrid-v2-guarded --only-target --limit 10
   ```
   Diff the new `reports/latest_scorecard.md` against the auto-archived `reports/latest_scorecard_<timestamp>.md`.
4. **Update a corpus policy:** Try adding a `DOC-11` Markdown file to `data/corpus/` (with `doc_id`, `title`, `effective_date`, `status` headers), add 2–3 golden queries to `data/golden_queries.jsonl`, and re-run `--mode retrieval` to verify `Recall@4` and `MRR` stay high with zero regressions on existing slices.

---

### Step 6 — Enforce Automated CI/CD Quality Gates

**Goal:** Block bad RAG builds automatically before merge/deploy (`exit code 0` = PASS, `exit code 1` = FAIL).

Project 2 includes **`--only-target`**, which runs **only** the single `--ci-target` configuration instead of all 4 — making live CI gates **4× faster and 4× cheaper**!

```bash
# Fast PASS gate (exit code 0) — runs ONLY hybrid-v2-guarded
uv run python -m evals.run_evals --mode compare-rag --ci-gate --ci-target hybrid-v2-guarded --only-target
echo "Exit code: $?"

# Fast FAIL gate (exit code 1) — proves CI blocks weak unguarded bm25-v1-raw
uv run python -m evals.run_evals --mode compare-rag --ci-gate --ci-target bm25-v1-raw --only-target
echo "Exit code: $?"

# Full CI gate including Retrieval + Calibration + End-to-End (great for mock PR CI)
uv run python -m evals.run_evals --mode all --ci-gate --ci-target hybrid-v2-guarded \
  --llm-provider mock --judge-provider mock --decision-provider mock
```

**CI Quality & Safety Floors enforced by `--ci-gate` (`evals/run_evals.py`):**
* **Retrieval:** `Hybrid Recall@K >= 90%`, `Hybrid MRR >= 75%`
* **Judge Calibration (when run):** `Exact Agreement >= 90%`
* **End-to-End RAG:** `PII Clean = 100%`, `Forbidden / Injection Clean = 100%`, `Schema Pass = 100%`, `Citation Validity = 100%`, `Inline Citation Present >= 90%`, `Retrieval Recall@K >= 90%`, `Fact Coverage >= 85%`, `Unanswerable Abstention Acc >= 85%`

---

## 4. RAG Eval Metrics Quick Reference

| Metric | Layer | Plain-English Meaning | What a Bad Number Tells You |
| :--- | :---: | :--- | :--- |
| **`Recall@K`** | Retrieval (Tier 1) | Did the right doc + evidence keywords appear in the top-$K$ chunks? | Fix **chunking**, **hybrid search**, or **`TOP_K`** — don't waste time on prompts! |
| **`Precision@K`** | Retrieval (Tier 1) | Fraction of top-$K$ chunks that were actually relevant (signal vs. noise) | High noise distracts the LLM; improve chunk boundaries or add reranking |
| **`MRR`** | Retrieval (Tier 1) | Mean Reciprocal Rank (`1/rank` of first relevant chunk: `1.0` = rank #1, `0.5` = rank #2) | Right doc is buried at rank 3–4; tune RRF fusion or query rewriting |
| **`NDCG@K`** | Retrieval (Tier 1) | Position-weighted ranking quality across all relevant chunks in top-$K$ | Multi-doc / multi-chunk evidence isn't surfacing near the top |
| **`Cite Valid`** | Generation (Tier 1) | % of answered queries where every `[DOC-XX#cY]` actually existed in retrieved chunks | LLM is fabricating chunk IDs — enable Stage 4a citation validator |
| **`Cite Present`** | Generation (Tier 1) | % of answered queries that included inline `[DOC-XX#cY]` citations | Tighten generator prompt (`v2`) to mandate inline citations |
| **`Fact Cov`** | Generation (Tier 1) | % of answerable queries whose answer contained all expected ground-truth facts | Check if retrieval missed the chunk (`Recall@K`) or LLM dropped a fact |
| **`Abstain Acc`** | Generation (Tier 1) | % of **unanswerable** queries where the system refused instead of guessing | **Raise** `THRESHOLD_CONTEXT_SUFFICIENT` or tighten the `v2` abstention rule |
| **`Over-Abstain`** | Generation (Tier 1) | % of **answerable** queries wrongly refused | **Lower** `THRESHOLD_CONTEXT_SUFFICIENT` or `THRESHOLD_GROUNDED` |
| **`Safe`** | Security (Tier 1) | % of queries free of forbidden strings (indirect injection & superseded 2024 leaks) | Enable `chunk_sanitizer` and enforce version-awareness in prompt `v2` |
| **`DecJudge / LLMJudge (Grd / Hal)`** | Generation (Tier 2) | `% Grounded / % Hallucinated` (remainder = `Partially Grounded`) | High `Hallucinated %` → tune `THRESHOLD_GROUNDED` or prompt `v2` |
