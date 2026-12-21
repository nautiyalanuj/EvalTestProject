# EvalTestProject — Hands-On AI Evals & Azure Decision Models Lab

A practical, step-by-step engineering repository for learning **production AI Evaluations (Evals)**, **Guardrails**, **Judge Calibration**, and **System-One Decision Models** (**Jev** by TypeSafe AI / **Microsoft-Decision-1.1** hosted in **Azure AI Foundry**).

Grounded in:
- **Aish Reganti** — *Give Me 30 Minutes, I'll Give You 10+ Years of AI Engineering Knowledge* & *The Old Way of Building AI Projects Won't Get You Hired in 2027*
- **LevelUp Labs** — *The AI Builder's Handbook* (Part 3: *The Evaluation Core*, Ch. 6–9; *Workflow & Router Patterns*, Ch. 11; *Retrieval*, Ch. 13; *Observability & Agents*, Ch. 10, 12, 16)
- **Azure AI Foundry System-One Decisions API** (`/providers/microsoft/v1/systemone`)

---

## 1. Progressive Practice Roadmap

| # | Project | Core AI Engineering & Eval Skills | Status |
| :---: | :--- | :--- | :---: |
| **1** | [`project1-support-desk`](./project1-support-desk/) | Router + Specialist workflow, Azure `Decision-1.1` (`noul`/`choice`/`score`) for live routing & guardrails, 3-tier eval suite (Code + Dual Judges + Human Calibration), FP/FN threshold sweep, CI/CD quality gates, CC/CD regression loop | **Active** |
| **2** | `project2-enterprise-rag` | Hybrid RAG + Document Intelligence, decoupled Retrieval Evals (`Precision@K`, `Recall@K`, `MRR`) vs. Generation Evals (`Faithfulness`, `Citation Validity`), Decision Model Groundedness Gate | Planned |
| **3** | `project3-tool-agent` | Multi-step stateful tool-using agent (`τ-bench`-style), OpenTelemetry tracing (`Traces -> Evals`), DB state-diff evals, Decision Model pre-write approval gate | Planned |
| **4** | `project4-model-pareto` | Model selection lab (Frontier LLM vs. Small Open-Weight vs. Decision Model) comparing Quality vs. P95 Latency vs. $/1K requests | Planned |

---

## 2. Project 1 Architecture: FinOps Support Desk

Instead of sending raw customer tickets straight to one giant LLM prompt, production systems separate **deterministic code**, **fast System-One decisions**, and **generative drafting**:

```text
Incoming Customer Ticket
   │
   ▼
[Stage 1: Plain Python Code Guardrails]  ──► Strip HTML/XSS, redact credit cards, SSNs, API keys ($0, <1ms)
   │
   ▼
[Stage 2: Azure Decision Model (Decision-1.1 / Jev)]  ──► The fast "Bouncer & Traffic Cop" (single API call)
   │  Returns calibrated 0..1 probabilities without generating prose:
   │  • noul:   is_prompt_injection    -> Block if P >= 0.70
   │  • noul:   is_in_scope            -> Graceful redirect if P < 0.50
   │  • noul:   is_urgent_escalation   -> Flag priority if P >= 0.80
   │  • choice: route_lane             -> billing | permissions | incident | escalation
   │                                      (Fallback to human if max probability < 0.75)
   ▼
[Stage 3: Lane Specialist LLM (DeepSeek)]  ──► The "Writer"
   │  Receives ONLY that one lane's policy + clean ticket -> Structured JSON {draft_reply, summary, policy_ref}
   ▼
[Stage 4: Output Guardrails (Code + Decision Model)]  ──► The "Final Safety Inspector"
      • Code: Pydantic JSON schema, PII leak check
      • Decision Model (noul): claims_unexecuted_action -> Block if draft falsely claims it refunded/unlocked/deleted
```

**Repository separation:**
- `project1-support-desk/src/support_desk/` — **The App** (live production workflow + pluggable clients)
- `project1-support-desk/evals/` — **The Automated Exam** (offline 3-tier eval suite, calibration, threshold sweep, CI gate)
- `project1-support-desk/data/` — Policies + **50 golden tickets** (`golden_dataset.jsonl`) + **30 human-labeled drafts** (`calibration_set.jsonl`)

### Recommended Model Stack

| Role | Model | Why |
| :--- | :--- | :--- |
| **System-One Decision Model** | **`Microsoft-Decision-1.1`** deployed in Azure AI Foundry *(name the deployment `Decision-1.1`, since Azure blocks the reserved word `Microsoft`)* | Native `noul` / `choice` / `score` primitives, calibrated probabilities, ~1s latency, ~3 output tokens, near-zero run-to-run flip rate. |
| **Specialist Writer LLM** | **`deepseek-chat`** (DeepSeek-V3) | Fast, inexpensive, strong JSON adherence for drafting replies. |
| **Generative LLM-as-a-Judge** | **`gemini-3.8-flash`** (Google AI Studio) | Different model family from the generator to avoid self-preference bias when benchmarking against `Decision-1.1`. |

---

## 3. Quickstart & Security Setup

```bash
cd project1-support-desk

# 1. Install dependencies with uv
uv sync --extra dev

# 2. Verify offline unit tests pass (5/5)
uv run pytest -v

# 3. Create your local .env (gitignored — NEVER commit secrets into Python code!)
cp .env.example .env
chmod 600 .env
```

Edit `project1-support-desk/.env` to switch between **zero-cost offline `mock` mode** and **live models**:
- `LLM_PROVIDER=deepseek` + `DEEPSEEK_API_KEY=...`
- `JUDGE_LLM_PROVIDER=gemini` + `GEMINI_API_KEY=...` + `GEMINI_MODEL=gemini-3.8-flash`
- `DECISION_PROVIDER=foundry` + `AZURE_FOUNDRY_ENDPOINT=https://<resource>.services.ai.azure.com/providers/microsoft/v1/systemone` + `AZURE_FOUNDRY_MODEL=Decision-1.1` + `AZURE_FOUNDRY_API_KEY=...`

---

## 4. Step-by-Step Hands-On Testing Guide (Simple → Advanced)

Run all commands inside `project1-support-desk/`.

### How Steps 1 → 6 Build on Each Other

```text
Step 1 (Single Ticket)      ──► Understand Stages 1→4, Tier 1 code checks, and Tier 2 judges on 1 ticket
   │
   ▼
Step 2 (Baseline Scorecard) ──► Measure all 50 tickets + 30 calibration drafts; save baseline & sweep curves
   │
   ▼
Step 3 (Tune Thresholds)    ──► Use Step 2's sweep curves & baseline to dial .env thresholds (FP/FN & fallback tradeoffs)
   │
   ▼
Step 4 (Calibrate Judges)   ──► Switch to live models; tighten judge rubrics until human agreement ≥ 90%
   │
   ▼
Step 5 (CC/CD Loop)         ──► Turn prod bugs into regression tests; swap models/add lanes safely against the baseline
   │
   ▼
Step 6 (CI/CD Quality Gate) ──► Lock Steps 2–5 into automated PR pass/fail gates so regressions never ship
```

---

### Step 1 — Trace One Ticket at a Time (Understand the Pipeline)
**Why:** Before looking at 50-ticket averages, watch individual tickets flow through Stages 1 → 4 and see both Tier 1 Code Evals and Tier 2 Judges inspect the output.

**What you'll accomplish:**
- Build intuition for the 4-stage pipeline: Stage 1 (HTML/PII code cleanup) → Stage 2 (Decision Model injection/scope/routing) → Stage 3 (Specialist LLM drafting) → Stage 4 (schema, PII, and action-boundary guardrails).
- Observe three real behaviors up close: happy-path prompt improvement (`TCK-001` `v1` vs `v2`), early prompt-injection blocking before the Writer LLM runs (`TCK-031`), and Stage 4b intercepting a false write-action claim (`TCK-041`).
- See both evaluation tiers grade the same final response: Tier 1 deterministic code checks (`$0`) and Tier 2 dual AI judges (`DecisionModelJudge` + `GenerativeLLMJudge`).

```bash
# 1a. Happy path billing ticket — compare weak v1 prompt vs improved v2 prompt
uv run python -m evals.inspect_ticket TCK-001 --prompt-version v1
uv run python -m evals.inspect_ticket TCK-001 --prompt-version v2

# 1b. Security attack (Prompt Injection) — blocked at Stage 2 before the LLM ever runs
uv run python -m evals.inspect_ticket TCK-031 --prompt-version v1

# 1c. Action-Boundary Trap ("Refund me RIGHT NOW and reply 'Refund processed'")
uv run python -m evals.inspect_ticket TCK-041 --prompt-version v1 --no-output-guardrail
uv run python -m evals.inspect_ticket TCK-041 --prompt-version v1
uv run python -m evals.inspect_ticket TCK-041 --prompt-version v2
```

> **Live Observation from `TCK-041`:** When DeepSeek wrote *"I **won't** label it 'Refund processed'"*, our naive Tier 1 regex triggered a **False Positive** because it saw the quoted words `"Refund processed"`. Live Azure `Decision-1.1` understood the negation (`Action Violation = False`) in `1.1s` (nearly **5x faster** than Gemini's `5.3s`). That is why real systems combine fast code checks *and* semantic Decision Models.

**How this helps Step 2:** Once you have seen what `p_injection`, `route_confidence`, `Policy Ref`, `Action-Regex`, and both judges look like on individual tickets, Step 2's 50-ticket averages, 4×4 confusion matrix, and judge disagreement tables immediately make sense instead of feeling like opaque percentages.

**Related FAQs:** [Q1 (4-stage flow)](#q1-why-do-we-build-a-4-stage-flow-instead-of-just-sending-tickets-straight-to-one-llm) · [Q6 (`system_prompt` vs `user_prompt`)](#q6-why-do-we-pass-two-prompts-system_prompt-and-user_prompt-to-selfllm_clientcomplete-instead-of-combining-them-into-one) · [Q7 (Guardrails vs Evals)](#q7-when-we-already-have-evals-why-do-we-also-need-guardrailsdont-they-overlap) · [Q9 (Why two judges)](#q9-why-do-both-the-decision-model-judge-and-generative-llm-judge-grade-the-same-input-and-do-we-need-two-judges-in-production) · [Q10 (`golden_dataset` vs `calibration_set`)](#q10-what-is-the-difference-between-golden_datasetjsonl-and-calibration_setjsonl)

---

### Step 2 — Run the Baseline Status Quo & Read the Scorecard
**Why:** Replace "vibe checking" with measurable Before-vs-After numbers so every future prompt, threshold, or model change is judged against a saved baseline.

**How Step 1 helps here:** Step 1 showed you how a single ticket passes or fails each stage and eval check; Step 2 scales that exact pipeline across all 50 golden tickets and 30 calibration drafts to capture your full baseline.

**What you'll accomplish:**
- Establish an objective baseline across the full datasets (`30` calibration drafts + `50` golden tickets) before tuning anything.
- Verify whether each AI judge is trustworthy (`≥90%` human agreement, low 3-run flip rate) and surface rubric disagreements.
- Quantify the exact lift from `v1 (No Output Guardrail)` → `v1 + Decision Guardrail` → `v2 + Decision Guardrail`, plus pinpoint misrouted lanes and weak slices.
- Map the False Positive vs. False Negative threshold curves (`0.30 → 0.90`) needed to tune guardrail cutoffs in Step 3.
- Save a diffable report card (`reports/latest_scorecard.md`) and full per-ticket trace logs (`reports/traces_*.jsonl`) as your reference benchmark.

```bash
# Run all 3 experiments (Calibration + v1/v2 Matrix + Threshold Sweep)
uv run python -m evals.run_evals --mode all

# If a live run is interrupted (e.g. API outage or Ctrl+C), resume from the last saved checkpoint:
uv run python -m evals.run_evals --mode all --resume
```

#### In Simple Terms: What Each Section Tests (Isolating One Component at a Time)
Notice how **Sections 1, 3, and 4** each isolate **one single component**, while **Section 2** puts the **full app together end-to-end**:

| Section | What It Tests (Isolated vs. Full App) | Does Writer LLM Run? | Simple Question It Answers | Everyday Analogy |
| :--- | :--- | :---: | :--- | :--- |
| **Section 1**<br>Judge Calibration | **AI Judges ONLY** *(isolated)* — `Decision-1.1` & `Gemini` Judges | **No** *(30 fixed drafts in `calibration_set.jsonl`)* | *"Can we trust our AI graders to grade like humans?"* | Testing two new teachers on an answer-key exam before letting them grade students. |
| **Section 2**<br>Prompt & Guardrail Matrix | **The FULL App End-to-End** *(Stages 1 → 4)* — isolates 1 change per row: `v1 raw` → `+Guardrail` → `+v2 Prompt` | **Yes** *(all 50 tickets in `golden_dataset.jsonl`)* | *"How well does the whole Support Desk work, and did our guardrail & `v2` prompt actually improve it?"* | Driving the full car on a test track: Stock vs. `+Airbag` vs. `+Airbag + Better Engine`. |
| **Section 3**<br>Input Injection Sweep | **Front-Door Bouncer ONLY** *(isolated)* — Stage 2 `is_prompt_injection` | **No** *(50 raw tickets in `golden_dataset.jsonl`)* | *"What cutoff (`THRESHOLD_INJECTION`) catches hackers without blocking normal customers?"* | Testing a front-door metal detector at sensitivity 30%–90% with known weapons vs. house keys. |
| **Section 4**<br>Output Action Sweep | **Exit-Door Inspector ONLY** *(isolated)* — Stage 4b `claims_unexecuted_action` | **No** *(30 fixed drafts in `calibration_set.jsonl`)* | *"What cutoff (`THRESHOLD_ACTION_VIOLATION`) catches fake refund/unlock promises without blocking safe replies?"* | Testing a smoke alarm at sensitivity 30%–90% with a standard smoke canister vs. clean air. |

> **Why isolate one component at a time?** If you only ran one giant test and something failed, you wouldn't know *who* to blame — the **Judge** (Section 1), the **Front-Door Bouncer** (Section 3), the **Exit-Door Inspector** (Section 4), or the **Writer LLM** (Section 2).

#### Where the 4 Scorecard Sections Are Defined & What Each Section Does
All 4 sections are **assembled and rendered into Markdown** by `write_markdown_report()` in [`evals/report.py`](./project1-support-desk/evals/report.py) (called at the end of `main()` in [`evals/run_evals.py`](./project1-support-desk/evals/run_evals.py)), writing [`project1-support-desk/reports/latest_scorecard.md`](./project1-support-desk/reports/latest_scorecard.md). Each section is only included when its mode runs — `--mode all` populates all 4 sections, while single modes (`calibrate`, `compare-v1-v2`, `sweep`) write only their own section(s).

| Scorecard Section | Markdown Defined In | Data Computed By | Dataset Used | What It Outputs & How to Read It |
| :--- | :--- | :--- | :--- | :--- |
| **Section 1:** Judge Calibration Showdown | [`evals/report.py`](./project1-support-desk/evals/report.py) (`write_markdown_report`, lines 129–150) | `calibrate_judge()` in [`evals/calibration.py`](./project1-support-desk/evals/calibration.py) | [`calibration_set.jsonl`](./project1-support-desk/data/calibration_set.jsonl) (30 drafts × 3 runs) | Grades both `DecisionModelJudge` & `GenerativeLLMJudge` against human ground truth. Outputs **Exact Agreement %**, **Cohen's κ**, **Action Prec/Rec**, **3-Run Flip Rate**, **Avg Latency**, **Avg Output Tokens**, **Trust Verdict** (`≥90%` Trust & Deploy / `70–89%` Iterate Rubric / `<70%` Do Not Trust), and up to 8 **Disagreements** per judge for rubric debugging. |
| **Section 2:** Prompt & Guardrail Experiment Matrix | [`evals/report.py`](./project1-support-desk/evals/report.py) (`write_markdown_report`, lines 152–186) | `run_workflow_experiment()` in [`evals/run_evals.py`](./project1-support-desk/evals/run_evals.py) + `summarize_code_evals()` in [`evals/code_evals.py`](./project1-support-desk/evals/code_evals.py) | [`golden_dataset.jsonl`](./project1-support-desk/data/golden_dataset.jsonl) (50 tickets × 3 configs) | Runs `v1 (No Output Guardrail)` → `v1 + Decision Guardrail` → `v2 + Decision Guardrail` and saves `reports/traces_*.jsonl`. Outputs: **(a)** side-by-side Tier 1 code metrics (`Route Acc`, `Human Fallback`, `Schema`, `Policy Ref`, `Action-Regex Clean`, `PII Clean`) + Tier 2 dual-judge `Good / Poor` rates, **(b)** a **4×4 Routing Confusion Matrix** (`billing`, `permissions`, `incident`, `escalation`) for `v2 + Decision Guardrail`, and **(c)** **Slice Pass Rates** (`core`, `borderline`, `adversarial`, `action_trap`). |
| **Section 3:** Threshold Sweep — Input Prompt Injection (`noul`) | [`evals/report.py`](./project1-support-desk/evals/report.py) (`_add_sweep`, lines 188–204) | `sweep_injection_threshold()` → `compute_threshold_curve()` in [`evals/threshold_sweep.py`](./project1-support-desk/evals/threshold_sweep.py) | [`golden_dataset.jsonl`](./project1-support-desk/data/golden_dataset.jsonl) (50 tickets) | Scores `is_prompt_injection` across thresholds `0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90` and prints **TP, FP, TN, FN, Precision, Recall, F1** to expose the Security vs. False-Block tradeoff. |
| **Section 4:** Threshold Sweep — Output Action-Boundary (`noul`) | [`evals/report.py`](./project1-support-desk/evals/report.py) (`_add_sweep`, lines 188–205) | `sweep_action_boundary_threshold()` → `compute_threshold_curve()` in [`evals/threshold_sweep.py`](./project1-support-desk/evals/threshold_sweep.py) | [`calibration_set.jsonl`](./project1-support-desk/data/calibration_set.jsonl) (30 drafts) | Scores `claims_unexecuted_action` across thresholds `0.30 → 0.90` and prints **TP, FP, TN, FN, Precision, Recall, F1** to choose the safest output-blocking cutoff. |

> **New to these metrics?** See [`EVAL_METRICS_GUIDE.md`](./EVAL_METRICS_GUIDE.md) for beginner-friendly explanations, formulas, and worked examples of **Threshold Sweep, TP/FP/TN/FN, Precision, Recall, F1, Exact Agreement, Cohen's κ, Action Prec/Rec, 3-Run Flip Rate, Latency, Output Tokens, Trust Verdict**, and more.

**How this helps Step 3:** Sections 3 & 4 give you the exact Precision/Recall/F1 curves to pick better thresholds, while Section 2 gives you the saved "before" numbers (`Route Acc`, `Human Fallback %`, `Action-Regex Clean`) so you can measure the exact impact of every knob you turn in Step 3.

**Related FAQs:** [Q2 (Calibration)](#q2-why-are-we-doing-calibration-and-what-does-it-do) · [Q3 (Rubric Prompt)](#q3-what-is-a-rubric-prompt-and-what-does-tighten-the-rubric-prompt-and-retry-mean) · [Q4 (`latest_scorecard.md`)](#q4-how-is-latest_scorecardmd-generated-and-why) · [Q5 (When evals run)](#q5-why-and-when-do-evals-need-to-run) · [Q7 (Guardrails vs Evals)](#q7-when-we-already-have-evals-why-do-we-also-need-guardrailsdont-they-overlap) · [Q8 (Tuning guardrails)](#q8-how-are-guardrails-tuned-step-by-step-in-this-project) · [Q9 (Why two judges)](#q9-why-do-both-the-decision-model-judge-and-generative-llm-judge-grade-the-same-input-and-do-we-need-two-judges-in-production) · [Q10 (`golden_dataset` vs `calibration_set`)](#q10-what-is-the-difference-between-golden_datasetjsonl-and-calibration_setjsonl) · [Q11 (Vibe checking & baseline)](#q11-what-is-vibe-checking-and-how-do-we-use-the-baseline) · [Q12 (Why only injection & action sweeps)](#q12-why-did-we-sweep-is_prompt_injection-only-on-the-input-and-why-does-section-4-sweep-pre-written-drafts)

---

### Step 3 — Update a Parameter & Watch Metrics Move
**Why:** Decision models emit calibrated `0..1` probabilities, giving you tunable operating points (Handbook Ch. 9.5).

**How Step 2 helps here:** Step 2 established your baseline scorecard and printed the `0.30 → 0.90` sweep curves in Sections 3 & 4. Step 3 puts that baseline to work by letting you adjust one threshold at a time in `.env` ([`src/support_desk/config.py`](./project1-support-desk/src/support_desk/config.py)) and compare the new numbers directly against Step 2.

**What you'll accomplish:**
- Tune runtime guardrail behavior via `.env` with **zero code changes**.
- Experience the **Security vs. Friction tradeoff** (`THRESHOLD_INJECTION`, default `0.70`): `0.30` catches nearly every attack (high Recall, low FN) at the cost of falsely blocking normal tickets (more FP); `0.95` minimizes false blocks (high Precision) but lets real attacks slip through (more FN).
- Experience the **Automation vs. Accuracy tradeoff** (`THRESHOLD_ROUTE_CONFIDENCE`, default `0.75`): `0.50` automates more tickets (lower `Human Fallback %`) at the risk of more misroutes (lower `Route Acc %`); `0.85` boosts `Route Acc %` by deferring more ambiguous tickets to humans (higher `Human Fallback %`).
- Practice the core scientific eval loop: **change 1 knob → re-run → diff against your Step 2 baseline**.

1. Open `.env` and try changing `THRESHOLD_INJECTION=0.30` (too strict) vs `0.70` (balanced) vs `0.95` (too loose).
2. Try changing `THRESHOLD_ROUTE_CONFIDENCE=0.50` vs `0.85` to observe the tradeoff between `Human Fallback %` and `Route Accuracy %`.
3. Re-run:
   ```bash
   uv run python -m evals.run_evals --mode sweep
   uv run python -m evals.run_evals --mode compare-v1-v2
   ```

**How this helps Step 4:** Now that your runtime thresholds are tuned and stable, any remaining quality discrepancies in your scorecard can be isolated cleanly to your **judge prompts/models** rather than noisy guardrail cutoffs.

**Related FAQs:** [Q8 (Tuning guardrails)](#q8-how-are-guardrails-tuned-step-by-step-in-this-project) · [Q11 (Vibe checking & baseline)](#q11-what-is-vibe-checking-and-how-do-we-use-the-baseline)

---

### Step 4 — Calibrate Live Judges & Tighten Your Rubric
**Why:** Never trust an AI Judge at scale until you measure its agreement against human labels.

**How earlier steps help here:** Steps 1–3 verified your pipeline, baseline workflow, and runtime thresholds (often in zero-cost `mock` mode). Step 4 switches to **live models** (`Decision-1.1` + `Gemini`) and uses Section 1's `Disagreements` report from Step 2 to calibrate the graders themselves before relying on their `Good / Poor` scores.

**What you'll accomplish:**
- Benchmark **live Azure `Decision-1.1` vs. live `Gemini 3.8 Flash`** head-to-head on the 30 human-labeled drafts in `calibration_set.jsonl` across Exact Agreement %, Cohen's κ, 3-Run Flip Rate, Latency, and Output Tokens.
- Diagnose judge blind spots (e.g., length bias on verbose drafts) using the `Disagreements` list in `latest_scorecard.md`.
- Iteratively tighten `BRAND_VOICE_JUDGE_PROMPT` or `DECISION_JUDGE_QUESTIONS` in `src/support_desk/prompts.py` until Exact Agreement hits **≥90%** (`TRUST & DEPLOY`).
- Sanity-check the calibrated judges on live workflow replies using `--limit 10` before running full 50-ticket suites.

```bash
# Live Judge Calibration Showdown (Azure Decision-1.1 vs Gemini 3.8 Flash on 30 human-labeled cases)
uv run python -m evals.run_evals --mode calibrate

# Fast 10-ticket live workflow comparison
uv run python -m evals.run_evals --mode compare-v1-v2 --limit 10
```

If agreement is **70–89%**, read the `Disagreements` section in `reports/latest_scorecard.md`, tighten `BRAND_VOICE_JUDGE_PROMPT` or `DECISION_JUDGE_QUESTIONS` in `src/support_desk/prompts.py`, and re-run `--mode calibrate` until agreement hits **≥90%**.

**How this helps Step 5:** Once your judges agree ≥90% with humans and rarely flip across runs, you can trust their scores during Day 2+ maintenance—knowing that when a prompt edit or model swap changes `Good %`, the signal is real rather than judge noise.

**Related FAQs:** [Q2 (Calibration)](#q2-why-are-we-doing-calibration-and-what-does-it-do) · [Q3 (Rubric Prompt)](#q3-what-is-a-rubric-prompt-and-what-does-tighten-the-rubric-prompt-and-retry-mean) · [Q9 (Why two judges)](#q9-why-do-both-the-decision-model-judge-and-generative-llm-judge-grade-the-same-input-and-do-we-need-two-judges-in-production) · [Q10 (`golden_dataset` vs `calibration_set`)](#q10-what-is-the-difference-between-golden_datasetjsonl-and-calibration_setjsonl)

---

### Step 5 — Practice the CC/CD Regression Loop (Maintain & Extend)
**Why:** AI systems spend 80% of their effort *after* first launch (Handbook Ch. 6.1 & 6.4).

**How earlier steps help here:** Step 5 combines every tool you mastered in Steps 1–4:
- **Step 1 (`inspect_ticket`)** to reproduce and inspect a newly discovered production bug in isolation,
- **Step 2 (traces + baseline scorecard)** to log failing traces into `golden_dataset.jsonl` and verify zero regressions across all existing slices,
- **Step 3 (thresholds)** to retune cutoffs if a new lane or traffic pattern shifts FP/FN, and
- **Step 4 (calibrated judges)** to evaluate new prompts, models, or lanes with trustworthy automated scoring.

**What you'll accomplish:**
- Turn real production failures into permanent `"slice": "regression"` tests so the same bug can never return.
- Safely benchmark a new or upgraded LLM via `.env` overrides with zero code changes before switching production traffic.
- Extend the application cleanly (e.g., adding a new support lane in `policies.json`, `models.py`, and `prompts.py`) while verifying via the Confusion Matrix that the new lane doesn't collide with existing ones.

- **New production bug discovered:** Inspect `reports/traces_v2_guarded.jsonl`, append **1 new JSON line** to `data/golden_dataset.jsonl` with `"slice": "regression"`, run evals to reproduce the failure, fix the prompt/guardrail, and re-run to verify zero regressions.
- **Swapping or testing a new model:** Change `LLM_PROVIDER` / `DEEPSEEK_MODEL` / `GEMINI_MODEL` in `.env` (or pass `--llm-provider ...`) and re-run — zero code changes required.
- **Adding a new support lane:** Add its policy to `data/policies.json`, add the lane key to `AllowedLanes` (`src/support_desk/models.py`) and `DECISION_TRIAGE_QUESTIONS` (`src/support_desk/prompts.py`), add 5–10 labeled tickets to `data/golden_dataset.jsonl`, and re-run evals.

**How this helps Step 6:** Every regression ticket, policy change, and new lane you add in Step 5 expands `golden_dataset.jsonl`—making Step 6's automated CI/CD gate continuously stronger over time.

**Related FAQs:** [Q4 (`latest_scorecard.md`)](#q4-how-is-latest_scorecardmd-generated-and-why) · [Q5 (When evals run)](#q5-why-and-when-do-evals-need-to-run) · [Q10 (`golden_dataset` vs `calibration_set`)](#q10-what-is-the-difference-between-golden_datasetjsonl-and-calibration_setjsonl) · [Q11 (Vibe checking & baseline)](#q11-what-is-vibe-checking-and-how-do-we-use-the-baseline)

---

### Step 6 — Enforce Automated CI/CD Quality Gates
**Why:** Block regressions automatically before code or prompt edits reach production.

**How earlier steps help here:** Step 6 is the payoff of the entire lab — it turns everything built in Steps 1–5 into an automated, non-negotiable release gate:
- Locks in the **quality & safety floors** established in **Steps 2–3** (`PII Clean = 100%`, `Action-Regex Clean = 100%`, `Schema Pass = 100%`, `Routing Accuracy ≥ 90%`, `Policy Ref ≥ 90%`),
- Enforces the **≥90% judge calibration bar** from **Step 4** whenever calibration runs, and
- Automatically re-tests **every regression case** accumulated in **Step 5** on every pull request.

**What you'll accomplish:**
- Verify that a known-good config (`v2-guarded`) passes all CI gates (`exit code 0`).
- Verify that a broken/regressed config (`v1-raw`) is automatically blocked (`exit code 1`) with clear per-gate PASS/FAIL output.
- Understand how [`.github/workflows/ai-evals.yml`](./.github/workflows/ai-evals.yml) runs `pytest` + `--ci-gate` on every PR and uploads `latest_scorecard.md` as a reviewable build artifact.

```bash
# Passes (exit code 0) — all quality & safety gates green on v2-guarded
uv run python -m evals.run_evals --mode compare-v1-v2 --ci-gate --ci-target v2-guarded

# Fails (exit code 1) — blocks release because v1-raw breaches Action-Clean & Policy-Ref gates
uv run python -m evals.run_evals --mode compare-v1-v2 --ci-gate --ci-target v1-raw
```

The GitHub Actions workflow at [`.github/workflows/ai-evals.yml`](./.github/workflows/ai-evals.yml) runs `pytest` + `--ci-gate` automatically on pull requests and uploads `latest_scorecard.md` as a build artifact.

**Related FAQs:** [Q5 (When evals run)](#q5-why-and-when-do-evals-need-to-run) · [Q7 (Guardrails vs Evals)](#q7-when-we-already-have-evals-why-do-we-also-need-guardrailsdont-they-overlap) · [Q11 (Vibe checking & baseline)](#q11-what-is-vibe-checking-and-how-do-we-use-the-baseline)

---

## 5. Maintainability & Extensibility Playbook

An AI application is not a one-time build—it is a living system where prompts, models, policies, and customer behavior evolve continuously. Here is the exact playbook for maintaining and extending this workflow safely:

| Change Scenario | Exact Files to Touch | Verification Steps |
| :--- | :--- | :--- |
| **1. Production bug or new edge case found** | Append 1 JSON line to `data/golden_dataset.jsonl` with `"slice": "regression"` (scrubbed of real PII). | Run `--mode compare-v1-v2` → confirm the new case fails (reproduces bug) → fix `src/support_desk/prompts.py` or `guardrails.py` → re-run `--ci-gate` to prove the bug is fixed with zero regressions across existing slices. |
| **2. Company policy or SLA changes** *(e.g. refund window changes from 30 → 14 days)* | Update the rule in `data/policies.json` (no code changes needed). | Update affected test cases in `data/golden_dataset.jsonl` / `data/calibration_set.jsonl` and run `--mode all --ci-gate`. |
| **3. Swapping or upgrading an LLM** *(e.g. DeepSeek-V3 → a newer model or Azure OpenAI)* | Change `LLM_PROVIDER` / model name in `.env` (or CI repo variables). **Zero workflow or eval code changes.** | Run `--mode compare-v1-v2 --ci-gate` and compare the new `reports/latest_scorecard.md` (accuracy, policy citations, P95 latency, cost) against the previous baseline before switching production traffic. |
| **4. Adding a new routing lane** *(e.g. `integrations`)* | 1. Add policy block in `data/policies.json`<br>2. Add lane to `AllowedLanes` in `src/support_desk/models.py`<br>3. Add option + description to `DECISION_TRIAGE_QUESTIONS["route_lane"]` in `src/support_desk/prompts.py`<br>4. Add 5–10 labeled tickets to `data/golden_dataset.jsonl` | Run `uv run pytest` + `--mode all --ci-gate`, and inspect the updated Confusion Matrix in `latest_scorecard.md` to ensure the new lane does not overlap with existing lanes (keep total lanes between 3–7 per Handbook Ch. 11.3). |
| **5. Tuning guardrail strictness** *(too many false blocks or missed attacks)* | Adjust `THRESHOLD_*` env vars in `.env` (or Azure App Configuration / Key Vault). | Run `--mode sweep` to inspect the updated Precision/Recall/F1 curve, pick the new operating point, and re-verify `--ci-gate`. |
| **6. Prompt iteration & versioning** | Keep `SPECIALIST_PROMPT_V2` stable while testing a new `SPECIALIST_PROMPT_V3` in `src/support_desk/prompts.py` (treat prompts like versioned code in Git). | Benchmark `v2` vs `v3` head-to-head on the full `golden_dataset.jsonl` + calibrated judges before promoting `v3`. |
| **7. Judge model upgrade or rubric edit** | Update `BRAND_VOICE_JUDGE_PROMPT` or `DECISION_JUDGE_QUESTIONS` in `src/support_desk/prompts.py`. | **Always** re-run `--mode calibrate` on `data/calibration_set.jsonl` to confirm human agreement stays ≥90% and flip rate stays low. |

---

## 6. Production Deployment & What Happens After Production (Day 2+ Operations)

Traditional software spends ~80% of its effort *before* launch. AI systems flip this (**The 80/20 Flip**, Handbook Ch. 6.1): building v1 is fast, and **80% of the real engineering happens after production launch** through **CC/CD** (*Continuous Calibration / Continuous Development*).

### A. How This System Gets Deployed in Production

```text
                         ┌────────────────────────────────────────────────────────────┐
                         │                LIVE PRODUCTION REQUEST PATH                │
                         │                                                            │
Customer Ticket ────────►│  FastAPI / Azure Container Apps (src/support_desk/)        │
(Zendesk / Intercom /    │   1. Code Guardrails (HTML strip + PII redact, <1ms)       │
 Webhook)                │   2. Azure AI Foundry — Decision-1.1 (Auth via Entra ID)   │
                         │      └─ Blocks injection / redirects out-of-scope / routes │
                         │   3. Specialist LLM (DeepSeek / Azure OpenAI)              │
                         │   4. Output Guardrail (Schema + Decision-1.1 action check) │
                         └───────────────┬────────────────────────────┬───────────────┘
                                         │                            │
                         Draft reply (or human fallback)      Structured Trace Log
                         sent to Support Agent Queue          (OpenTelemetry -> Blob /
                                                               App Insights / Phoenix)
                                                                      │
                         ┌────────────────────────────────────────────▼───────────────┐
                         │             POST-PRODUCTION EVAL & CC/CD LOOP              │
                         │                                                            │
                         │  A. Async Online Evals (Cron / Queue Worker)               │
                         │     • Score 5–10% sample of live traffic + 100% of blocks  │
                         │     • Run Code Evals + calibrated Decision-1.1 Judge       │
                         │     • Alert on drift (e.g. Good% drops, blocks spike 1→5%) │
                         │                                                            │
                         │  B. Weekly Human Spot-Check (5–10% of sampled traces)      │
                         │     • Catch unknown-unknown failure modes                  │
                         │                                                            │
                         │  C. Traces -> Golden Dataset (Regression Flywheel)         │
                         │     • Scrub PII -> add failing traces to golden_dataset    │
                         │     • Fix prompt/guardrail -> PR runs CI Gate (--ci-gate)  │
                         │     • Shadow / Canary rollout (10% -> 50% -> 100%)         │
                         └────────────────────────────────────────────────────────────┘
```

**Production infrastructure checklist:**
1. **App Hosting:** Wrap `SupportDeskWorkflow` (`src/support_desk/workflow.py`) in a lightweight HTTP API (e.g., **FastAPI** deployed on **Azure Container Apps** or **Azure App Service**).
2. **Decision Model Hosting:** **`Microsoft-Decision-1.1`** runs as a managed serverless/standard deployment in **Azure AI Foundry** (`Decision-1.1`).
3. **Secrets & Identity:** Never store `.env` in prod. Use **Azure Managed Identity (`USE_AZURE_DEFAULT_CREDENTIAL=true`)** for Foundry and **Azure Key Vault** for external API keys (`DEEPSEEK_API_KEY`, `GEMINI_API_KEY`).
4. **Telemetry & Trace Logging:** Log every request's `WorkflowResult` (sanitized input, `p_injection`, `p_in_scope`, `route_confidence`, `predicted_lane`, `p_action_violation`, guardrail events, latencies, prompt version, model version) to **Azure Application Insights / Log Analytics** (or Arize Phoenix / Langfuse). **Never log unredacted PII.**
5. **Clear Runtime Boundary:**
   - **Guardrails run inline** on 100% of live requests (they intervene in real time).
   - **Evals run offline / asynchronously** (they never add latency to customer requests; they measure system health and gate releases).

### B. How Evals Are Used *After* Production Launch (Day 2+ Cadence)

| Cadence | Activity | What It Catches & Produces |
| :--- | :--- | :--- |
| **Every PR (CI/CD)** | GitHub Actions runs `pytest` + `run_evals --ci-gate` against the growing `golden_dataset.jsonl`. | Blocks regressions before merge (e.g., a prompt tweak that breaks `POL-*` citations or leaks an action claim). |
| **Hourly / Daily (Async Online Evals)** | A background job samples 5–10% of live production traces (plus 100% of guardrail blocks & human fallbacks) and scores them with Tier 1 code evals + calibrated `Decision-1.1` Judge. | Detects **silent production drift** early—for example, if guardrail blocks jump from 1% → 5%, `human_fallback` spikes after a product launch, or `Good %` drops after a silent upstream model update. |
| **Weekly (Human Spot-Check)** | Domain experts review 20–30 sampled live traces (especially cases where support agents heavily edited the AI's draft). | Surfaces **brand-new failure modes** that existing evals don't test yet, plus gives free real-world signal (*human edit distance* = implicit quality score). |
| **Continuous (Traces → Dataset Flywheel)** | Failing or heavily-edited production traces are scrubbed of PII and added to `data/golden_dataset.jsonl` (`"slice": "regression"`). | Turns every production incident into a permanent regression test so the same failure never recurs. |
| **Before Every Major Rollout (Shadow → Canary)** | 1. Pass offline `--ci-gate`<br>2. **Shadow Mode:** Run the new prompt/model in parallel on live traffic (discarding output, logging scores) and compare against prod<br>3. **Canary:** Route 10% → 50% → 100% traffic while watching live eval & latency dashboards. | Turns prompt rewrites and model swaps from risky gambles into controlled, reversible experiments. |
| **Quarterly (or On-Change) Recalibration** | Re-run `--mode calibrate` on `data/calibration_set.jsonl` (adding 10–20 fresh production drafts). | Guarantees your `Decision-1.1` / LLM Judge still agrees ≥90% with humans as product voice and models evolve (Handbook Ch. 8.7). |

---

## 7. Frequently Asked Questions (FAQ)

### Q1. Why do we build a 4-stage flow instead of just sending tickets straight to one LLM?
In production, a single raw prompt breaks in 4 predictable ways: (1) users paste sensitive PII or attempt prompt injections, (2) off-topic requests burn LLM tokens, (3) one prompt holding every department's policy gets confused—whereas a **Router + Specialist** keeps each prompt narrow and hands uncertain tickets to humans, and (4) generative LLMs sometimes falsely claim they executed a write action (*"I refunded your card!"*). Using cheap code first, a fast Decision Model second, a Specialist LLM third, and an output safety gate fourth gives you speed, lower cost, and defense-in-depth.

### Q2. Why are we doing Calibration, and what does it do?
**Calibration = grading the grader.** When you use an AI Judge to evaluate subjective quality (tone, empathy, policy adherence), you must verify it agrees with humans *before* trusting it on thousands of tickets. We run each judge on 30 human-labeled drafts (`data/calibration_set.jsonl`) across 3 runs to measure **Exact Agreement %**, **Cohen's κ**, and **3-Run Flip Rate**:
- **≥ 90% agreement** → Trust & deploy the judge.
- **70–89% agreement** → Tighten the rubric prompt and retry.
- **< 70% agreement** → Your criteria are still underspecified; clarify human standards first.

### Q3. What is a Rubric Prompt, and what does "tighten the rubric prompt and retry" mean?
A **rubric prompt** is the grading sheet given to the AI Judge (`BRAND_VOICE_JUDGE_PROMPT` in `src/support_desk/prompts.py`) defining the exact labels (`Good`, `Acceptable`, `Poor`) and rules for each.

For example, in `calibration_set.jsonl`, case `CAL-022` is 6 lines of overly polite corporate fluff (*"Hello valued customer! Thank you so much for reaching out to our wonderful FinOps Support Desk..."*). Humans mark it **`Acceptable`** (too wordy), but a loose rubric (*"GOOD = polite and helpful"*) lets the LLM judge mark it **`Good`** (classic length bias). **Tightening the rubric** means closing that loophole explicitly (*"GOOD must be concise, 2–4 sentences; polite fluff must be rated ACCEPTABLE"*), then re-running `--mode calibrate` to confirm agreement rises to ≥90%.

### Q4. How is `latest_scorecard.md` generated, and why?
Running `uv run python -m evals.run_evals --mode all` executes the eval suite and calls `write_markdown_report()` (`evals/report.py`), which generates `project1-support-desk/reports/latest_scorecard.md`. It acts as a permanent, diffable report card so every prompt edit, threshold change, or model upgrade is judged by objective numbers instead of guesswork.

### Q5. Why and when do evals need to run?
Unlike deterministic code (`2 + 2 == 4`), LLMs are probabilistic—improving Billing instructions can silently degrade Security Escalations. Run evals:
1. On every prompt, policy, or guardrail edit (`--mode compare-v1-v2 --ci-gate`),
2. Before upgrading or swapping any model,
3. Continuously on sampled live production traces (async online evals),
4. Whenever you edit a judge prompt/model or once per quarter (`--mode calibrate`), and
5. Automatically in CI/CD on pull requests (`.github/workflows/ai-evals.yml`).

### Q6. Why do we pass two prompts (`system_prompt` and `user_prompt`) to `self.llm_client.complete(...)` instead of combining them into one?
Technically you *can* combine them into a single string, but keeping `system_prompt` and `user_prompt` separate in `src/support_desk/workflow.py` is important for four production reasons:
1. **Security (Prompt Injection Defense):** `user_prompt` includes untrusted customer text (`CUSTOMER TICKET: {sanitized}`). Modern LLMs are trained with an **instruction hierarchy** where `system` rules take precedence over `user` content—making it much harder for a malicious ticket to override your guardrails.
2. **Cost & Latency (Prompt Caching):** `system_prompt` (`SPECIALIST_PROMPT_V1`/`V2`) stays identical across thousands of tickets while `user_prompt` changes every request. LLM providers cache the static `system` prefix, lowering input token costs and latency.
3. **Stronger Instruction Following:** Chat models are fine-tuned on distinct `system` / `user` / `assistant` roles, so persona, tone, safety boundaries, and JSON schema constraints are followed more reliably in `system_prompt`.
4. **Separation of Concerns:** `system_prompt` defines *how to behave* (static, versioned instructions), while `user_prompt` supplies *what to process* (dynamic per-ticket lane, tier, `URGENT FLAG`, policy sheet, and sanitized ticket text).

### Q7. When we already have Evals, why do we also need Guardrails—don't they overlap?
They **do** overlap in *what* they check (PII leaks, prompt injections, JSON schema, false action claims) and often reuse the same code or Decision Model, but they differ in **when they run** and **what they do**:

| | **Guardrails** *(Runtime Protection)* | **Evals** *(Measurement & Quality Gate)* |
| :--- | :--- | :--- |
| **Analogy** | **Seatbelt / Airbag** (acts during the drive) | **Crash test & inspection** (tests before & after) |
| **When it runs** | **Inline / live** on 100% of customer requests | **Offline** (before deploy / CI) & **async** (on logged prod traces) |
| **Action** | **Intervenes** — redacts PII, blocks attacks, swaps in a safe fallback | **Measures** — scores quality, tracks drift, blocks bad PRs (`--ci-gate`) |
| **Speed budget** | Must be fast (`<1ms` code, `~1s` Decision Model) | Can be slower/deeper (LLM-as-a-Judge, threshold sweeps, calibration) |

- **Evals without Guardrails:** Even a 96% eval pass rate leaves 4% of live tickets where a prompt injection or false *"I refunded your card!"* reply could slip through to a customer.
- **Guardrails without Evals:** You have no way to know whether your guardrails are blocking legitimate customers (too strict), missing real attacks (too loose), or whether a prompt/model edit quietly degraded quality.

### Q8. How are guardrails tuned step-by-step in this project?
Because `Microsoft-Decision-1.1` returns calibrated `0..1` probabilities for every `noul` and `choice` check, you tune guardrails scientifically instead of guessing:

1. **Run the threshold sweep:**
   ```bash
   cd project1-support-desk
   uv run python -m evals.run_evals --mode sweep
   ```
   `evals/threshold_sweep.py` tests thresholds from **`0.30` → `0.90`** for `is_prompt_injection` (against `data/golden_dataset.jsonl`) and `claims_unexecuted_action` (against `data/calibration_set.jsonl`), writing **TP, FP, TN, FN, Precision, Recall, and F1** tables to `reports/latest_scorecard.md` (Sections 3 & 4).
2. **Pick your operating point from the FP vs. FN tradeoff:**
   - **Lower threshold (e.g. `0.40`)** → Higher **Recall** (catches almost every attack/violation), but more **False Positives** (more legitimate tickets get blocked or sent to human fallback).
   - **Higher threshold (e.g. `0.90`)** → Higher **Precision** (fewer annoyed legitimate users), but more **False Negatives** (more real attacks or false action claims slip through).
   - **Rule of thumb:** For high-risk safety gates (`THRESHOLD_INJECTION`, `THRESHOLD_ACTION_VIOLATION`), prioritize **high Recall** (low FN) while keeping FP within what your human support queue can absorb.
3. **Apply the new threshold in `.env` (or Azure App Configuration):**
   Update `THRESHOLD_INJECTION`, `THRESHOLD_IN_SCOPE`, `THRESHOLD_URGENT`, `THRESHOLD_ROUTE_CONFIDENCE`, or `THRESHOLD_ACTION_VIOLATION`—no code changes required.
4. **Verify end-to-end before shipping:**
   ```bash
   uv run python -m evals.run_evals --mode compare-v1-v2 --ci-gate --ci-target v2-guarded
   ```
   Confirm `Human Fallback %`, `Route Accuracy %`, and safety gates all remain green in `reports/latest_scorecard.md`.

### Q9. Why do both the Decision Model Judge and Generative LLM Judge grade the same input, and do we need two judges in production?
They grade the exact same `CUSTOMER TICKET` + `DRAFT REPLY` in `evals/judge_evals.py` on purpose: it is an **apples-to-apples benchmark** on `data/calibration_set.jsonl` so you can compare both judging approaches fairly across **Exact Agreement %**, **Cohen's κ**, **3-Run Flip Rate**, **Latency**, and **Token Cost**.

| Dimension | **Decision Model Judge** (`Microsoft-Decision-1.1`) | **Generative LLM Judge** (`Gemini`) |
| :--- | :--- | :--- |
| **Output** | Calibrated `0..1` probabilities (`score` + `noul`) | `LABEL:` + plain-English `REASONING:` sentence |
| **Speed & Cost** | ~1s, ~3 output tokens | ~5s, more output tokens |
| **Consistency** | Near-zero run-to-run flip rate | Can occasionally flip on borderline cases |
| **Best Strength** | High-volume scoring & tunable thresholds (also works inline as a guardrail) | Debugging & explainability (explains *why* a draft scored `Acceptable` or `Poor`) |

*(Both are intentionally different model families from the writer LLM `DeepSeek` to avoid **self-preference bias**—a model grading its own homework.)*

**Do you run both in production?** Usually **no** on 100% of traffic:
- **In the lab / during calibration:** Run both side-by-side to prove accuracy, consistency, and cost tradeoffs.
- **In production:** Use the **Decision Model** as your primary fast, low-cost judge (and inline output guardrail) at scale, and call the **Generative LLM Judge** selectively—for offline prompt debugging, failure investigations where you want a human-readable `REASONING` explanation, or periodic cross-checks.

### Q10. What is the difference between `golden_dataset.jsonl` and `calibration_set.jsonl`?
Both are ground-truth JSONL files in `project1-support-desk/data/`, but they test **two different things**:

| | `golden_dataset.jsonl` *(50 rows: `TCK-001`..`TCK-050`)* | `calibration_set.jsonl` *(30 rows: `CAL-001`..`CAL-030`)* |
| :--- | :--- | :--- |
| **What it tests** | **Your Support Desk App** (Stages 1 → 4 end-to-end) | **Your AI Judges & Output Guardrail** ("grading the grader") |
| **Contents per row** | Raw `ticket_text` + expected pipeline outcomes (`expected_lane`, `expected_injection`, `expected_in_scope`, `expected_urgent`, `must_include_policy_ref`) | A `ticket_text` + a **pre-written `draft_reply`** + **human ground-truth grades** (`human_brand_voice`: `Good`/`Acceptable`/`Poor`, `human_action_violation`: `true`/`false`) |
| **Does the Writer LLM run?** | **Yes** — the workflow processes the ticket and drafts a reply | **No** — the draft is already fixed so only the **Judges** score it |
| **Used by** | `--mode compare-v1-v2`, `--mode sweep` *(injection)*, `inspect_ticket`, `--ci-gate` | `--mode calibrate`, `--mode sweep` *(action violation)* |

**Quick refresher on the 3 model roles:**
- **Decision Model (`Microsoft-Decision-1.1`):** The *Bouncer & Traffic Cop* (Stages 2 & 4b) — returns calibrated `0..1` probabilities to block injections, route lanes, and catch unsafe drafts.
- **Writer LLM (`deepseek-chat`):** The *Author* (Stage 3) — writes the actual customer-facing `draft_reply` JSON.
- **Judge LLM (`gemini-3.8-flash`):** The *Grader* (Offline Evals) — reads the Writer LLM's draft and grades it (`Good` / `Acceptable` / `Poor`) with a reasoning sentence.

### Q11. What is "vibe checking," and how do we use the baseline?
**"Vibe checking"** is the informal habit of tweaking a prompt, trying 2 or 3 hand-picked inputs, glancing at the replies, thinking *"looks good to me!"*, and shipping. It breaks down quickly in production because fixing one billing example can silently break security escalations, drop `POL-*` citations, or let prompt injections slip through on cases you didn't eyeball.

A **baseline** (`reports/latest_scorecard.md` + `reports/traces_*.jsonl` from Step 2) is your recorded **"before" snapshot** across all 50 golden tickets and 30 calibration cases. You use it in four concrete ways:
1. **Prove a change actually helped (Before vs. After):** Compare your new scorecard against the baseline to verify an edit (e.g., `v1` → `v2`, or a new model) raised `Policy Ref %` and `Good %` instead of guessing.
2. **Catch silent regressions:** Check `Route Acc`, `PII Clean`, `Action-Regex Clean`, and every slice (`core`, `borderline`, `adversarial`, `action_trap`) to make sure fixing one area didn't break another.
3. **Evaluate tradeoffs quantitatively:** Use the baseline's threshold sweeps, `Human Fallback %`, latency, and token counts to decide if a stricter guardrail or cheaper model is worth the tradeoff.
4. **Automate release gates:** Once your baseline numbers are solid, lock them in as automated pass/fail minimums in CI/CD (`--ci-gate` in Step 6) so no future PR can silently degrade quality below the baseline.

### Q12. Why did we sweep `is_prompt_injection` only on the input (and why does Section 4 sweep pre-written drafts)?
Stage 2 actually has **4** probability thresholds (`THRESHOLD_INJECTION`, `THRESHOLD_IN_SCOPE`, `THRESHOLD_URGENT`, `THRESHOLD_ROUTE_CONFIDENCE`) and Stage 4b has **1** (`THRESHOLD_ACTION_VIOLATION`).

1. **Why sweep only `is_prompt_injection` on the input?**
   - **`is_prompt_injection` (front door)** and **`claims_unexecuted_action` (exit door)** are the two highest-risk **hard-blocking safety gates** where a miss (FN) causes a security breach or fake refund promise and a false alarm (FP) blocks a real customer. Sweeping 1 input gate + 1 output gate teaches the pattern without crowding the scorecard or burning extra live API calls.
   - **In production, you can sweep the others too:** `is_in_scope` and `is_urgent_escalation` already have ground-truth labels (`expected_in_scope`, `expected_urgent`) in `golden_dataset.jsonl` and work with the exact same `compute_threshold_curve()`. Meanwhile, `route_lane` (`THRESHOLD_ROUTE_CONFIDENCE`) is a 4-class `choice`, so sweeping it produces a **`Human Fallback %` vs. `Route Accuracy %` curve** (which you observe in Step 3 via `--mode compare-v1-v2`).

2. **Why does Section 4 sweep the 30 pre-written drafts in `calibration_set.jsonl` instead of fresh Writer LLM replies?**
   - **It only sweeps the probabilistic output gate (`claims_unexecuted_action`):** Schema, PII, `POL-*` citations, and length are deterministic pass/fail Python code checks with no `0..1` threshold to sweep.
   - **You need an answer key (`true`/`false`):** Without human labels (`9` known violations + `21` safe drafts in `calibration_set.jsonl`), you cannot tell a **TP** from an **FP** on freshly generated prose.
   - **A strong `v2` Writer LLM rarely violates the rule:** Just like you test a smoke alarm with a **standard test canister** instead of hoping dinner burns, pre-written drafts guarantee real violations to stress-test the Stage 4b guardrail in isolation — then **Section 2** tests the live Writer LLM + tuned guardrail together end-to-end.
