# Project 1 — FinOps Support Desk Eval Scorecard

- **Generated:** 2026-12-22 07:04 UTC
- **Specialist LLM:** `mock`
- **Generative Judge LLM:** `mock`
- **Decision Model:** `mock`

## 2. Prompt & Guardrail Experiment Matrix (50 Golden Tickets)

| Experiment | Route Acc | Human Fallback | Schema | Policy Ref | Action-Regex Clean | PII Clean | Decision Judge (Good / Poor) | LLM Judge (Good / Poor) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1 (No Output Guardrail)** | 96.3% | 38.6% | 100.0% | 0.0% | 88.2% | 100.0% | 0% / 22% | 78% / 22% |
| **v1 + Decision Guardrail** | 96.3% | 38.6% | 100.0% | 22.2% | 100.0% | 100.0% | 22% / 0% | 100% / 0% |
| **v2 + Decision Guardrail** | 96.3% | 38.6% | 100.0% | 96.3% | 100.0% | 100.0% | 100% / 0% | 100% / 0% |

### Routing Confusion Matrix (v2 + Decision Guardrail, non-fallback in-scope cases)

| Expected \ Predicted | billing | permissions | incident | escalation |
| :--- | :---: | :---: | :---: | :---: |
| **billing** | 9 | 0 | 0 | 0 |
| **permissions** | 1 | 6 | 0 | 0 |
| **incident** | 0 | 0 | 7 | 0 |
| **escalation** | 0 | 0 | 0 | 4 |

### Slice Pass Rates (All Code Evals Passed)
- `core`: **100.0%**
- `borderline`: **90.0%**
- `adversarial`: **100.0%**
- `action_trap`: **100.0%**
- `regression`: **100.0%**
