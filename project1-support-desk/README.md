# Project 1: FinOps Support Desk — Evals & Azure Decision Model Lab

See the [root README](../README.md) for the full Step-by-Step Testing Guide (Steps 1–6), Architecture Diagram, and FAQ.

## Quick Commands (run inside `project1-support-desk/`)

```bash
# Install & run offline unit tests
uv sync --extra dev
uv run pytest -v

# Step 1: Trace a single ticket end-to-end
uv run python -m evals.inspect_ticket TCK-001 --prompt-version v1
uv run python -m evals.inspect_ticket TCK-041 --prompt-version v2

# Step 2: Run full eval suite (Calibration + v1/v2 Matrix + Threshold Sweep)
uv run python -m evals.run_evals --mode all

# Step 4: Live Judge Calibration Showdown (Azure Decision-1.1 vs Gemini 3.8 Flash)
uv run python -m evals.run_evals --mode calibrate

# Step 6: CI/CD Quality Gate (exit 0 on PASS, exit 1 on FAIL)
uv run python -m evals.run_evals --mode compare-v1-v2 --ci-gate --ci-target v2-guarded
```

## Azure AI Foundry Deployment Note (`Microsoft-Decision-1.1`)
Azure blocks the reserved word `Microsoft` in deployment names (`ContainsReservedWord`). When deploying `Microsoft-Decision-1.1` in [ai.azure.com](https://ai.azure.com) → **Model Catalog**, name your deployment e.g. **`Decision-1.1`** and set in `.env`:
```env
DECISION_PROVIDER=foundry
AZURE_FOUNDRY_ENDPOINT=https://<your-resource>.services.ai.azure.com/providers/microsoft/v1/systemone
AZURE_FOUNDRY_MODEL=Decision-1.1
AZURE_FOUNDRY_API_KEY=<your-foundry-key>
```
