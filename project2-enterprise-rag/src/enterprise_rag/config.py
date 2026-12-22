from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass(frozen=True)
class Settings:
    # RAG Generator LLM
    llm_provider: str = "mock"
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    openai_compat_base_url: str = ""
    openai_compat_api_key: str = ""
    openai_compat_model: str = ""

    # Generative LLM-as-a-Judge
    judge_llm_provider: str = "mock"

    # System-One Decision Model (Azure Foundry Microsoft-Decision-1.1 / Jev)
    decision_provider: str = "mock"
    azure_foundry_endpoint: str = ""
    azure_foundry_model: str = "Decision-1.1"
    azure_foundry_api_key: str = ""
    azure_foundry_bearer_token: str = ""
    use_azure_default_credential: bool = False

    # Retrieval & Chunking defaults
    retriever_mode: str = "hybrid"
    chunking_mode: str = "structure"
    top_k: int = 4
    rrf_k: int = 60

    # Tunable Decision Model thresholds (Handbook Ch. 9.5 & Ch. 13)
    threshold_context_sufficient: float = 0.55
    threshold_grounded: float = 0.65
    threshold_indirect_injection: float = 0.70


def get_settings() -> Settings:
    """Loads settings from project2-enterprise-rag/.env and process environment variables."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "mock").strip().lower(),
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
        deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").strip(),
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        openai_compat_base_url=os.getenv("OPENAI_COMPAT_BASE_URL", "").strip(),
        openai_compat_api_key=os.getenv("OPENAI_COMPAT_API_KEY", "").strip(),
        openai_compat_model=os.getenv("OPENAI_COMPAT_MODEL", "").strip(),
        judge_llm_provider=os.getenv("JUDGE_LLM_PROVIDER", "mock").strip().lower(),
        decision_provider=os.getenv("DECISION_PROVIDER", "mock").strip().lower(),
        azure_foundry_endpoint=os.getenv("AZURE_FOUNDRY_ENDPOINT", "").strip(),
        azure_foundry_model=os.getenv("AZURE_FOUNDRY_MODEL", "Decision-1.1").strip(),
        azure_foundry_api_key=os.getenv("AZURE_FOUNDRY_API_KEY", "").strip(),
        azure_foundry_bearer_token=os.getenv("AZURE_FOUNDRY_BEARER_TOKEN", "").strip(),
        use_azure_default_credential=(
            os.getenv("USE_AZURE_DEFAULT_CREDENTIAL", "false").strip().lower() == "true"
        ),
        retriever_mode=os.getenv("RETRIEVER_MODE", "hybrid").strip().lower(),
        chunking_mode=os.getenv("CHUNKING_MODE", "structure").strip().lower(),
        top_k=int(os.getenv("TOP_K", "4")),
        rrf_k=int(os.getenv("RRF_K", "60")),
        threshold_context_sufficient=float(os.getenv("THRESHOLD_CONTEXT_SUFFICIENT", "0.55")),
        threshold_grounded=float(os.getenv("THRESHOLD_GROUNDED", "0.65")),
        threshold_indirect_injection=float(os.getenv("THRESHOLD_INDIRECT_INJECTION", "0.70")),
    )
