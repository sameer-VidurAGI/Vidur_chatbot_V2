"""
config.py
─────────
Single source of truth for secrets, model names, and paths.

All API keys come from the environment (loaded from `Vidur_Chatbot_V1.1/.env`).
Nothing secret is hardcoded here. `settings` is imported everywhere a key,
model name, or path is needed.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Repo root = Vidur_Chatbot_V1.1/ (this file lives in app/). Load .env from there
# explicitly so it works regardless of the process's current working directory.
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


class Settings:
    # ── LLM providers ──
    GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")
    NVIDIA_API_KEY: str | None = os.getenv("NVIDIA_API_KEY")

    # ── MongoDB ──
    CONNECTION_STRING: str | None = os.getenv("CONNECTION_STRING")
    DB_NAME: str | None = os.getenv("DB_NAME")
    COLLECTION_NAME: str | None = os.getenv("COLLECTION_NAME")
    DOSSIER_COLLECTION: str = os.getenv("DOSSIER_COLLECTION", "userwellbeingdossiers")
    CHECKPOINT_COLLECTION: str = os.getenv("CHECKPOINT_COLLECTION", "langgraph_checkpoints")

    # ── Models ──
    AGENT_MODEL: str = os.getenv("AGENT_MODEL", "openai/gpt-oss-120b")
    CLASSIFIER_MODEL: str = os.getenv("CLASSIFIER_MODEL", "llama-3.1-8b-instant")
    RAG_MODEL: str = os.getenv("RAG_MODEL", "openai/gpt-oss-120b")

    # ── Guardrails / paths ──
    GUARDRAIL_CONFIG_PATH: str = os.getenv("GUARDRAIL_CONFIG_PATH", "./config")
    RAG_BASE_DIRECTORY: str = os.path.join(os.getcwd(), "all_content")
    RAG_CATEGORIES: list[str] = ["Ayurveda", "Lifestyle", "psychology", "Yoga", "Mental_health"]

    # ── RAG retrieval ──
    # Embedding model used for both ingestion and query encoding. bge-base is a
    # stronger 768-d retriever than the old all-MiniLM-L6-v2 (384-d).
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    # Single consolidated Chroma store (all categories live here, tagged via the
    # `category` metadata field). Replaces the old per-category chroma_db_* dirs.
    RAG_PERSIST_DIR: str = os.getenv("RAG_PERSIST_DIR", "chroma_db_unified")
    RAG_COLLECTION_NAME: str = os.getenv("RAG_COLLECTION_NAME", "wellbeing_unified")
    # Final number of chunks handed to the condenser, AFTER reranking.
    RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "5"))
    # Candidates pulled from EACH retriever (dense + BM25) before reranking.
    RAG_FETCH_K: int = int(os.getenv("RAG_FETCH_K", "20"))
    # Cross-encoder used to rerank the merged dense+sparse candidate pool.
    RERANK_MODEL: str = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # ── Behavior ──
    DEFAULT_NCON: int = 3
    AGENT_MAX_TOKENS: int = 1024

    def require(self, name: str) -> str:
        """Fetch a required setting or raise a clear error if it's missing."""
        value = getattr(self, name, None)
        if not value:
            raise RuntimeError(
                f"Required setting '{name}' is not set. "
                f"Add it to {ROOT_DIR / '.env'} (see .env.example)."
            )
        return value


settings = Settings()

# NeMo Guardrails' `nvidia_ai_endpoints` engine reads the key from the process
# environment, so make sure it's exported (was previously hardcoded in main.py).
if settings.NVIDIA_API_KEY:
    os.environ.setdefault("NVIDIA_API_KEY", settings.NVIDIA_API_KEY)
