"""
llm.py
──────
Centralized LLM clients. Keys and model names come from `settings`.

  • groq_client : raw Groq SDK client used by the agentic tool-calling node
                  (kept exactly as the original loop expects it).
  • llm         : ChatGroq for RAG key-extraction / condensing (big model).
  • llm2        : ChatGroq for fast input classification (small model).
"""

from __future__ import annotations

from functools import lru_cache

from groq import Groq
from langchain_groq import ChatGroq

from app.config import settings


@lru_cache(maxsize=1)
def get_groq_client() -> Groq:
    """Raw Groq SDK client for the agent's native tool-calling loop."""
    return Groq(api_key=settings.require("GROQ_API_KEY"))


@lru_cache(maxsize=1)
def get_rag_llm() -> ChatGroq:
    """Larger model used to condense/extract RAG context."""
    return ChatGroq(
        api_key=settings.require("GROQ_API_KEY"),
        model=settings.RAG_MODEL,
        temperature=0.7,
        max_tokens=500,
        model_kwargs={"top_p": 0.9, "presence_penalty": 0.5, "frequency_penalty": 0.4},
    )


@lru_cache(maxsize=1)
def get_classifier_llm() -> ChatGroq:
    """Small, fast model used for input routing/classification."""
    return ChatGroq(
        api_key=settings.require("GROQ_API_KEY"),
        model=settings.CLASSIFIER_MODEL,
        temperature=0.7,
        max_tokens=500,
        model_kwargs={"top_p": 0.9, "presence_penalty": 0.5, "frequency_penalty": 0.4},
    )
