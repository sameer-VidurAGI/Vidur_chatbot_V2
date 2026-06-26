"""
state.py
────────
The single typed state object that flows through the graph.

`messages` holds raw Groq-format dicts (role/content/tool_calls/tool results) and
is the conversation memory persisted by the checkpointer per thread (user_id).
It uses an append reducer so each node *adds* to history instead of replacing it.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict


def append_messages(left: list[dict] | None, right: list[dict] | None) -> list[dict]:
    """Reducer: concatenate new raw Groq-format message dicts onto existing history."""
    return (left or []) + (right or [])


class GraphState(TypedDict, total=False):
    # ── inputs ──
    user_id: str
    username: str
    message: str
    mode: str

    # ── working ──
    dossier: dict                       # user_data from userwellbeingdossiers
    chat_history_str: str               # rendered recent history (analytics / back-compat)
    classification: str                 # conversational | intrinsic | external | personal | hybrid | analytical
    rag_context: str                    # "NULL" or condensed RAG output
    messages: Annotated[list[dict], append_messages]   # checkpointed conversation

    # ── outputs ──
    response: str
    topic: str
    goal: str
    flagged: str
    resources: list[dict[str, Any]]

    # ── control ──
    blocked: bool
    block_reason: str
