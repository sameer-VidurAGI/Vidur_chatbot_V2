"""
persist.py
──────────
persist node: write the {human, ai} analytics document to the chat collection.

Mirrors the old main.py persistence block. This runs only on the success path
(not when a guardrail blocked the turn), matching the original control flow.
The LangGraph checkpointer handles live conversation memory separately; this
write keeps the existing analytics/dossier collection format intact.
"""

from __future__ import annotations

from datetime import datetime

from app.graph.state import GraphState
from app.services.mongo import get_chat_collection


def persist(state: GraphState) -> dict:
    collection = get_chat_collection()
    if collection is not None:
        chat_document = {
            "user_id": state["user_id"],
            "username": state["username"],
            "timestamp": datetime.now(),
            "conversation": {
                "human": state["message"],
                "ai": state.get("response", ""),
            },
        }
        try:
            collection.insert_one(chat_document)
            print("Saved to DB")
        except Exception as e:  # noqa: BLE001
            print(f"Failed to save to DB: {e}")
    return {}
