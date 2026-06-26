"""
context.py
──────────
load_context node: fetch the user's wellbeing dossier and recent chat history.

Mirrors the old main.py:
    user_data = extract_dossier(userid)
    chat_history_str = extract_chats(collection, userid, ncon)
"""

from __future__ import annotations

from app.config import settings
from app.graph.state import GraphState
from app.services.mongo import extract_chats, extract_dossier, get_chat_collection


def load_context(state: GraphState) -> dict:
    user_id = state["user_id"]
    dossier = extract_dossier(user_id)
    collection = get_chat_collection()
    chat_history_str = extract_chats(collection, user_id, settings.DEFAULT_NCON)
    return {"dossier": dossier, "chat_history_str": chat_history_str}
