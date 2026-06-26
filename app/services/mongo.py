"""
mongo.py
────────
All MongoDB access in one place. Consolidates what used to be split between
`utils.get_mongo_collection` and `input_to_llm.{extract_dossier, extract_chats}`.

A single cached MongoClient is reused across requests (the old code opened a new
client per call). Connection details come from `settings`, never hardcoded.
"""

from __future__ import annotations

import certifi
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

from app.config import settings

_client: MongoClient | None = None


def get_client() -> MongoClient | None:
    """Return a process-wide cached MongoClient (TLS via certifi)."""
    global _client
    if _client is not None:
        return _client
    try:
        _client = MongoClient(settings.require("CONNECTION_STRING"), tlsCAFile=certifi.where())
        return _client
    except Exception as e:  # noqa: BLE001 — preserve original lenient behavior
        print(f"Error connecting to Mongo: {e}")
        return None


def get_database() -> Database | None:
    client = get_client()
    if client is None:
        return None
    return client[settings.require("DB_NAME")]


def get_chat_collection() -> Collection | None:
    """The conversation/analytics collection (human/ai docs)."""
    db = get_database()
    if db is None:
        return None
    return db[settings.require("COLLECTION_NAME")]


def extract_dossier(user_id: str):
    """Latest wellbeing dossier for a user, or a string sentinel if unavailable."""
    db = get_database()
    if db is None:
        return "collection not found"

    collection = db[settings.DOSSIER_COLLECTION]
    cursor = collection.find({"user_id": user_id}).sort("updated_at", -1).limit(1)
    last_doc = list(cursor)
    if not last_doc:
        return "dossier not found"
    return last_doc[0]


def extract_chats(collection: Collection | None, user_id: str, limit: int) -> str:
    """Render the last `limit` human/ai turns into a plain-text history block."""
    if collection is None:
        return "No database connection."

    cursor = collection.find({"user_id": user_id}).sort("timestamp", -1).limit(limit)
    recent_chats = list(cursor)[::-1]
    if not recent_chats:
        return "No previous conversation history."

    formatted_history = ""
    for doc in recent_chats:
        human_msg = doc["conversation"]["human"]
        ai_msg = doc["conversation"]["ai"]
        formatted_history += f"Human: {human_msg}\nAI: {ai_msg}\n\n"
    return formatted_history
