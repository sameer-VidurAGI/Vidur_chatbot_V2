"""
retrieve.py
───────────
retrieve (RAG) node: only entered for non-conversational / non-intrinsic queries
(the routing in builder.py enforces that, matching the old main.py condition).

Mirrors:
    llm_decision = get_rag_response(user_input, qa_chains, retriever)
    if llm_decision is None: llm_decision = "NULL"
"""

from __future__ import annotations

from app.graph.state import GraphState
from app.rag.pipeline import get_rag_response


def retrieve(state: GraphState) -> dict:
    llm_decision = get_rag_response(state["message"])
    if llm_decision is None:
        llm_decision = "NULL"
    print(llm_decision)
    return {"rag_context": llm_decision}
