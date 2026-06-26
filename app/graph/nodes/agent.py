"""
agent.py
────────
The agentic tool-calling node — the raw Groq loop, now STREAMING the final answer.

This is intentionally NOT converted to LangGraph's ToolNode / ChatGroq.bind_tools.
The native Groq `tools=` + `dispatch_tool` loop lives here, isolated in one node.

Streaming model:
  • Every model call in the loop is made with `stream=True`. Tool-call deltas are
    accumulated (assembled across chunks by index); when a turn produces tool
    calls we run them and loop again. When a turn produces no tool calls, that is
    the final answer and its content tokens are pushed to the LangGraph custom
    stream as they arrive.
  • `get_stream_writer()` returns a real writer only under `graph.astream(
    stream_mode="custom")` (the /chat_stream path). Under `graph.ainvoke` (the
    /chat path) it's a no-op, so the SAME node serves both endpoints.
  • Note: a tool-call turn almost always has empty content, so emitting content
    deltas as they arrive is safe in practice. If a model ever emits preamble
    text *before* deciding to call a tool, that preamble would stream too — an
    acceptable trade for a counselor bot.

Memory model (unchanged):
  • `state["messages"]` is the checkpointed conversation — clean
    {role: user|assistant, content} turns, persisted per thread (user_id).
  • The call payload is rebuilt fresh each turn as
        [system(rag_context + chat_history)] + prior_turns + [new user msg]
    so per-turn RAG context is never frozen into persisted history.
  • In-turn tool scaffolding stays local; only the new user turn and the final
    assistant reply are appended to memory.
"""

from __future__ import annotations

import json

from app.config import settings
from app.graph.state import GraphState
from app.services.llm import get_groq_client
from wellbeing.prompt import SYSTEM_PROMPT
from wellbeing.registry import TOOLS, dispatch_tool

try:
    # LangGraph custom-stream writer. No-op outside a streaming run.
    from langgraph.config import get_stream_writer
except Exception:  # noqa: BLE001
    get_stream_writer = None


def _build_system_message(rag_context: str, chat_history_str: str) -> dict:
    content = SYSTEM_PROMPT.replace("{rag_response}", rag_context).replace(
        "{recent_chat_history}", chat_history_str
    )
    return {"role": "system", "content": content}


def _get_writer():
    """LangGraph custom-stream writer, or a no-op if we're not streaming."""
    if get_stream_writer is None:
        return lambda *a, **k: None
    try:
        return get_stream_writer()
    except Exception:  # noqa: BLE001 — not inside a streaming context
        return lambda *a, **k: None


def agent(state: GraphState, verbose: bool = True) -> dict:
    client = get_groq_client()
    writer = _get_writer()
    user_data = state["dossier"]
    user_input = state["message"]
    rag_context = state.get("rag_context", "NULL")
    chat_history_str = state.get("chat_history_str", "")

    # Prior clean turns loaded from the checkpoint (empty on first turn).
    prior_turns = state.get("messages", []) or []
    user_msg = {"role": "user", "content": user_input}

    # Working payload for the model call (system + memory + new user turn).
    messages = [_build_system_message(rag_context, chat_history_str)]
    messages.extend(prior_turns)
    messages.append(user_msg)

    ai_response_text = ""
    while True:
        stream = client.chat.completions.create(
            model=settings.AGENT_MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=settings.AGENT_MAX_TOKENS,
            stream=True,
        )

        content_parts: list[str] = []
        tool_calls_acc: dict[int, dict] = {}

        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            # Stream answer tokens to the client (no-op when not streaming).
            if getattr(delta, "content", None):
                content_parts.append(delta.content)
                writer({"type": "token", "content": delta.content})

            # Accumulate tool-call deltas, assembled across chunks by index.
            if getattr(delta, "tool_calls", None):
                for tcd in delta.tool_calls:
                    slot = tool_calls_acc.setdefault(
                        tcd.index, {"id": None, "name": "", "arguments": ""}
                    )
                    if tcd.id:
                        slot["id"] = tcd.id
                    if tcd.function and tcd.function.name:
                        slot["name"] += tcd.function.name
                    if tcd.function and tcd.function.arguments:
                        slot["arguments"] += tcd.function.arguments

        content_text = "".join(content_parts)

        # Tool-call turn → record assistant msg + tool results, then loop again.
        if tool_calls_acc:
            ordered = [tool_calls_acc[i] for i in sorted(tool_calls_acc)]
            messages.append({
                "role": "assistant",
                "content": content_text,
                "tool_calls": [
                    {
                        "id": t["id"],
                        "type": "function",
                        "function": {"name": t["name"], "arguments": t["arguments"]},
                    }
                    for t in ordered
                ],
            })

            for t in ordered:
                fn_name = t["name"]
                try:
                    fn_args = json.loads(t["arguments"] or "{}")
                except json.JSONDecodeError:
                    fn_args = {}

                if verbose:
                    args_str = ", ".join(f"{k}={v!r}" for k, v in fn_args.items()) if fn_args else ""
                    print(f"  🔧 {fn_name}({args_str})")

                result_str = dispatch_tool(fn_name, fn_args, user_data)
                messages.append({"role": "tool", "tool_call_id": t["id"], "content": result_str})
            continue

        # No tool calls → this was the final answer.
        ai_response_text = content_text
        messages.append({"role": "assistant", "content": content_text})
        break

    # Persist only the clean user + assistant turns to checkpointed memory
    # (the append reducer adds these to the existing history).
    return {
        "response": ai_response_text,
        "messages": [user_msg, {"role": "assistant", "content": ai_response_text}],
    }
