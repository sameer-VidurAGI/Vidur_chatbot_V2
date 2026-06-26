"""
main.py (app)
─────────────
Thin FastAPI layer. All orchestration lives in the LangGraph pipeline; the
endpoint just maps the request to initial state, runs the graph under the user's
thread, and maps final state back to the response model.

Run:  uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
from typing import List

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.graph.builder import get_graph

app = FastAPI(title="Sattva AI API")


# ── request / response models (unchanged from the original) ──
class ChatRequest(BaseModel):
    user_id: str
    username: str
    message: str
    mode: str


class ResourceItem(BaseModel):
    title: str
    url: str


class ChatResponse(BaseModel):
    response: str
    topic: str
    goal: str
    flagged: str
    resources: List[ResourceItem]


@app.get("/")
def health_check():
    return {"status": "active", "service": "Sattva AI"}


@app.post("/cron_test")
async def cron_test():
    return "Hello Cron Tester"


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        graph = get_graph()

        initial_state = {
            "user_id": request.user_id,
            "username": request.username,
            "message": request.message,
            "mode": request.mode,
            # defaults so a clean (non-blocked) turn always has these set
            "topic": "Unknown",
            "goal": "Unknown",
            "flagged": "fallback",
            "resources": [],
        }

        # thread_id = user_id → checkpointer restores/persists that user's memory
        config = {"configurable": {"thread_id": request.user_id}}
        final_state = await graph.ainvoke(initial_state, config=config)

        resources = [ResourceItem(**r) for r in final_state.get("resources", [])]
        return ChatResponse(
            response=final_state.get("response", ""),
            topic=final_state.get("topic", "Unknown"),
            goal=final_state.get("goal", "Unknown"),
            flagged=final_state.get("flagged", "fallback"),
            resources=resources,
        )
    except Exception as e:  # noqa: BLE001
        print(f"Error processing request: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat_stream")
async def chat_stream_endpoint(request: ChatRequest):
    """SSE streaming variant of /chat.

    Streams the agent's answer token-by-token as Server-Sent Events, then a final
    metadata event. Runs through the SAME graph as /chat (so checkpointer memory
    and the parallel pre-steps are preserved); the agent node pushes tokens onto
    LangGraph's custom stream.

    NOTE: Swagger UI will NOT render this incrementally — it buffers the whole
    response. Test with `curl -N`, Postman, or a fetch/ReadableStream frontend.

    Event shapes (each line is `data: <json>\\n\\n`):
        {"type": "token",    "content": "..."}     # answer text, streamed
        {"type": "metadata", "topic": ..., "goal": ..., "flagged": ..., "resources": [...]}
        {"type": "done"}
        {"type": "error",    "content": "..."}
    """
    graph = get_graph()

    initial_state = {
        "user_id": request.user_id,
        "username": request.username,
        "message": request.message,
        "mode": request.mode,
        # defaults so a clean (non-blocked) turn always has these set
        "topic": "Unknown",
        "goal": "Unknown",
        "flagged": "fallback",
        "resources": [],
    }
    # thread_id = user_id → checkpointer restores/persists that user's memory
    config = {"configurable": {"thread_id": request.user_id}}

    async def event_generator():
        final_state = None
        try:
            # "custom" → token writes from the agent node; "values" → full state
            # after each superstep (we keep the latest as final_state).
            async for mode, chunk in graph.astream(
                initial_state, config=config, stream_mode=["custom", "values"]
            ):
                if mode == "custom":
                    token = (chunk or {}).get("content", "")
                    if token:
                        yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
                elif mode == "values":
                    final_state = chunk

            # If the input guardrail blocked, the agent never ran (no tokens were
            # streamed) — emit the canned refusal the guardrail placed in state.
            if final_state and final_state.get("blocked"):
                yield f"data: {json.dumps({'type': 'token', 'content': final_state.get('response', '')})}\n\n"

            # ── (FUTURE) STREAM-THEN-GUARD with retract ──────────────────────
            # An output safety net WITHOUT losing streaming: once the answer has
            # streamed, run the output guardrail on the full text; if it blocks,
            # tell the client to retract what it showed and replace it with the
            # refusal. Uncomment to enable (no graph change needed):
            #
            # from app.graph.nodes.guardrails import output_guardrail
            # full_text = (final_state or {}).get("response", "")
            # if full_text and not (final_state or {}).get("blocked"):
            #     guard = await output_guardrail({"response": full_text})
            #     if guard.get("blocked"):
            #         yield f"data: {json.dumps({'type': 'retract'})}\n\n"
            #         yield f"data: {json.dumps({'type': 'token', 'content': guard.get('response', '')})}\n\n"
            #         final_state = {**(final_state or {}), **guard}

            # Final metadata event (flagged / resources / topic / goal).
            meta = {
                "type": "metadata",
                "topic": (final_state or {}).get("topic", "Unknown"),
                "goal": (final_state or {}).get("goal", "Unknown"),
                "flagged": (final_state or {}).get("flagged", "fallback"),
                "resources": (final_state or {}).get("resources", []),
            }
            yield f"data: {json.dumps(meta)}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as e:  # noqa: BLE001
            print(f"Error streaming request: {e}")
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
