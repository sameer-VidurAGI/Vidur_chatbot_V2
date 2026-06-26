# Vidur Chatbot V1.1 — LangGraph pipeline (`app/`)

This package re-expresses the original `main.py` `/chat` pipeline as an explicit
LangGraph state machine. **Behavior is preserved** — same models, prompts,
guardrails, RAG, tools, and persistence. Only the *organization* changed.

The old `main.py` / `utils.py` remain in place and runnable until parity is
verified and we cut over (see **Cutover** below).

## Flow

```
START
  → input_guardrail ──blocked?──► END
                     └─else─────► load_context → classify
classify ──(conversational | intrinsic)──► agent
         └─(else: external/personal/hybrid/analytical)──► retrieve → agent
agent → output_guardrail ──blocked?──► END
                          └─else─────► persist → END
```

> Note: matching the original condition, RAG is skipped **only** for
> `conversational` / `intrinsic`. `personal` also runs RAG (as it did before).

## Layout

| Path | Responsibility |
|------|----------------|
| `app/config.py` | All secrets/models/paths from `.env`. Single source of truth. Exports `settings`. |
| `app/graph/state.py` | `GraphState` TypedDict + `messages` append-reducer (checkpointed memory). |
| `app/graph/builder.py` | Wires nodes + conditional edges, compiles with the checkpointer. `get_graph()`. |
| `app/graph/nodes/guardrails.py` | `input_guardrail`, `output_guardrail` (NeMo Rails singleton). |
| `app/graph/nodes/context.py` | `load_context` — dossier + recent chat history. |
| `app/graph/nodes/classify.py` | `classify` + `classify_input` (small-model router). |
| `app/graph/nodes/retrieve.py` | `retrieve` — RAG condensing. |
| `app/graph/nodes/agent.py` | `agent` — the **raw Groq tool loop**, kept intact. |
| `app/graph/nodes/persist.py` | `persist` — writes `{human, ai}` analytics doc. |
| `app/services/mongo.py` | Cached MongoClient; `extract_dossier`, `extract_chats`, collections. |
| `app/services/llm.py` | Raw Groq client + `ChatGroq` (RAG / classifier) instances. |
| `app/rag/pipeline.py` | `initialize_rag`, `get_rag_response` (lazy singleton vector stores). |
| `app/prompts/` | `SYSTEM_PROMPT` (re-exported from `wellbeing`) + `CLASSIFY_PROMPT`. |
| `app/main.py` | Thin FastAPI: request → `graph.ainvoke` → response. |
| `wellbeing/` | **Reused as-is** — `TOOLS` + `dispatch_tool` + analytics/core tools. |

## Memory model

- **Live memory:** MongoDB checkpointer, `thread_id = user_id`. The graph
  restores/persists the clean conversation turns automatically. Falls back to an
  in-memory saver if Mongo isn't configured, so the graph always compiles.
- **Analytics docs:** the `persist` node still writes the original
  `{user_id, username, timestamp, conversation:{human, ai}}` document to your
  existing collection — format untouched for downstream dossier/analytics jobs.
- Per-turn RAG context is injected fresh into the system message at call time and
  is **not** frozen into persisted history.

## Configuration

All secrets moved out of source into `.env` (gitignored). Copy `.env.example`
→ `.env` and fill in:

```
GROQ_API_KEY=...
NVIDIA_API_KEY=...          # exported to os.environ for NeMo's nvidia engine
CONNECTION_STRING=...       # MongoDB
DB_NAME=...
COLLECTION_NAME=...
DOSSIER_COLLECTION=userwellbeingdossiers
CHECKPOINT_COLLECTION=langgraph_checkpoints
AGENT_MODEL=openai/gpt-oss-120b
CLASSIFIER_MODEL=llama-3.1-8b-instant
RAG_MODEL=openai/gpt-oss-120b
GUARDRAIL_CONFIG_PATH=./config
```

(The previously hardcoded NVIDIA key in `main.py` and Groq key in
`wellbeing/agent.py` now come from here.)

## Run

```bash
pip install -r requirements.txt           # adds langgraph-checkpoint-mongodb
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Status

Cutover is complete. The old entrypoint (`main.py`) and all superseded modules
(`utils.py`, `input_to_llm.py`, `prompts.py`, `configure.py`, `basic_tools.py`,
`main2.py`, the test notebooks, and `wellbeing/agent.py`) have been removed. The
Dockerfile entrypoint is `app.main:app`.

Before relying on it in production, run a parity check in the deploy env (where
all deps are installed): send a few representative messages and confirm
`response` / `flagged` / tool-call behavior matches expectations.
```
