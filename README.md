---
title: Vidur Chatbot V1.1
emoji: 🌖
colorFrom: yellow
colorTo: yellow
sdk: docker
pinned: false
short_description: this is the version 2 of the Vidur Chatbot
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

# Vidur Chatbot — LangGraph pipeline

The `/chat` pipeline is built as an explicit LangGraph state machine. All
orchestration lives in **`app/`**; see [`app/README.md`](app/README.md) for the
graph diagram, node layout, and memory model.

## Structure

| Path | What it is |
|------|------------|
| `app/` | The LangGraph pipeline (nodes, builder, services, RAG, prompts, FastAPI entrypoint). |
| `wellbeing/` | The 17 wellbeing tools (`TOOLS`, `dispatch_tool`) + system prompt, reused by the agent node. |
| `config/` | NeMo Guardrails config (input/output rails). |
| `all_content/` | RAG source texts (vector stores are built from these on first run). |
| `.env` | Secrets + model/runtime config (gitignored; copy from `.env.example`). |

## Run

```bash
pip install -r requirements.txt
cp .env.example .env          # then fill in keys
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Entrypoint: **`app.main:app`** (run from this directory, not from inside `app/`).
