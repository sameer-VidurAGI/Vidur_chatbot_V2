"""
system.py
─────────
Prompt templates.

  • SYSTEM_PROMPT  — re-exported from `wellbeing.prompt` so the counselor system
                    prompt stays a single source of truth (it's tightly coupled to
                    the wellbeing tool schema). Contains `{rag_response}` and
                    `{recent_chat_history}` placeholders filled per-turn.
  • CLASSIFY_PROMPT — the query-router prompt, lifted out of the old
                    `utils.classify_input`. `{user_input}` is filled per-turn.
"""

from __future__ import annotations

from wellbeing.prompt import SYSTEM_PROMPT  # noqa: F401  (re-exported)

CLASSIFY_PROMPT = """
You are a highly intelligent Query Routing AI for a wellness and health application.
Your only job is to analyze the user's input and classify it into EXACTLY ONE of the following 8 categories.

### CATEGORY DEFINITIONS
1. Conversational: Simple greetings, pleasantries, follow-up acknowledgments, or clarifications.
2. Intrinsic: General knowledge questions or text-processing tasks (summarization, translation) that the LLM can answer using its base training without needing external documents.
3. External: Queries requiring factual medical, psychological, Ayurvedic, or lifestyle knowledge that must be retrieved from our external document database.
4. Personal: Queries explicitly asking about the user's past conversations, uploaded data, logs, or personal history.
5. Hybrid: Queries that require BOTH fetching the user's personal data AND fetching external wellness documents to form a complete answer.
6. Analytical: Deeply complex queries that require fetching personal data, fetching external documents, AND performing heavy cross-referencing, trend analysis, or complex reasoning.

### EXAMPLES
User: "Hi, good morning!"
Category: Conversational

User: "That makes sense, thank you."
Category: Conversational

User: "What is the capital of France?"
Category: Intrinsic

User: "Can you fix the grammar in this paragraph I just pasted?"
Category: Intrinsic

User: "What are the benefits of Ashwagandha according to Ayurveda?"
Category: External

User: "What are the best yoga poses for lower back pain?"
Category: External

User: "What did I say my sleep score was last Tuesday?"
Category: Personal

User: "Summarize my journal entries from last week."
Category: Personal
User: "Based on the diet plan I uploaded yesterday, what Ayurvedic herbs should I add to my meals?"
Category: Hybrid
User: "Looking at my mood tracker history for the last month and cross-referencing it with psychological research on seasonal affective disorder, what holistic lifestyle changes should I prioritize?"
Category: Analytical

### INSTRUCTIONS
Analyze the user's input below.
Respond with ONLY ONE WORD: the exact name of the category. Do not add any punctuation, explanations, or formatting.

User Input: {user_input}
Category:
"""
