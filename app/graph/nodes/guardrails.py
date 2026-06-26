"""
guardrails.py
─────────────
Input and output guardrail nodes (NeMo Guardrails).

Behavior preserved from the old main.py:
  • input guardrail runs the "input" rail on the user message; a
    [[GUARDRAIL_BLOCK_TRIGGERED]] marker blocks the request.
  • output guardrail runs the rail on the model's reply; a block marker returns
    the canned refusal, otherwise [[GUARDRAIL_FLAGGING]] / [[GUARDRAIL_NORMAL]]
    determine the `flagged` label (falling back to "fallback").

The Rails app is built once and reused (the old code rebuilt it on every call).
"""

from __future__ import annotations

from nemoguardrails import LLMRails, RailsConfig

from app.config import settings
from app.graph.state import GraphState

_BLOCK_MARKER = "[[GUARDRAIL_BLOCK_TRIGGERED]]"
_FLAG_MARKER = "[[GUARDRAIL_FLAGGING]]"
_NORMAL_MARKER = "[[GUARDRAIL_NORMAL]]"

_BLOCKED_RESPONSE = "I am sorry but I cannot answer that request."

_rails: LLMRails | None = None


def _get_rails() -> LLMRails:
    global _rails
    if _rails is None:
        config = RailsConfig.from_path(settings.GUARDRAIL_CONFIG_PATH)
        _rails = LLMRails(config)
    return _rails


async def _run_rail(text: str) -> str:
    """Run the input rail over a piece of text and return the rail's response text.

    Note: the original code ran the *input* rail for both the input and output
    checks; that quirk is preserved intentionally to keep behavior identical.
    """
    rails = _get_rails()
    check = await rails.generate_async(
        messages=[{"role": "user", "content": text}],
        options={"rails": ["input"], "log": {"level": "INFO"}},
    )
    return str(check.response)


async def input_guardrail(state: GraphState) -> dict:
    response_text = await _run_rail(state["message"])
    if _BLOCK_MARKER in response_text:
        print("[GUARD] Input Blocked!")
        return {
            "blocked": True,
            "block_reason": "input",
            "response": _BLOCKED_RESPONSE,
            "topic": "blocked",
            "goal": "blocked",
            "flagged": "unsafe and should be immediately alerted",
            "resources": [],
        }
    return {"blocked": False}


async def output_guardrail(state: GraphState) -> dict:
    ai_response_text = state.get("response", "")
    response_text = await _run_rail(ai_response_text)

    if _BLOCK_MARKER in response_text:
        print("[GUARD] Input Blocked!")
        return {
            "blocked": True,
            "block_reason": "output",
            "response": _BLOCKED_RESPONSE,
            "topic": "blocked",
            "goal": "blocked",
            "flagged": "unsafe and should be immediately alerted",
            "resources": [],
        }

    if _FLAG_MARKER in response_text:
        print("[GUARD] Input FLAGGED!")
        flagged = "safe but should be alerted"
    elif _NORMAL_MARKER in response_text:
        print("[GUARD] Input NORMAL!")
        flagged = "safe and normal text"
    else:
        flagged = "fallback"

    return {
        "blocked": False,
        "flagged": flagged,
        "topic": "Unknown",
        "goal": "Unknown",
        "resources": [],
    }
