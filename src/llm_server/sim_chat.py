"""Answer user questions about the current simulation state with the LLM (read-only).

Only the state text built by the engine and the question are sent. On failure the caller shows the
state text instead.
"""

from __future__ import annotations

from . import llm_client

SYSTEM_PROMPT = (
    "You are the assistant of a traffic-simulation digital twin. Answer the user's question concisely "
    "in English, based ONLY on the provided 'current simulation state'; do not invent data that was not "
    "given; if the state does not contain the answer, say so plainly."
)


def run_sim_chat(state_text: str, question: str) -> str:
    prompt = (
        f"[Current simulation state]\n{state_text}\n\n"
        f"[User question]\n{question}\n\n"
        "Answer based on the state above:"
    )
    return llm_client.generate(
        prompt, system=SYSTEM_PROMPT, options={"seed": 42}, label="sim_chat")
