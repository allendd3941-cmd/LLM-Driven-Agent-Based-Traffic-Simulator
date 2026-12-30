from pathlib import Path
from . import llm_client
from . import prompt_store
from . import rag_store
from . import rag_query
from .agent_profile import run_agent_profile
from .perception import run_perception, global_situation_text, agents_situation_text
from .output_engine import output_process

BASE_DIR = Path(__file__).resolve().parent
FILE_NAME = Path(__file__).stem

SYSTEM_PROMPT_PATH = BASE_DIR / "prompts" / "system_prompt.txt"
USER_PROMPT_PATH = BASE_DIR / "prompts" / "decision_making_prompt.txt"
OUTPUT_PATH = BASE_DIR.parent.parent / "output"

with open(SYSTEM_PROMPT_PATH, encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read()

with open(USER_PROMPT_PATH, encoding="utf-8") as f:
    USER_PROMPT = f.read()

prompt_store.register_default("decision_making", USER_PROMPT)

count = 0

# JSON schema for constrained decoding. Keep it consistent with the output structure in
# decision_making_prompt.txt and the key aliases in response_parser.
DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "agents": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "agent name": {"type": "string"},
                    "action mode": {
                        "type": "string",
                        "enum": ["fast", "tolerate_congestion", "avoid_congestion"],
                    },
                    "vehicle_type": {"type": "string", "enum": ["motorcycle", "car"]},
                    "reason": {"type": "string"},
                },
                "required": ["agent name", "action mode", "vehicle_type", "reason"],
            },
        }
    },
    "required": ["agents"],
}


def run_decision_making(agent_profile_data, perception_data, output: bool= False):
    """Return (raw LLM text, RAG provenance).

    Provenance lists the hits retrieved for this batch ([] in single mode). It is returned rather
    than kept in a module global because batches may run concurrently.
    """
    global count
    count += 1

    # RAG: retrieve once per batch, not per agent. "multi" fuses three subqueries with RRF; "single"
    # uses the perception text as the only query.
    rag_ctx = ""
    provenance: list[dict] = []
    if rag_store.enabled and rag_store.has_docs():
        if rag_store.query_mode == "single":
            chunks = rag_store.retrieve(str(perception_data), k=rag_store.DEFAULT_K)
        else:
            subqueries = rag_query.build_subqueries(str(perception_data), str(agent_profile_data))
            if rag_store.hyde_active():
                subqueries = {tag: rag_query.hyde_expand(q, llm_client.generate)
                              for tag, q in subqueries.items()}
            provenance = rag_store.retrieve_multi(subqueries)
            chunks = [h["chunk"] for h in provenance]
        if chunks:
            rag_ctx = "[Reference knowledge (RAG; take into account where reasonable)]\n" + "\n---\n".join(chunks) + "\n\n"

    # Prefix caching: system prompt, template and network-wide traffic are identical for every batch
    # of a step, so they come first; the RAG context and per-vehicle status differ per batch and go
    # last.
    global_block = global_situation_text(perception_data)
    agents_block = agents_situation_text(perception_data)
    user_prompt = f'''{prompt_store.get("decision_making")} \n
    {global_block}\n
    {rag_ctx}{agents_block}\n
    "agent profile data" is as follows:\n
    {agent_profile_data}
    '''

    final_response = llm_client.generate(
        user_prompt, system=SYSTEM_PROMPT,
        options={"seed": 42}, label=FILE_NAME, fmt=DECISION_SCHEMA)

    if output:
        output_path = OUTPUT_PATH / f"{FILE_NAME}_output_{count}.txt"
        output_process(final_response, output_path, FILE_NAME)

    return final_response, provenance

if __name__ == "__main__":
    agent_profile_data = run_agent_profile()
    perception_data = run_perception()
    run_decision_making(agent_profile_data, perception_data, output=False)
