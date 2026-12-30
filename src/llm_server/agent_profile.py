from pathlib import Path
from . import llm_client
from . import prompt_store
from .output_engine import output_process

BASE_DIR = Path(__file__).resolve().parent
FILE_NAME = Path(__file__).stem

SYSTEM_PROMPT_PATH = BASE_DIR / "prompts" / "system_prompt.txt"
USER_PROMPT_PATH = BASE_DIR / "prompts" / "agentprofile_prompt.txt"
OUTPUT_PATH = BASE_DIR.parent.parent / "output"

with open(SYSTEM_PROMPT_PATH, encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read()

with open(USER_PROMPT_PATH, encoding="utf-8") as f:
    USER_PROMPT = f.read()

prompt_store.register_default("agent_profile", USER_PROMPT)


def build_user_prompt(agent_count: int, rag_ctx: str = "") -> str:
    return (
        f"Generate {agent_count} traffic-simulation agents for assessing the short-term traffic impact "
        f"of peak arrival/departure crowds at baseball games at Tainan Asia-Pacific Baseball Stadium.\n\n"
        + rag_ctx  # empty unless RAG is enabled and has documents
        + prompt_store.get("agent_profile")  # can be overridden from the frontend
    )


def build_profile_rag_context() -> tuple[str, list]:
    """Retrieve reference knowledge for persona generation and return (rag_ctx, provenance).

    Uses the same rag_store as decision making but with persona-specific subqueries. Called once per
    generation run and shared by all batches. Return ('', []) when RAG is disabled or empty.
    """
    from . import rag_query, rag_store
    if not (rag_store.enabled and rag_store.has_docs()):
        return "", []
    if rag_store.query_mode == "single":
        chunks = rag_store.retrieve("台南市居民人口、運具持有與通勤行為", k=rag_store.DEFAULT_K)
        provenance: list = []
    else:
        subqueries = rag_query.build_profile_subqueries()
        if rag_store.hyde_active():
            subqueries = {tag: rag_query.hyde_expand(q, llm_client.generate)
                          for tag, q in subqueries.items()}
        provenance = rag_store.retrieve_multi(subqueries)
        chunks = [h["chunk"] for h in provenance]
    rag_ctx = ""
    if chunks:
        rag_ctx = "[Reference population/behavior knowledge (RAG; use it to make the personas realistic)]\n" + "\n---\n".join(chunks) + "\n\n"
    return rag_ctx, provenance


def run_agent_profile(output: bool = False, agent_count: int = 10, seed: int = 42, rag_ctx: str = ""):
    # Batches must use different seeds: the same seed and prompt produce the same personas.
    final_response = llm_client.generate(
        build_user_prompt(agent_count, rag_ctx), system=SYSTEM_PROMPT,
        options={"seed": seed}, label=FILE_NAME)

    if output:
        output_path = OUTPUT_PATH / f"{FILE_NAME}_output_1.txt"
        output_process(final_response, output_path, FILE_NAME)

    return final_response

if __name__ == "__main__":
    run_agent_profile(output=True)

