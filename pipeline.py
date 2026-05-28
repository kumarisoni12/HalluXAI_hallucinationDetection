"""
Main Pipeline — Agentic Explainable Hallucination Detector
───────────────────────────────────────────────────────────
Orchestrates all 4 agents using LangGraph's StateGraph.
Implements the reflection loop between Agent 2 and Agent 3.

Graph structure:
  START
    → agent1_claim_extractor
    → agent2_retrieval_verifier
    → agent3_hallucination_scorer
    → [conditional] if needs_reflection AND under limit:
          reflection_increment → agent2_retrieval_verifier (loop)
       else:
          agent4_explanation_generator → END
"""

from langgraph.graph import StateGraph, START, END
from typing import Literal

from agents.agent1_claim_extractor import run_claim_extractor
from agents.agent2_retrieval_verifier import run_retrieval_verifier
from agents.agent3_hallucination_scorer import run_hallucination_scorer, should_reflect
from agents.agent4_explanation_generator import run_explanation_generator
from utils.models import PipelineState
from utils.retrieval import FAISSRetriever


# ─── Shared FAISS retriever (optional; load your docs here) ───
faiss_retriever: FAISSRetriever = None


# ─── Node wrappers (LangGraph expects dict → dict) ────────────

def node_claim_extractor(state: dict) -> dict:
    s = PipelineState(**state)
    s = run_claim_extractor(s)
    return s.model_dump()

def node_retrieval_verifier(state: dict) -> dict:
    s = PipelineState(**state)
    reflection_mode = s.reflection_count > 0
    s = run_retrieval_verifier(s, faiss_retriever=faiss_retriever,
                                reflection_mode=reflection_mode)
    return s.model_dump()

def node_hallucination_scorer(state: dict) -> dict:
    s = PipelineState(**state)
    s = run_hallucination_scorer(s)
    return s.model_dump()

def node_increment_reflection(state: dict) -> dict:
    """Increments the reflection counter before looping back."""
    s = PipelineState(**state)
    s.reflection_count += 1
    print(f"\n[Reflection Loop] Starting loop #{s.reflection_count}...")
    return s.model_dump()

def node_explanation_generator(state: dict) -> dict:
    s = PipelineState(**state)
    s = run_explanation_generator(s)
    return s.model_dump()


# ─── Conditional edge: reflect or finalize? ───────────────────

def decide_next(state: dict) -> Literal["reflect", "finalize"]:
    s = PipelineState(**state)
    if should_reflect(s):
        return "reflect"
    return "finalize"


# ─── Build the LangGraph StateGraph ───────────────────────────

def build_pipeline() -> StateGraph:
    graph = StateGraph(dict)

    # Register nodes
    graph.add_node("claim_extractor",       node_claim_extractor)
    graph.add_node("retrieval_verifier",    node_retrieval_verifier)
    graph.add_node("hallucination_scorer",  node_hallucination_scorer)
    graph.add_node("reflection_increment",  node_increment_reflection)
    graph.add_node("explanation_generator", node_explanation_generator)

    # Linear edges
    graph.add_edge(START, "claim_extractor")
    graph.add_edge("claim_extractor", "retrieval_verifier")
    graph.add_edge("retrieval_verifier", "hallucination_scorer")

    # Conditional edge after scoring
    graph.add_conditional_edges(
        "hallucination_scorer",
        decide_next,
        {
            "reflect":  "reflection_increment",
            "finalize": "explanation_generator"
        }
    )

    # Reflection loop back to retrieval
    graph.add_edge("reflection_increment", "retrieval_verifier")

    # Final node
    graph.add_edge("explanation_generator", END)

    return graph.compile()


# ─── Public API ───────────────────────────────────────────────

def run_pipeline(
    llm_response: str,
    source_context: str = "",
    max_reflections: int = 2
) -> PipelineState:
    """
    Main entry point. Runs the full 4-agent pipeline.

    Args:
        llm_response:   The LLM-generated text to analyze.
        source_context: Optional RAG retrieved context to compare against.
        max_reflections: Max reflection loops allowed.

    Returns:
        PipelineState with .report containing the full HallucinationReport.
    """
    pipeline = build_pipeline()

    initial_state = PipelineState(
        llm_response=llm_response,
        source_context=source_context,
        max_reflections=max_reflections
    ).model_dump()

    print("=" * 60)
    print("   AGENTIC EXPLAINABLE HALLUCINATION DETECTOR")
    print("=" * 60)

    final_state = pipeline.invoke(initial_state)
    return PipelineState(**final_state)


# ─── Optional: Load local documents into FAISS ────────────────

def load_local_knowledge_base(documents: list[str]):
    """
    Load a list of text documents into the shared FAISS retriever.
    Call this before run_pipeline() if you have a local corpus.

    Example:
        load_local_knowledge_base([
            "The Eiffel Tower is 330 meters tall...",
            "Albert Einstein was born in 1879..."
        ])
    """
    global faiss_retriever
    faiss_retriever = FAISSRetriever()
    faiss_retriever.add_documents(documents)
    print(f"[FAISS] Loaded {len(documents)} documents into knowledge base.")
