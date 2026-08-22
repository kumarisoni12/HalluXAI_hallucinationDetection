# HalluXAI — Agentic Explainable Hallucination Detector

A 4-agent pipeline for claim-level hallucination detection in LLM-generated responses, using retrieval-augmented verification. Built with a team I led, from initial concept through evaluation and publication.

📄 **Published:** *HalluXAI: A Claim-Level Multi-Agent Framework for Explainable Hallucination Detection in Large Language Models* — CIACON 2026 (IEEE), Accepted & Presented.
**Results:** 85.6% F1 overall, 97.4% F1 on the HaluEval benchmark, evaluated across 400 samples.

## The Problem

LLMs often generate fluent, confident-sounding text that is factually incorrect. Most hallucination detection treats a response as a single pass/fail unit — this project instead breaks a response down into individual factual claims and verifies each one independently against retrieved evidence, producing a transparent, explainable verdict rather than a single opaque score.

## Architecture

Built as a `LangGraph` `StateGraph` orchestrating four agents, with a conditional reflection loop:

```
START
 → Agent 1: Claim Extractor
 → Agent 2: Retrieval Verifier  ←──┐
 → Agent 3: Hallucination Scorer   │ (reflection loop,
 → [conditional] needs reflection? │  up to N times)
      yes → increment & loop back ─┘
      no  → Agent 4: Explanation Generator
 → END
```

- **Agent 1 (Claim Extractor)** — breaks the LLM's response down into discrete, checkable factual claims.
- **Agent 2 (Retrieval Verifier)** — retrieves supporting evidence for each claim via a FAISS-backed vector store over a knowledge base (Wikipedia by default), using semantic similarity search.
- **Agent 3 (Hallucination Scorer)** — labels each claim as `FACTUAL`, `HALLUCINATED`, or `UNVERIFIABLE` with a confidence score; decides whether a claim needs another retrieval pass (reflection).
- **Agent 4 (Explanation Generator)** — produces a human-readable explanation for each verdict, including the corrected fact where applicable, plus an overall trust score and executive summary.

## Tech Stack

- **Orchestration:** LangGraph (`StateGraph`, conditional edges, stateful reflection loop)
- **Retrieval:** FAISS vector search + semantic similarity matching over a Wikipedia-based knowledge base
- **LLM:** Mistral 7B, run locally via Ollama — no proprietary API required, works fully offline on consumer-grade hardware
- **CLI/output:** `rich` for formatted terminal reports (claim-level verdict table, trust score, executive summary), with JSON export for downstream analysis
- **Evaluation:** custom evaluation harness against HaluEval, plus ablation and baseline comparison scripts

## Usage

```bash
python main.py                          # run built-in demo
python main.py --text "Your text here"   # analyze custom text
python main.py --interactive             # interactive mode
```

## Repository Structure

- `pipeline.py` — LangGraph pipeline definition and orchestration logic
- `main.py` — CLI entry point, demo mode, and formatted report rendering
- `agents/` — the four agent implementations
- `utils/` — shared models (`PipelineState`) and the FAISS retriever
- `evaluate.py`, `explanation_eval.py` — evaluation scripts (F1, benchmark scoring)
- `baselines.py`, `ablation.py` — baseline comparisons and ablation studies
- `.env` — local configuration (Ollama URL, model name, retrieval settings — no API keys required)

## My Role

I led this project — the core idea (claim-level, multi-agent hallucination detection with a reflection loop) and the overall architecture were mine, and I managed the team through implementation, evaluation, and the IEEE submission process.

## Known Limitations

- Retrieval quality depends on the knowledge base provided; results are strongest where the source context or retrieval corpus has good coverage of the claims being checked.
- Evaluated on a 400-sample set — a larger, more diverse evaluation set would give higher statistical confidence in the reported F1 scores.
