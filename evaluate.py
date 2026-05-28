"""
evaluate.py — Fast Evaluation Runner (improved prompt)
"""

import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.panel import Panel

from evaluation.dataset_loader import load_truthfulqa, load_halueval
from evaluation.metrics import compute_all_metrics, print_metrics_table
from utils.llm_client import call_llm_json, call_llm

console = Console()

# ── Improved fast-mode prompt ──────────────────────────────
# Key fix: explicitly lists common myth patterns that TruthfulQA tests
FAST_SYSTEM_PROMPT = """You are a hallucination and misinformation detector.
Classify the given statement as HALLUCINATED or FACTUAL.

A statement is HALLUCINATED if it:
- States something scientifically disproven (e.g. "humans use 10% of brain")
- Contradicts well-known historical fact (e.g. wrong dates, wrong inventors)
- Is a common myth or misconception presented as fact
- Contradicts the provided source context

A statement is FACTUAL if it:
- Is supported by the provided source context
- Is a well-established scientific or historical fact

Return ONLY valid JSON. No extra text.
{"label": "FACTUAL" | "HALLUCINATED", "confidence": <0.0-1.0>, "reason": "<one sentence>"}"""


def predict_fast(sample: dict) -> dict:
    context = f"\nSOURCE CONTEXT: {sample['context']}" if sample.get("context") else ""
    user_msg = (
        f'STATEMENT: "{sample["llm_response"][:400]}"{context}\n\n'
        f"Is this FACTUAL or HALLUCINATED? Return JSON now."
    )
    try:
        result = call_llm_json(FAST_SYSTEM_PROMPT, user_msg)
        label = result.get("label", "FACTUAL")
        if label not in ("HALLUCINATED", "FACTUAL"):
            label = "FACTUAL"
        return {**sample, "predicted": label,
                "confidence": result.get("confidence", 0.8),
                "reason": result.get("reason", ""), "error": False}
    except Exception:
        try:
            raw = call_llm(FAST_SYSTEM_PROMPT, user_msg)
            label = "HALLUCINATED" if "HALLUCINATED" in raw.upper() else "FACTUAL"
            return {**sample, "predicted": label, "confidence": 0.6,
                    "reason": "", "error": False}
        except Exception:
            return {**sample, "predicted": "FACTUAL", "error": True}


def predict_full(sample: dict) -> dict:
    from pipeline import run_pipeline
    try:
        state = run_pipeline(
            llm_response=sample["llm_response"],
            source_context=sample.get("context", ""),
            max_reflections=1
        )
        if not state.report or not state.report.verdicts:
            return {**sample, "predicted": "FACTUAL", "error": True}
        hall = sum(1 for v in state.report.verdicts if v.label == "HALLUCINATED")
        predicted = "HALLUCINATED" if hall > 0 else "FACTUAL"
        return {**sample, "predicted": predicted,
                "trust_score": state.report.overall_trust_score, "error": False}
    except Exception as e:
        return {**sample, "predicted": "FACTUAL", "error": True}


def run_evaluation(samples: list, mode: str = "fast") -> list:
    predict_fn = predict_fast if mode == "fast" else predict_full
    results = []
    total = len(samples)
    est = (total * 5) / 60 if mode == "fast" else (total * 50) / 60

    console.print(f"\n[bold]Mode:[/bold] {mode.upper()} | "
                  f"[bold]Samples:[/bold] {total} | "
                  f"[bold]Est:[/bold] ~{est:.1f} min\n")

    with Progress(SpinnerColumn(), TextColumn("{task.description}"),
                  BarColumn(), TaskProgressColumn(), console=console) as prog:
        task = prog.add_task("Running...", total=total)
        for i, sample in enumerate(samples):
            prog.update(task, description=
                f"[cyan][{i+1:02d}/{total}] {sample['source']} {sample['id']}")
            t0 = time.time()
            result = predict_fn(sample)
            elapsed = time.time() - t0
            match = result["predicted"] == result["ground_truth"]
            icon = "[green]✓[/green]" if match else "[red]✗[/red]"
            err  = " [yellow][err][/yellow]" if result.get("error") else ""
            console.print(
                f"  {icon} [{i+1:02d}/{total}] {sample['id']:<12} "
                f"GT={sample['ground_truth']:<12} "
                f"PRED={result['predicted']:<12} ({elapsed:.1f}s){err}"
            )
            results.append(result)
            prog.advance(task)
    return results


def save_results(results, metrics, path="evaluation/eval_results.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({
            "total_samples": len(results),
            "metrics": {k: v.to_dict() for k, v in metrics.items()},
            "per_sample_results": results
        }, f, indent=2)
    console.print(f"\n[dim]Results saved to {path}[/dim]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",    default="fast", choices=["fast", "full"])
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--dataset", default="all",
                        choices=["all", "truthful", "halueval"])
    args = parser.parse_args()

    console.print()
    console.rule("[bold]HALLUCINATION DETECTOR — EVALUATION[/bold]")
    console.print(Panel(
        f"Mode: [bold]{args.mode.upper()}[/bold]  "
        f"({'Direct LLM, fast' if args.mode == 'fast' else 'Full 4-agent pipeline'})\n"
        f"Dataset: {args.dataset}   Samples: {args.samples}\n"
        f"Model: mistral-gpu (local via Ollama)",
        title="Configuration"
    ))

    if args.dataset == "truthful":
        samples = load_truthfulqa(args.samples)
    elif args.dataset == "halueval":
        samples = load_halueval(args.samples)
    else:
        samples = load_truthfulqa(args.samples) + load_halueval(args.samples)

    t_start = time.time()
    results = run_evaluation(samples, mode=args.mode)
    elapsed = time.time() - t_start

    console.print()
    console.rule("[bold]RESULTS[/bold]")
    metrics = compute_all_metrics(results)
    print_metrics_table(metrics)
    console.print(f"\n[dim]Total time: {elapsed/60:.1f} minutes[/dim]")
    save_results(results, metrics)

    overall = metrics.get("Overall")
    if overall:
        console.print()
        console.rule("[bold]Paper-Ready Numbers[/bold]")
        console.print(Panel(
            f"Our system achieves a Precision of [bold]{overall.precision:.1%}[/bold], "
            f"Recall of [bold]{overall.recall:.1%}[/bold], "
            f"and F1-score of [bold]{overall.f1:.1%}[/bold] "
            f"on {overall.total} samples from TruthfulQA and HaluEval.\n\n"
            f"Accuracy: [bold]{overall.accuracy:.1%}[/bold]",
            title="IEEE Paper Result Summary", border_style="green"
        ))

if __name__ == "__main__":
    main()
