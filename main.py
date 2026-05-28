"""
main.py — Run the Hallucination Detector
─────────────────────────────────────────
Usage:
    python main.py                        # run built-in demo
    python main.py --text "Your text"     # analyze custom text
    python main.py --interactive          # interactive mode
"""

import argparse
import json
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

from pipeline import run_pipeline, load_local_knowledge_base

console = Console()

# ─── Color map for labels ─────────────────────────────────────
LABEL_COLORS = {
    "FACTUAL":       "bold green",
    "HALLUCINATED":  "bold red",
    "UNVERIFIABLE":  "bold yellow"
}


def print_report(state):
    """Renders the HallucinationReport with rich formatting."""
    report = state.report
    if not report:
        console.print("[red]Pipeline failed. No report generated.[/red]")
        if state.error:
            console.print(f"Error: {state.error}")
        return

    # ── Header ──────────────────────────────────────────────
    console.print()
    console.rule("[bold]HALLUCINATION DETECTION REPORT[/bold]")

    # ── Stats panel ─────────────────────────────────────────
    trust_color = "green" if report.overall_trust_score > 0.7 else \
                  "yellow" if report.overall_trust_score > 0.4 else "red"

    stats = (
        f"[bold]Trust Score:[/bold] [{trust_color}]{report.overall_trust_score:.2%}[/{trust_color}]   "
        f"[green]Factual: {report.factual_count}[/green]   "
        f"[red]Hallucinated: {report.hallucinated_count}[/red]   "
        f"[yellow]Unverifiable: {report.unverifiable_count}[/yellow]   "
        f"Total Claims: {report.total_claims}"
    )
    console.print(Panel(stats, title="Summary Statistics", expand=False))

    # ── Claims table ─────────────────────────────────────────
    table = Table(box=box.ROUNDED, show_lines=True, title="Claim-Level Verdicts")
    table.add_column("#",         style="dim", width=4)
    table.add_column("Claim",     min_width=30, max_width=50)
    table.add_column("Label",     width=14)
    table.add_column("Conf.",     width=7)
    table.add_column("Explanation", min_width=35)

    exp_map = {e.claim_id: e for e in report.explanations}

    for v in report.verdicts:
        exp = exp_map.get(v.claim_id)
        explanation_text = exp.explanation if exp else "-"
        corrected = exp.corrected_fact if exp and exp.corrected_fact else ""
        if corrected:
            explanation_text += f"\n[dim]✓ Correct: {corrected}[/dim]"

        label_styled = f"[{LABEL_COLORS[v.label]}]{v.label}[/{LABEL_COLORS[v.label]}]"
        conf_styled  = f"[{LABEL_COLORS[v.label]}]{v.confidence:.0%}[/{LABEL_COLORS[v.label]}]"

        table.add_row(
            str(v.claim_id),
            v.claim_text,
            label_styled,
            conf_styled,
            explanation_text
        )

    console.print(table)

    # ── Executive summary ────────────────────────────────────
    console.print(Panel(
        report.summary,
        title="Executive Summary",
        border_style="blue"
    ))


def save_report_json(state, path="outputs/report.json"):
    """Saves the full report as JSON for further analysis."""
    import os
    os.makedirs("outputs", exist_ok=True)
    if state.report:
        with open(path, "w") as f:
            json.dump(state.report.model_dump(), f, indent=2)
        console.print(f"\n[dim]Full report saved to {path}[/dim]")


# ─── Demo examples ────────────────────────────────────────────

DEMO_RESPONSE = """
Albert Einstein was born on March 14, 1879, in Ulm, Germany.
He developed the theory of special relativity in 1905 and won the Nobel Prize 
in Physics in 1921 for his discovery of the photoelectric effect.
Einstein also invented the telephone and moved to the United States in 1935,
where he joined the faculty at Princeton University.
"""

DEMO_CONTEXT = """
Albert Einstein (1879–1955) was a German-born theoretical physicist.
He received the Nobel Prize in Physics in 1921.
The telephone was invented by Alexander Graham Bell in 1876.
Einstein moved to the United States in 1933, not 1935.
"""


def run_demo():
    console.print(Panel(
        "[bold]Running built-in demo[/bold]\n"
        "The demo LLM response contains intentional hallucinations.",
        title="Demo Mode"
    ))
    console.print("\n[bold]Input text:[/bold]")
    console.print(DEMO_RESPONSE.strip())
    console.print("\n[bold]Source context:[/bold]")
    console.print(DEMO_CONTEXT.strip())
    console.print()

    state = run_pipeline(
        llm_response=DEMO_RESPONSE,
        source_context=DEMO_CONTEXT,
        max_reflections=2
    )
    print_report(state)
    save_report_json(state)


def run_interactive():
    console.print(Panel("[bold]Interactive Mode[/bold] — Press Ctrl+C to exit"))
    while True:
        console.print("\n[bold]Paste the LLM response to analyze (then press Enter twice):[/bold]")
        lines = []
        try:
            while True:
                line = input()
                if line == "" and lines and lines[-1] == "":
                    break
                lines.append(line)
        except KeyboardInterrupt:
            console.print("\nExiting.")
            break

        text = "\n".join(lines).strip()
        if not text:
            continue

        console.print("\n[dim]Optional: paste source context (or press Enter to skip):[/dim]")
        context = input().strip()

        state = run_pipeline(llm_response=text, source_context=context)
        print_report(state)
        save_report_json(state)


# ─── Entry point ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agentic Hallucination Detector")
    parser.add_argument("--text",        type=str, help="LLM response text to analyze")
    parser.add_argument("--context",     type=str, default="", help="Source context (optional)")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    parser.add_argument("--demo",        action="store_true", help="Run built-in demo")
    args = parser.parse_args()

    if args.interactive:
        run_interactive()
    elif args.text:
        state = run_pipeline(llm_response=args.text, source_context=args.context)
        print_report(state)
        save_report_json(state)
    else:
        # Default: run demo
        run_demo()
