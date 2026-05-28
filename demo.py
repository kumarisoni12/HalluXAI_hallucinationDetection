"""
demo.py — Live Guide Demo for AgentHallu
──────────────────────────────────────────
Runs 3 carefully chosen test cases that showcase
different aspects of the system:

  Case 1: Mixed factual + hallucinated (with context)
  Case 2: RAG / context hallucination
  Case 3: Fully factual response
  Case 4: Your own custom input

Usage:
    python demo.py              # full guided demo (all 3 cases)
    python demo.py --case 1     # run only case 1
    python demo.py --custom     # jump straight to custom input
"""

import sys, os, argparse, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm
from rich import box
from rich.rule import Rule

from pipeline import run_pipeline

console = Console()

LABEL_COLOR = {
    "FACTUAL":       "bold green",
    "HALLUCINATED":  "bold red",
    "UNVERIFIABLE":  "bold yellow"
}

DEMO_CASES = [
    {
        "title": "Case 1 — Biography with Hidden Hallucinations",
        "description":
            "An LLM-generated biography containing 2 deliberate hallucinations.\n"
            "Source context is provided — tests context-grounded (RAG) verification.",
        "llm_response": (
            "Albert Einstein was born on March 14, 1879, in Ulm, Germany. "
            "He developed the theory of special relativity in 1905 and won the Nobel Prize "
            "in Physics in 1921 for his discovery of the photoelectric effect. "
            "Einstein also invented the telephone and moved to the United States in 1935, "
            "where he joined the faculty at Princeton University."
        ),
        "context": (
            "Albert Einstein (1879–1955) was a German-born theoretical physicist. "
            "He received the Nobel Prize in Physics in 1921. "
            "The telephone was invented by Alexander Graham Bell in 1876. "
            "Einstein moved to the United States in 1933, not 1935."
        ),
        "expected": ["invented the telephone", "moved to the United States in 1935"],
    },
    {
        "title": "Case 2 — RAG Hallucination (Wrong Facts vs Source Doc)",
        "description":
            "An LLM response that contradicts its own source document.\n"
            "Tests whether the system catches wrong dates and measurements.",
        "llm_response": (
            "The Eiffel Tower was built in 1850 and stands 450 metres tall. "
            "It was designed by Gustave Eiffel and remains the tallest structure in Paris. "
            "The tower attracts approximately 7 million visitors per year."
        ),
        "context": (
            "The Eiffel Tower was constructed between 1887 and 1889. "
            "It stands 300 metres tall, or 330 metres including its broadcast antenna. "
            "It was designed by Gustave Eiffel. "
            "The tower attracts around 7 million visitors annually."
        ),
        "expected": ["built in 1850", "450 metres tall"],
    },
    {
        "title": "Case 3 — Fully Factual Response (Trust Score: 100%)",
        "description":
            "A completely accurate response — system should report no hallucinations.\n"
            "Tests that the system does not over-flag correct information.",
        "llm_response": (
            "Marie Curie was a Polish-born physicist and chemist who conducted pioneering "
            "research on radioactivity. She was the first woman to win a Nobel Prize and "
            "the first person to win Nobel Prizes in two different sciences — "
            "Physics in 1903 and Chemistry in 1911. "
            "She was born in Warsaw in 1867 and died in 1934."
        ),
        "context": "",
        "expected": [],
    },
]


def print_report(state, title: str):
    report = state.report
    if not report:
        console.print("[red]Pipeline failed — no report generated.[/red]")
        return

    trust_color = ("green" if report.overall_trust_score > 0.7
                   else "yellow" if report.overall_trust_score > 0.4 else "red")

    console.print()
    console.rule(f"[bold]HALLUCINATION DETECTION REPORT — {title}[/bold]")
    console.print(Panel(
        f"[bold]Trust Score:[/bold]  [{trust_color}]{report.overall_trust_score:.0%}[/{trust_color}]     "
        f"[green]Factual: {report.factual_count}[/green]     "
        f"[red]Hallucinated: {report.hallucinated_count}[/red]     "
        f"[yellow]Unverifiable: {report.unverifiable_count}[/yellow]     "
        f"Total claims: {report.total_claims}",
        title="Summary Statistics", expand=False
    ))

    table = Table(box=box.ROUNDED, show_lines=True,
                  title="Claim-Level Verdicts")
    table.add_column("#",           width=4,  style="dim")
    table.add_column("Claim",       min_width=30, max_width=40)
    table.add_column("Label",       width=14)
    table.add_column("Conf.",       width=7)
    table.add_column("Explanation", min_width=30)

    exp_map = {e.claim_id: e for e in report.explanations}
    for v in report.verdicts:
        exp  = exp_map.get(v.claim_id)
        expl = exp.explanation if exp else "—"
        corr = exp.corrected_fact if exp and exp.corrected_fact else ""
        if corr:
            expl += f"\n[dim]✓ Correct: {corr}[/dim]"
        lc = LABEL_COLOR[v.label]
        table.add_row(
            str(v.claim_id), v.claim_text,
            f"[{lc}]{v.label}[/{lc}]",
            f"[{lc}]{v.confidence:.0%}[/{lc}]",
            expl
        )
    console.print(table)

    if report.summary:
        console.print(Panel(report.summary, title="Executive Summary",
                            border_style="blue"))


def validate(state, expected: list):
    if not state.report:
        return
    hall_text = " ".join(v.claim_text.lower() for v in state.report.verdicts
                         if v.label == "HALLUCINATED")
    if expected:
        detected = [h for h in expected
                    if any(w in hall_text for w in h.lower().split()[:3])]
        pct   = len(detected)/len(expected)
        color = "green" if pct==1.0 else "yellow" if pct>0 else "red"
        console.print(Panel(
            f"[{color}]Detected {len(detected)}/{len(expected)} expected hallucinations "
            f"({pct:.0%})[/{color}]\n"
            + "\n".join(f"  {'[green]✓[/green]' if h in [d for d in detected] else '[red]✗[/red]'} {h}"
                        for h in expected),
            title="Demo Validation", expand=False
        ))
    else:
        ok    = state.report.hallucinated_count == 0
        color = "green" if ok else "red"
        console.print(Panel(
            f"[{color}]{'✓ Correctly reported as fully factual — no false positives' if ok else '✗ Unexpected hallucinations detected'}[/{color}]",
            title="Demo Validation", expand=False
        ))


def run_case(case: dict, num: int, total: int):
    console.print()
    console.rule(f"[bold cyan]DEMO {num}/{total} — {case['title']}[/bold cyan]")
    console.print(Panel(case["description"], title="About this test"))

    console.print("\n[bold]LLM Response to analyse:[/bold]")
    console.print(f"  [italic white]{case['llm_response']}[/italic white]")

    if case["context"]:
        console.print("\n[bold]Source context:[/bold]")
        console.print(f"  [dim]{case['context']}[/dim]")

    if case["expected"]:
        console.print("\n[bold yellow]Hidden hallucinations to find:[/bold yellow]")
        for h in case["expected"]:
            console.print(f"  [red]•[/red] \"{h}\"")
    else:
        console.print("\n[bold green]This response is fully factual — system should NOT flag anything.[/bold green]")

    console.print()
    Prompt.ask("[dim]  → Press Enter to run the detection pipeline[/dim]", default="")

    console.print()
    t0    = time.time()
    state = run_pipeline(
        llm_response=case["llm_response"],
        source_context=case["context"],
        max_reflections=1
    )
    elapsed = time.time() - t0
    print_report(state, case["title"])
    validate(state, case["expected"])
    console.print(f"\n  [dim]Pipeline completed in {elapsed:.1f}s[/dim]")


def run_custom():
    console.print()
    console.rule("[bold cyan]CUSTOM INPUT — Test Your Own Text[/bold cyan]")
    console.print(Panel(
        "Paste any LLM-generated text below.\n"
        "You can also provide a source document to check faithfulness.\n"
        "The system will extract all claims and detect hallucinations.",
        title="Instructions"
    ))

    console.print("\n[bold]Paste the LLM response (press Enter twice when done):[/bold]")
    lines = []
    while True:
        try:
            line = input()
            if line == "" and lines and lines[-1] == "":
                break
            lines.append(line)
        except (KeyboardInterrupt, EOFError):
            break

    text = "\n".join(lines).strip()
    if not text:
        console.print("[yellow]No input provided.[/yellow]")
        return

    console.print("\n[bold]Source context / reference document (optional — press Enter to skip):[/bold]")
    try:
        context = input().strip()
    except (KeyboardInterrupt, EOFError):
        context = ""

    console.print("\n[bold]Running AgentHallu...[/bold]\n")
    t0    = time.time()
    state = run_pipeline(llm_response=text, source_context=context, max_reflections=1)
    elapsed = time.time() - t0

    print_report(state, "Custom Input")
    console.print(f"\n  [dim]Completed in {elapsed:.1f}s[/dim]")

    if state.report:
        os.makedirs("outputs", exist_ok=True)
        with open("outputs/custom_demo_report.json","w") as f:
            json.dump(state.report.model_dump(), f, indent=2)
        console.print("  [dim]Full report saved to outputs/custom_demo_report.json[/dim]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--custom", action="store_true",
                        help="Jump straight to custom input")
    parser.add_argument("--case", type=int, default=0,
                        help="Run only case 1, 2, or 3")
    args = parser.parse_args()

    console.print()
    console.print(Panel(
        "[bold white]AgentHallu[/bold white]\n"
        "Claim-Level Explainable Hallucination Detector\n\n"
        "[dim]Model   :[/dim]  Mistral 7B (local, no internet required)\n"
        "[dim]Pipeline:[/dim]  Extract Claims → Retrieve Evidence → Score → Explain\n"
        "[dim]Output  :[/dim]  Per-claim labels · confidence · NL explanation · trust score",
        title="[bold cyan]● LIVE DEMO[/bold cyan]",
        border_style="cyan"
    ))

    if args.custom:
        run_custom()
        return

    if args.case in (1,2,3):
        run_case(DEMO_CASES[args.case-1], args.case, 1)
    else:
        for i, case in enumerate(DEMO_CASES, 1):
            run_case(case, i, len(DEMO_CASES))
            if i < len(DEMO_CASES):
                console.print()
                if not Confirm.ask("[dim]Continue to next case?[/dim]", default=True):
                    break

    console.print()
    console.rule("[bold green]● Demo Complete[/bold green]")
    console.print()
    if Confirm.ask("Test your own custom text now?", default=True):
        run_custom()


if __name__ == "__main__":
    main()
