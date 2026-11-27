"""
cli/forge.py
────────────
Main CLI entry point for ForgeAI.

Usage:
  python -m cli.forge --brief brief.txt --docs ./docs --out ./runs/my_agent --non-interactive
"""

from __future__ import annotations

import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel

app = typer.Typer(help="ForgeAI: Build, test, and refine an agent from a brief and docs.", add_completion=False)
console = Console()


@app.command()
def main(
    brief: str = typer.Option(..., "--brief", help="Path to brief.txt OR inline brief string"),
    docs: str = typer.Option(..., "--docs", help="Path to document folder"),
    out: str = typer.Option("./runs/default", "--out", help="Output directory for artifacts"),
    non_interactive: bool = typer.Option(
        False, "--non-interactive", help="Auto-answer intake questions with assumed defaults"
    ),
    skip_dense: bool = typer.Option(
        False, "--skip-dense", help="Use BM25-only retrieval (skip embeddings)"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging"),
) -> None:
    """Run the full ForgeAI pipeline."""
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    from forgeai.graph import run_forge_pipeline

    brief_path = Path(brief)
    brief_text = brief_path.read_text(encoding="utf-8").strip() if brief_path.exists() else brief.strip()

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        Panel(
            f"[bold cyan]ForgeAI Pipeline[/bold cyan]\n"
            f"Docs: {docs}\n"
            f"Out:  {out_dir}\n"
            f"Mode: {'non-interactive' if non_interactive else 'interactive'}",
            title="ForgeAI",
        )
    )

    final_state = run_forge_pipeline(
        brief=brief_text,
        doc_folder=str(Path(docs).resolve()),
        output_dir=str(out_dir.resolve()),
        non_interactive=non_interactive,
        skip_dense=skip_dense,
    )

    # Save requirements.json
    if final_state.requirements:
        (out_dir / "requirements.json").write_text(
            final_state.requirements.model_dump_json(indent=2), encoding="utf-8"
        )

    # Save final agent.json
    if final_state.agent_def:
        (out_dir / "agent.json").write_text(
            final_state.agent_def.model_dump_json(indent=2), encoding="utf-8"
        )

    score_pct = (
        final_state.scorecard.final_pass_rate * 100.0
        if final_state.scorecard
        else 0.0
    )
    console.print(
        f"\n[bold green]Done![/bold green] Final pass rate: [cyan]{score_pct:.1f}%[/cyan] "
        f"(iterations: {final_state.iteration}, elapsed: {final_state.elapsed_seconds:.1f}s)"
    )
    console.print(f"Artifacts written to: [bold]{out_dir}[/bold]")


if __name__ == "__main__":
    app()
