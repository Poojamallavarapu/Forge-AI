"""
cli/chat.py
───────────
Generic chat runner.

Usage
-----
  python -m cli.chat path/to/agent.json [--show-context] [--docs ./override/docs]

Loads ANY produced agent.json, builds the hybrid index from its doc folder,
and runs an interactive chat loop with:
  - Retrieval (hybrid BM25 + dense by default)
  - Tool calling (only attached tools)
  - Output contract enforcement (citations, refusal phrase)
  - --show-context flag to display retrieved chunks

The runner_core.run_agent() function is shared with the judge, so
what is tested is exactly what ships.
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

app = typer.Typer(help="Chat with a ForgeAI-produced agent.", add_completion=False)
console = Console()


@app.command()
def chat(
    agent_path: str = typer.Argument(..., help="Path to agent.json"),
    docs: str | None = typer.Option(
        None, "--docs", help="Override doc folder path (defaults to agent_def.doc_folder)"
    ),
    show_context: bool = typer.Option(
        False, "--show-context", help="Display retrieved chunks before the answer"
    ),
    skip_dense: bool = typer.Option(
        False, "--skip-dense", help="Use BM25-only retrieval (no embeddings; faster for testing)"
    ),
) -> None:
    """Interactive chat loop with a produced agent."""
    import os

    from forgeai.runner_core import (
        get_or_build_retriever,
        load_agent_def,
        run_agent,
    )
    from forgeai.schemas import Provider

    agent_file = Path(agent_path)
    if not agent_file.exists():
        console.print(f"[red]Error:[/red] agent.json not found: {agent_path}")
        raise typer.Exit(1)

    # Load agent
    try:
        agent_def = load_agent_def(agent_file)
    except Exception as exc:
        console.print(f"[red]Failed to load agent:[/red] {exc}")
        raise typer.Exit(1)

    # Override doc folder if requested
    if docs:
        agent_def = agent_def.model_copy(update={"doc_folder": str(Path(docs).resolve())})

    # Determine base dir for relative doc_folder
    base_dir = agent_file.parent

    console.print(
        Panel(
            f"[bold cyan]ForgeAI Chat[/bold cyan]\n"
            f"Agent: [green]{agent_def.name}[/green]\n"
            f"Model: [yellow]{agent_def.model}[/yellow]\n"
            f"Tools: {', '.join(agent_def.tools) or 'none'}\n"
            f"Doc folder: {agent_def.doc_folder}\n\n"
            f"Type [bold]exit[/bold] or [bold]quit[/bold] to end the session.\n"
            f"Type [bold]/clear[/bold] to clear the screen.",
            title="ForgeAI Chat",
        )
    )

    # Pre-build retriever
    provider_env = os.environ.get("LLM_PROVIDER", "ollama")
    try:
        provider = Provider(provider_env)
    except ValueError:
        provider = Provider.OLLAMA

    with console.status("Building document index…"):
        try:
            retriever = get_or_build_retriever(
                agent_def, base_dir=base_dir, skip_dense=skip_dense
            )
            console.print(
                f"[dim]Index ready: {len(retriever.chunks)} chunks from "
                f"{len({c.source_doc for c in retriever.chunks})} document(s)[/dim]"
            )
        except Exception as exc:
            console.print(f"[red]Failed to build index:[/red] {exc}")
            raise typer.Exit(1)

    # Chat loop
    while True:
        try:
            user_input = Prompt.ask("\n[bold blue]You[/bold blue]")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        question = user_input.strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            console.print("[dim]Goodbye.[/dim]")
            break
        if question == "/clear":
            console.clear()
            continue

        with console.status("Thinking…"):
            try:
                response = run_agent(
                    question=question,
                    agent_def=agent_def,
                    retriever=retriever,
                    base_dir=base_dir,
                    provider=provider,
                    skip_dense=skip_dense,
                )
            except Exception as exc:
                console.print(f"[red]Error:[/red] {exc}")
                continue

        # Show retrieved context if requested
        if show_context:
            console.print("\n[dim]─── Retrieved Chunks ───[/dim]")
            for i, (chunk_text, src) in enumerate(
                zip(response.retrieved_chunks, response.retrieved_sources), 1
            ):
                console.print(
                    f"[dim][{i}] {src}[/dim]\n[dim]{chunk_text[:200]}…[/dim]\n"
                )

        # Show tool calls
        if response.tool_calls:
            console.print("[dim]─── Tool Calls ───[/dim]")
            for tc in response.tool_calls:
                console.print(f"[dim]{tc}[/dim]")

        # Show answer
        console.print()
        console.print(Panel(
            Markdown(response.answer),
            title=f"[bold green]{agent_def.name}[/bold green]",
            border_style="green",
        ))

        # Show citations
        if response.sources:
            console.print(
                f"[dim]Sources: {', '.join(response.sources)}[/dim]"
            )
        elif not response.refused and agent_def.output_contract.must_cite_sources:
            console.print("[yellow]⚠ No source cited (output contract violation)[/yellow]")


if __name__ == "__main__":
    app()
