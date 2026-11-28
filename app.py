"""
app.py
──────
Hugging Face Spaces entry point (Gradio SDK).

Provides:
  1. Build Agent tab — upload documents + brief and run ForgeAI end-to-end.
  2. Chat tab — chat immediately with pre-built demo agents or any newly built agent.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import gradio as gr

from forgeai.graph import run_forge_pipeline
from forgeai.runner_core import run_agent
from forgeai.schemas import AgentDef, Provider

if os.environ.get("SPACE_ID") and not os.environ.get("LLM_PROVIDER"):
    os.environ["LLM_PROVIDER"] = "huggingface"

REPO_ROOT = Path(__file__).resolve().parent

DEMO_AGENTS: dict[str, tuple[Path, Path]] = {
    "HR Policy Assistant (Demo - 70% pass)": (
        REPO_ROOT / "demos" / "hr" / "run_artifacts" / "agent.json",
        REPO_ROOT / "demos" / "hr" / "docs",
    ),
    "Ship Spares Assistant (Demo - 85% pass)": (
        REPO_ROOT / "demos" / "spares" / "run_artifacts" / "agent.json",
        REPO_ROOT / "demos" / "spares" / "docs",
    ),
    "IT Helpdesk Assistant (Demo - 60.9% pass)": (
        REPO_ROOT / "demos" / "unseen_test" / "run_artifacts" / "agent.json",
        REPO_ROOT / "demos" / "unseen_test" / "docs",
    ),
}


def _active_provider() -> Provider:
    raw = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if not raw:
        # Auto-detect: on HF Spaces use huggingface provider (ZeroGPU)
        if os.environ.get("SPACE_ID"):
            raw = "huggingface"
        elif os.environ.get("GROQ_API_KEY"):
            raw = "groq"
        elif os.environ.get("GEMINI_API_KEY"):
            raw = "gemini"
        else:
            raw = "ollama"
    return Provider(raw)


def _available_agents(custom_agents: dict[str, tuple[Path, Path]]) -> list[str]:
    names = list(custom_agents.keys())
    for label, (agent_path, _) in DEMO_AGENTS.items():
        if agent_path.exists():
            names.append(label)
    return names


def build_agent_handler(
    brief: str,
    files: list[Any] | None,
    custom_agents: dict[str, tuple[Path, Path]],
) -> tuple[str, str, str | None, str | None, dict[str, tuple[Path, Path]], Any]:
    if not brief or len(brief.split()) < 20:
        return (
            "Please enter a brief of at least 20 words.",
            "",
            None,
            None,
            custom_agents,
            gr.update(),
        )
    if not files:
        return (
            "Please upload at least one document (.txt, .md, .pdf, .csv).",
            "",
            None,
            None,
            custom_agents,
            gr.update(),
        )

    run_dir = Path(tempfile.mkdtemp(prefix="forgeai_hf_"))
    docs_dir = run_dir / "docs"
    out_dir = run_dir / "artifacts"
    docs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    for f in files:
        src = Path(f.name if hasattr(f, "name") else str(f))
        shutil.copy2(src, docs_dir / src.name)

    try:
        state = run_forge_pipeline(
            brief=brief,
            doc_folder=str(docs_dir),
            output_dir=str(out_dir),
            non_interactive=True,
            skip_dense=False,
            use_llm_judge=True,
        )
    except Exception as exc:
        return (
            f"Build failed: {exc}",
            "",
            None,
            None,
            custom_agents,
            gr.update(),
        )

    report_path = out_dir / "report.md"
    agent_path = out_dir / "agent.json"
    scorecard_path = out_dir / "scorecard.json"

    report_md = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    summary = "Build finished."
    if scorecard_path.exists():
        sc = json.loads(scorecard_path.read_text(encoding="utf-8"))
        pct = float(sc.get("final_pass_rate", 0.0)) * 100
        iters = sc.get("iterations", [])
        last = iters[-1] if iters else {}
        summary = (
            f"**Pass Rate:** {pct:.1f}% "
            f"({last.get('passed', 0)}/{last.get('total_cases', 0)} cases passed, "
            f"{len(iters)} critic iteration(s), {state.elapsed_seconds:.1f}s)"
        )

    updated = dict(custom_agents)
    if agent_path.exists():
        label = f"Built Agent ({uuid.uuid4().hex[:6]})"
        updated[label] = (agent_path, docs_dir)
        choices = _available_agents(updated)
        dropdown_update = gr.update(choices=choices, value=label)
    else:
        dropdown_update = gr.update()

    return (
        summary,
        report_md,
        str(report_path) if report_path.exists() else None,
        str(agent_path) if agent_path.exists() else None,
        updated,
        dropdown_update,
    )


def chat_handler(
    message: str,
    history: list[dict[str, str]] | list[list[str]],
    selected_agent: str,
    custom_agents: dict[str, tuple[Path, Path]],
) -> str:
    if not message.strip():
        return "Please enter a question."

    mapping = {**DEMO_AGENTS, **custom_agents}
    if selected_agent not in mapping:
        return "Selected agent was not found. Please pick an agent from the dropdown."

    agent_path, docs_dir = mapping[selected_agent]
    agent_data = json.loads(agent_path.read_text(encoding="utf-8"))
    agent_def = AgentDef.model_validate(agent_data)
    agent_def = agent_def.model_copy(update={"doc_folder": str(docs_dir)})

    try:
        resp = run_agent(
            question=message,
            agent_def=agent_def,
            provider=_active_provider(),
        )
    except Exception as exc:
        return f"Error running agent: {exc}"

    answer = resp.answer
    if resp.refused:
        answer = f"[Out of scope] {answer}"
    if resp.citations:
        answer += "\n\nSources: " + ", ".join(resp.citations)
    return answer


def create_demo() -> gr.Blocks:
    initial_choices = _available_agents({})
    default_agent = initial_choices[0] if initial_choices else None

    with gr.Blocks(title="ForgeAI — Build AI Agents from Your Docs") as demo:
        custom_agents_state = gr.State({})

        gr.Markdown(
            "# ForgeAI\n"
            "Drop in your documents and a brief, or chat immediately with our verified demo agents."
        )

        with gr.Tabs():
            with gr.Tab("Build Agent"):
                brief_in = gr.Textbox(
                    label="1. Describe your agent (at least 20 words)",
                    lines=4,
                    placeholder=(
                        "Example: Build an HR assistant that answers employee questions about "
                        "leave policies, expense reimbursements, and code of conduct, and "
                        "refuses out-of-scope topics."
                    ),
                )
                files_in = gr.File(
                    label="2. Upload knowledge documents (.txt, .md, .pdf, .csv)",
                    file_count="multiple",
                    file_types=[".txt", ".md", ".pdf", ".csv"],
                )
                build_btn = gr.Button("Build My Agent", variant="primary")
                build_status = gr.Markdown("")
                report_out = gr.Markdown("")
                with gr.Row():
                    report_dl = gr.File(label="Download Report (.md)")
                    agent_dl = gr.File(label="Download Agent (.json)")

            with gr.Tab("Chat"):
                agent_select = gr.Dropdown(
                    label="Select an Agent",
                    choices=initial_choices,
                    value=default_agent,
                )
                gr.ChatInterface(
                    fn=chat_handler,
                    additional_inputs=[agent_select, custom_agents_state],
                )

        build_btn.click(
            fn=build_agent_handler,
            inputs=[brief_in, files_in, custom_agents_state],
            outputs=[
                build_status,
                report_out,
                report_dl,
                agent_dl,
                custom_agents_state,
                agent_select,
            ],
        )

    return demo


if __name__ == "__main__":
    app = create_demo()
    app.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
