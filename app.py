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


def _result_card_html(pct: float, passed: int, total: int, iters: int, elapsed: float) -> str:
    return f"""
    <div class="forge-result-card">
        <div class="forge-score-big">{pct:.1f}%</div>
        <div class="forge-score-label">Evaluation Pass Rate &bull; {passed}/{total} cases passed &bull; {iters} critic iteration(s) &bull; {elapsed:.1f}s</div>
    </div>
    """


def _fail_card_html(msg: str) -> str:
    return f"""
    <div class="forge-fail-card">
        <strong>Build could not complete:</strong> {msg}
    </div>
    """


def build_agent_handler(
    brief: str,
    files: list[Any] | None,
    custom_agents: dict[str, tuple[Path, Path]],
) -> tuple[str, str, Any, Any, dict[str, tuple[Path, Path]], Any]:
    if not brief or len(brief.split()) < 20:
        return (
            _fail_card_html("Please enter a brief of at least 20 words."),
            "",
            gr.update(visible=False, value=None),
            gr.update(visible=False, value=None),
            custom_agents,
            gr.update(),
        )
    if not files:
        return (
            _fail_card_html("Please upload at least one document (.txt, .md, .pdf, .csv)."),
            "",
            gr.update(visible=False, value=None),
            gr.update(visible=False, value=None),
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
            _fail_card_html(f"{exc}"),
            "",
            gr.update(visible=False, value=None),
            gr.update(visible=False, value=None),
            custom_agents,
            gr.update(),
        )

    report_path = out_dir / "report.md"
    agent_path = out_dir / "agent.json"
    scorecard_path = out_dir / "scorecard.json"

    report_md = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    summary = '<div class="forge-result-card"><div class="forge-score-label">Build finished.</div></div>'
    if scorecard_path.exists():
        sc = json.loads(scorecard_path.read_text(encoding="utf-8"))
        pct = float(sc.get("final_pass_rate", 0.0)) * 100
        iters = sc.get("iterations", [])
        last = iters[-1] if iters else {}
        summary = _result_card_html(
            pct=pct,
            passed=int(last.get("passed", 0)),
            total=int(last.get("total_cases", 0)),
            iters=len(iters),
            elapsed=float(state.elapsed_seconds),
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
        gr.update(visible=report_path.exists(), value=str(report_path) if report_path.exists() else None),
        gr.update(visible=agent_path.exists(), value=str(agent_path) if agent_path.exists() else None),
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


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
.gradio-container {
    font-family: 'Inter', sans-serif !important;
    max-width: 960px !important;
    margin: 0 auto !important;
}
.forge-hero {
    text-align: center;
    padding: 1.5rem 1rem 1rem 1rem;
    background: linear-gradient(135deg, rgba(79,70,229,0.08) 0%, rgba(124,58,237,0.08) 100%);
    border: 1px solid rgba(124,58,237,0.18);
    border-radius: 18px;
    margin-bottom: 1.2rem;
}
.forge-hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 50%, #EC4899 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.35rem 0;
    line-height: 1.15;
}
.forge-hero-sub {
    font-size: 1.05rem;
    color: #4B5563;
    margin: 0 0 0.9rem 0;
}
.forge-pills {
    display: flex;
    justify-content: center;
    gap: 0.5rem;
    flex-wrap: wrap;
}
.forge-pill {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
}
.pill-indigo { background: #EEF2FF; color: #4338CA; border: 1px solid #C7D2FE; }
.pill-violet { background: #F5F3FF; color: #6D28D9; border: 1px solid #DDD6FE; }
.pill-emerald { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }

.forge-result-card {
    background: linear-gradient(135deg, #F0FDF4, #ECFDF5);
    border: 1.5px solid #6EE7B7;
    border-radius: 16px;
    padding: 1.5rem 2rem;
    text-align: center;
    margin: 1rem 0;
}
.forge-score-big {
    font-size: 3.2rem;
    font-weight: 800;
    color: #059669;
    line-height: 1.1;
}
.forge-score-label {
    font-size: 0.95rem;
    color: #374151;
    margin-top: 0.35rem;
}
.forge-fail-card {
    background: #FEF2F2;
    border: 1.5px solid #FCA5A5;
    border-radius: 14px;
    padding: 1rem 1.25rem;
    color: #991B1B;
    margin: 0.75rem 0;
}
.forge-primary-btn {
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%) !important;
    border: none !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    border-radius: 10px !important;
    padding: 0.75rem 1.5rem !important;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.25) !important;
}
.forge-upload {
    border: 2px dashed #C7D2FE !important;
    border-radius: 12px !important;
}
"""


def create_demo() -> gr.Blocks:
    initial_choices = _available_agents({})
    default_agent = initial_choices[0] if initial_choices else None
    theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="violet")

    with gr.Blocks(title="ForgeAI — Build AI Agents from Your Docs", theme=theme, css=CUSTOM_CSS) as demo:
        custom_agents_state = gr.State({})

        gr.HTML(
            """
            <div class="forge-hero">
                <div class="forge-hero-title">ForgeAI</div>
                <div class="forge-hero-sub">The Agent That Builds Agents &mdash; Drop in your documents and a brief, or chat with verified demo agents.</div>
                <div class="forge-pills">
                    <span class="forge-pill pill-indigo">Auto-Grounded RAG</span>
                    <span class="forge-pill pill-violet">20+ Evals &amp; Critic Loop</span>
                    <span class="forge-pill pill-emerald">ZeroGPU Powered</span>
                </div>
            </div>
            """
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
                    elem_classes=["forge-upload"],
                )
                build_btn = gr.Button(
                    "Build My Agent",
                    variant="primary",
                    elem_classes=["forge-primary-btn"],
                )
                build_status = gr.HTML("")
                report_out = gr.Markdown("")
                with gr.Row():
                    report_dl = gr.File(label="Download Report (.md)", visible=False)
                    agent_dl = gr.File(label="Download Agent (.json)", visible=False)

            with gr.Tab("Chat"):
                agent_select = gr.Dropdown(
                    label="Select an Agent",
                    choices=initial_choices,
                    value=default_agent,
                )
                gr.ChatInterface(
                    fn=chat_handler,
                    additional_inputs=[agent_select, custom_agents_state],
                    examples=[
                        ["How many days of annual leave do employees get?"],
                        ["What is the minimum spares stock policy?"],
                        ["How do I reset my VPN password?"],
                    ],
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
