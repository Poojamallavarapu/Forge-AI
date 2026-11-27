"""
ui/app_user.py
──────────────
ForgeAI – End-User Portal (clean, minimal, no internal details).

What users see:
  1. Hero landing with product tagline
  2. Brief input + document upload → "Build My Agent" button
  3. Animated progress bar while the pipeline runs
  4. Result card: score, verdict, and plain-language summary
  5. Chat tab: simple Q&A with the produced agent

Run with:
  streamlit run ui/app_user.py --server.port 8501

Env vars (same as dev app):
  FORGEAI_API_URL   – default http://127.0.0.1:8000
  FORGEAI_API_TOKEN – required
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from typing import Any

import streamlit as st

from ui.api_client import APIError, ForgeAPIClient
from ui.state import get_client, init_session_state, select_run

# ─────────────────────────── Page config ─────────────────────────────────────

st.set_page_config(
    page_title="ForgeAI — Build AI Agents from Your Docs",
    page_icon="🛠️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────── Custom CSS ──────────────────────────────────────

st.markdown(
    """
<style>
/* ── Fonts & base ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Hero section ── */
.hero-title {
    font-size: 2.8rem; font-weight: 700;
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-align: center; margin-bottom: 0.2rem;
}
.hero-sub {
    text-align: center; font-size: 1.1rem; color: #6B7280;
    margin-bottom: 2rem;
}

/* ── Cards ── */
.result-card {
    background: linear-gradient(135deg, #F0FDF4, #ECFDF5);
    border: 1.5px solid #6EE7B7; border-radius: 16px;
    padding: 2rem 2.5rem; text-align: center; margin: 1.5rem 0;
}
.score-big { font-size: 4rem; font-weight: 800; color: #059669; }
.score-label { font-size: 1rem; color: #374151; margin-top: -0.5rem; }

.fail-card {
    background: #FEF2F2; border: 1.5px solid #FCA5A5;
    border-radius: 16px; padding: 1.5rem 2rem; margin: 1rem 0;
}

/* ── Progress stages ── */
.stage-row { display: flex; align-items: center; gap: 10px; margin: 6px 0; }
.stage-dot-done  { width:12px; height:12px; border-radius:50%; background:#10B981; }
.stage-dot-active{ width:12px; height:12px; border-radius:50%; background:#F59E0B;
                   animation: pulse 1s infinite; }
.stage-dot-idle  { width:12px; height:12px; border-radius:50%; background:#E5E7EB; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
.stage-name-done  { color:#10B981; font-weight:600; font-size:.9rem; }
.stage-name-active{ color:#F59E0B; font-weight:600; font-size:.9rem; }
.stage-name-idle  { color:#9CA3AF; font-size:.9rem; }

/* ── Chat bubbles ── */
.chat-user   { background:#EEF2FF; border-radius:12px 12px 4px 12px;
               padding:.8rem 1.2rem; margin:.5rem 0; display:inline-block;
               max-width:85%; float:right; clear:both; }
.chat-agent  { background:#F9FAFB; border:1px solid #E5E7EB;
               border-radius:12px 12px 12px 4px;
               padding:.8rem 1.2rem; margin:.5rem 0; display:inline-block;
               max-width:85%; float:left; clear:both; }
.chat-wrap   { overflow:hidden; }

/* ── Buttons ── */
div[data-testid="stButton"] > button {
    border-radius: 10px; font-weight: 600;
}
div[data-testid="stButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #4F46E5, #7C3AED);
    border: none; color: white;
    padding: 0.75rem 2rem; font-size: 1rem;
}

/* ── Upload area ── */
div[data-testid="stFileUploader"] {
    border: 2px dashed #C7D2FE; border-radius: 12px; padding: 1rem;
}

/* ── Badges ── */
.badge-green { background:#D1FAE5; color:#065F46; border-radius:6px;
               padding:2px 10px; font-size:.8rem; font-weight:600; }
.badge-yellow{ background:#FEF3C7; color:#92400E; border-radius:6px;
               padding:2px 10px; font-size:.8rem; font-weight:600; }
.badge-red   { background:#FEE2E2; color:#991B1B; border-radius:6px;
               padding:2px 10px; font-size:.8rem; font-weight:600; }

/* Hide Streamlit default header/footer */
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────── Session state ───────────────────────────────────

init_session_state()
client: ForgeAPIClient = get_client()

STAGES = [
    ("intake",   "Understanding your brief"),
    ("guard",    "Checking groundability"),
    ("generate", "Writing the agent"),
    ("evalgen",  "Generating test cases"),
    ("judge",    "Running evaluations"),
    ("critic",   "Critic improvement loop"),
    ("report",   "Writing final report"),
]
STAGE_KEYS = [s[0] for s in STAGES]


def _stage_html(current_stage: str, status: str) -> str:
    """Return HTML for the compact progress stage list."""
    done_set = set(STAGE_KEYS[: STAGE_KEYS.index(current_stage)] if current_stage in STAGE_KEYS else [])
    if status == "done":
        done_set = set(STAGE_KEYS)
    rows = []
    for key, label in STAGES:
        if key in done_set:
            dot, cls = "stage-dot-done", "stage-name-done"
            tick = "✓ "
        elif key == current_stage and status not in ("done", "failed"):
            dot, cls = "stage-dot-active", "stage-name-active"
            tick = "⟳ "
        else:
            dot, cls = "stage-dot-idle", "stage-name-idle"
            tick = ""
        rows.append(
            f'<div class="stage-row">'
            f'<div class="{dot}"></div>'
            f'<span class="{cls}">{tick}{label}</span>'
            f"</div>"
        )
    return "\n".join(rows)


def _verdict_badge(pass_rate: float) -> str:
    pct = pass_rate * 100
    if pct >= 75:
        return f'<span class="badge-green">PASS ({pct:.0f}%)</span>'
    if pct >= 50:
        return f'<span class="badge-yellow">PARTIAL ({pct:.0f}%)</span>'
    return f'<span class="badge-red">FAIL ({pct:.0f}%)</span>'


def _safe_artifact(run_id: int, name: str) -> Any | None:
    try:
        return client.get_artifact(run_id, name)
    except APIError:
        return None


# ─────────────────────────── Hero header ─────────────────────────────────────

st.markdown('<div class="hero-title">🛠️ ForgeAI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Drop in your documents. Get a battle-tested AI agent in minutes.</div>',
    unsafe_allow_html=True,
)

# API health check (silent — user doesn't need to see internals)
_api_ok = False
_active_provider = "ollama"
try:
    _h = client.health()
    _api_ok = True
    _active_provider = _h.get("provider", "ollama")
except Exception:
    st.error(
        "⚠️ Cannot reach the ForgeAI service. "
        "Please ensure the backend is running and refresh the page."
    )
    st.stop()

# ─────────────────────────── Tabs ────────────────────────────────────────────

tab_build, tab_chat, tab_history = st.tabs(["🚀 Build Agent", "💬 Chat", "📋 My Runs"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — BUILD AGENT
# ══════════════════════════════════════════════════════════════════════════════
with tab_build:
    active_id: int | None = st.session_state.get("active_run_id")
    run_data: dict[str, Any] | None = None
    if active_id:
        try:
            run_data = client.get_run(active_id)
        except Exception:
            run_data = None

    # ── If a run is active, show progress; otherwise show the form ──
    if run_data and run_data.get("status") not in ("done", "failed", "cancelled", None):
        status = run_data["status"]
        stage  = run_data.get("current_stage", "queued")
        pct    = float(run_data.get("progress_percent", 0)) / 100.0

        st.markdown("### ⚙️ Building your agent…")
        st.progress(pct)
        st.markdown(_stage_html(stage, status), unsafe_allow_html=True)

        elapsed = run_data.get("elapsed_seconds", 0)
        st.caption(f"Elapsed: {elapsed:.0f}s — this may take several minutes on local CPU.")

        col_cancel, _ = st.columns([1, 3])
        if col_cancel.button("🛑 Cancel"):
            try:
                client.cancel_run(active_id)
                st.session_state["active_run_id"] = None
                st.rerun()
            except APIError as e:
                st.error(e.detail)

        # Auto-rerun polling (skipped in test mode)
        if not os.environ.get("STREAMLIT_TESTING"):
            time.sleep(3.0)
            st.rerun()

    elif run_data and run_data.get("status") == "done":
        # ── Result card ──
        scorecard  = _safe_artifact(active_id, "scorecard.json") or {}
        report_art = _safe_artifact(active_id, "report.md") or {}
        pass_rate  = float(scorecard.get("final_pass_rate", 0))
        iters      = scorecard.get("iterations", [{}])
        last       = iters[-1] if iters else {}

        pct_int = int(pass_rate * 100)
        color = "#059669" if pct_int >= 75 else ("#D97706" if pct_int >= 50 else "#DC2626")

        st.markdown(
            f"""
            <div class="result-card">
              <div class="score-big" style="color:{color}">{pct_int}%</div>
              <div class="score-label">eval pass rate</div>
              <div style="margin-top:1rem">
                {_verdict_badge(pass_rate)}
              </div>
              <p style="color:#6B7280; margin-top:1rem; font-size:.95rem">
                Passed <strong>{last.get('passed',0)}</strong> of
                <strong>{last.get('total_cases',0)}</strong> test cases
                across <strong>{len(iters)}</strong> critic iteration(s).
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if report_art.get("content"):
            with st.expander("📄 View full evaluation report"):
                st.markdown(report_art["content"])

        # Downloads
        dc1, dc2, dc3 = st.columns(3)
        if report_art.get("content"):
            dc1.download_button(
                "⬇️ Report (.md)",
                data=report_art["content"],
                file_name=f"forgeai_report_{active_id}.md",
                mime="text/markdown",
            )
        agent_art = _safe_artifact(active_id, "agent.json")
        if agent_art:
            import json
            dc2.download_button(
                "🤖 Agent (.json)",
                data=json.dumps(agent_art, indent=2),
                file_name=f"forgeai_agent_{active_id}.json",
                mime="application/json",
            )
        try:
            zip_bytes = client.download_zip(active_id)
            dc3.download_button(
                "📦 All Artifacts (.zip)",
                data=zip_bytes,
                file_name=f"forgeai_run_{active_id}.zip",
                mime="application/zip",
            )
        except APIError:
            pass

        st.divider()
        if st.button("🔄 Build Another Agent", type="primary"):
            st.session_state["active_run_id"] = None
            st.rerun()

    elif run_data and run_data.get("status") == "failed":
        err = run_data.get("error_message", "Unknown error")
        st.markdown(
            f'<div class="fail-card">❌ <strong>Build failed:</strong> {err}</div>',
            unsafe_allow_html=True,
        )
        if st.button("Try Again"):
            st.session_state["active_run_id"] = None
            st.rerun()

    else:
        # ── Build form ──
        st.markdown("#### 1️⃣ Describe your agent")
        brief = st.text_area(
            "What should your agent know and do?",
            height=120,
            placeholder=(
                "Example: I need an HR assistant that answers employee questions about "
                "leave policies, expense reimbursements, and code of conduct. "
                "It should refuse to answer anything outside these topics."
            ),
            label_visibility="collapsed",
        )

        st.markdown("#### 2️⃣ Upload your knowledge documents")
        st.caption("Supported: .txt, .md, .pdf, .csv — up to 20 MB total")
        uploaded_files = st.file_uploader(
            "Drop files here",
            type=["txt", "md", "pdf", "csv"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded_files:
            st.caption(f"✅ {len(uploaded_files)} file(s) ready: " + ", ".join(f.name for f in uploaded_files))

        st.markdown("#### 3️⃣ Launch")
        col_btn, col_note = st.columns([1, 2])
        launch = col_btn.button("🚀 Build My Agent", type="primary", use_container_width=True)
        if _active_provider == "ollama":
            col_note.caption("Runs locally on Ollama. First run may take 10–50 min on CPU.")
        else:
            col_note.caption("Builds, tests, and refines your agent automatically in a few minutes.")

        if launch:
            if not brief or len(brief.split()) < 20:
                st.error("Please write a brief of at least 20 words.")
            elif not uploaded_files:
                st.error("Please upload at least one document.")
            else:
                file_tuples = [
                    (f.name, f.getvalue(), f.type or "application/octet-stream")
                    for f in uploaded_files
                ]
                try:
                    result = client.create_run(
                        brief=brief,
                        files=file_tuples,
                        provider=_active_provider,
                        mode="unattended",
                        human_checkpoint=False,
                        max_iterations=3,
                        time_budget_minutes=90,
                    )
                    select_run(result["run_id"])
                    st.success(f"Agent build started! (run #{result['run_id']})")
                    st.rerun()
                except APIError as exc:
                    st.error(f"Error: {exc.detail}")
                except Exception as exc:
                    st.error(f"Could not connect to service: {exc}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — CHAT
# ══════════════════════════════════════════════════════════════════════════════
with tab_chat:
    active_id = st.session_state.get("active_run_id")
    run_data_chat: dict[str, Any] | None = None
    if active_id:
        with contextlib.suppress(Exception):
            run_data_chat = client.get_run(active_id)

    if not active_id or not run_data_chat or run_data_chat.get("status") != "done":
        st.markdown("### 💬 Chat with your agent")
        st.info("Build an agent first (Build Agent tab), then come back here to chat with it.")
    else:
        agent_art = _safe_artifact(active_id, "agent.json") or {}
        agent_name = agent_art.get("name", "Your Agent")

        st.markdown(f"### 💬 Chatting with **{agent_name}**")
        st.caption("Ask anything covered by your documents. The agent will refuse out-of-scope questions.")

        # Starter question chips from eval suite
        evals = _safe_artifact(active_id, "evals.json") or {}
        sample_qs = [c["question"] for c in evals.get("cases", [])[:3] if c.get("category") == "answerable"]
        if sample_qs:
            st.caption("💡 Try a sample question:")
            q_cols = st.columns(len(sample_qs))
            for i, sq in enumerate(sample_qs):
                label = sq[:55] + "…" if len(sq) > 55 else sq
                if q_cols[i].button(label, key=f"user_starter_{i}"):
                    st.session_state["pending_starter_q"] = sq

        # Chat history display
        for msg in st.session_state.get("chat_history", []):
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                st.markdown(
                    f'<div class="chat-wrap"><div class="chat-user">🧑 {content}</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                refused_flag = "⛔ *(Out of scope — I can't answer that.)*\n\n" if msg.get("refused") else ""
                sources = msg.get("sources", [])
                src_line = ""
                if sources:
                    src_line = "\n\n<small>📎 Source: " + ", ".join(f"`{s}`" for s in sources) + "</small>"
                st.markdown(
                    f'<div class="chat-wrap"><div class="chat-agent">🤖 {refused_flag}{content}{src_line}</div></div>',
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        prompt = st.chat_input("Ask a question…")
        user_q = prompt or st.session_state.pop("pending_starter_q", None)

        if user_q:
            st.session_state.setdefault("chat_history", []).append({"role": "user", "content": user_q})
            with st.spinner("Thinking…"):
                try:
                    reply = client.chat(
                        active_id,
                        message=user_q,
                        history=[
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state["chat_history"][:-1]
                        ],
                        show_context=False,
                    )
                    st.session_state["chat_history"].append(
                        {
                            "role": "assistant",
                            "content": reply.get("answer", ""),
                            "sources": reply.get("sources", []),
                            "refused": reply.get("refused", False),
                        }
                    )
                except APIError as exc:
                    if exc.status_code == 409:
                        st.warning("The pipeline is busy — please wait for the build to finish.")
                    else:
                        st.error(f"Error: {exc.detail}")
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MY RUNS (history)
# ══════════════════════════════════════════════════════════════════════════════
with tab_history:
    st.markdown("### 📋 My Past Runs")
    try:
        runs = client.list_runs()
    except Exception:
        runs = []

    if not runs:
        st.info("No runs yet. Build your first agent in the 'Build Agent' tab!")
    else:
        for r in reversed(runs):
            status = r.get("status", "unknown")
            score  = r.get("final_pass_rate")
            icon   = {"done": "✅", "failed": "❌", "running": "⏳", "cancelled": "🚫"}.get(status, "❓")
            score_str = f"{score*100:.0f}%" if score is not None else "—"

            with st.container():
                c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
                run_label = r.get("run_name") or f"Run #{r['id']}"
                c1.markdown(f"**{icon} {run_label}**")
                c2.markdown(f"Score: **{score_str}**")
                c3.markdown(f"`{status}`")
                if c4.button("Load", key=f"load_run_{r['id']}"):
                    select_run(r["id"])
                    st.session_state["active_tab"] = "chat"
                    st.rerun()
            st.divider()
