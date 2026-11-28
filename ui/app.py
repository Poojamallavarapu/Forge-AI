"""
ui/app.py
─────────
ForgeAI Streamlit Front End (talks ONLY to FastAPI over HTTP).
4 tabs: Forge | Review | Chat | Report
"""

from __future__ import annotations

import json
import time
from typing import Any

import streamlit as st

from ui.api_client import APIError, ForgeAPIClient
from ui.components import (
    render_agent_diff,
    render_groundability_heatmap,
    render_score_trend_chart,
    render_stage_stepper,
)
from ui.state import get_client, init_session_state, select_run

st.set_page_config(
    page_title="ForgeAI — Agent Builder",
    page_icon="⚒️",
    layout="wide",
)

init_session_state()


def _safe_get_artifact(client: ForgeAPIClient, run_id: int, name: str) -> Any | None:
    try:
        return client.get_artifact(run_id, name)
    except APIError:
        return None


# ─────────────────────────── Sidebar ─────────────────────────────────────────

with st.sidebar:
    st.title("⚒️ ForgeAI")
    st.caption("The Agent That Builds, Tests & Fixes Agents")

    with st.expander("API Connection", expanded=False):
        st.session_state["api_url"] = st.text_input(
            "FastAPI URL", value=st.session_state["api_url"]
        )
        st.session_state["api_token"] = st.text_input(
            "Bearer Token", value=st.session_state["api_token"], type="password"
        )

    client = get_client()

    # Health indicator
    health_data: dict[str, Any] | None = None
    try:
        health_data = client.health()
        ollama_ok = health_data.get("ollama_reachable", False)
        provider = health_data.get("provider", "ollama")
        st.success(f"API Online • Provider: `{provider}`")
        if provider == "ollama":
            if ollama_ok:
                ready = health_data.get("models_ready", [])
                st.caption(f"Ollama reachable • Models ready: {', '.join(ready) or 'none'}")
            else:
                st.warning("Ollama unreachable at configured OLLAMA_BASE_URL.")
    except Exception as exc:
        st.error(f"API Offline: {exc}")

    st.divider()
    st.subheader("Runs")
    runs_list: list[dict[str, Any]] = []
    try:
        runs_list = client.list_runs()
    except APIError as exc:
        st.warning(f"Auth/API error loading runs: {exc.detail}")
    except Exception:
        pass

    if runs_list:
        labels = {
            r["id"]: f"#{r['id']} • {r['run_name']} [{r['status']}]"
            for r in runs_list
        }
        options = [r["id"] for r in runs_list]
        cur_id = st.session_state.get("active_run_id")
        default_idx = options.index(cur_id) if cur_id in options else 0
        chosen_id = st.selectbox(
            "Select Run",
            options=options,
            index=default_idx,
            format_func=lambda rid: labels.get(rid, str(rid)),
        )
        select_run(chosen_id)
    else:
        st.info("No runs yet. Start one in the Forge tab.")


# ─────────────────────────── Main Tabs ───────────────────────────────────────

tab_forge, tab_review, tab_chat, tab_report = st.tabs(
    ["⚒️ Forge", "🔍 Review", "💬 Chat", "📊 Report"]
)

active_run_id: int | None = st.session_state.get("active_run_id")
run_status_data: dict[str, Any] | None = None
if active_run_id is not None:
    try:
        run_status_data = client.get_run(active_run_id)
    except Exception:
        run_status_data = None


# ── TAB 1: FORGE ──────────────────────────────────────────────────────────────
with tab_forge:
    st.header("Build a New Grounded Agent")

    with st.form("forge_run_form"):
        col_left, col_right = st.columns([2, 1])
        with col_left:
            run_name = st.text_input("Run Name (optional)", placeholder="e.g. hr-assistant-v1")
            brief = st.text_area(
                "One-Paragraph Brief (>= 20 words)",
                height=130,
                placeholder=(
                    "Describe what the agent should do, its target audience, tone, "
                    "what topics it must answer from the docs, and what it should refuse..."
                ),
            )
            uploaded_files = st.file_uploader(
                "Knowledge Documents (.txt, .md, .pdf, .csv — max 20 MB total)",
                type=["txt", "md", "pdf", "csv"],
                accept_multiple_files=True,
            )
        with col_right:
            provider_choice = st.selectbox("Provider", ["ollama", "groq", "gemini"], index=0)
            mode_choice = st.selectbox("Intake Mode", ["unattended", "interactive"], index=0)
            human_cp = st.checkbox("Pause for Human Checkpoint after Guard", value=False)
            max_iters = st.slider("Max Critic Iterations", min_value=1, max_value=3, value=3)
            time_budget = st.number_input("Time Budget (minutes)", min_value=5, max_value=120, value=30)

        submitted = st.form_submit_button("Start Forge Run", type="primary", use_container_width=True)

    if submitted:
        if not uploaded_files:
            st.error("Please upload at least one document.")
        else:
            file_tuples = [
                (uf.name, uf.getvalue(), uf.type or "application/octet-stream")
                for uf in uploaded_files
            ]
            try:
                created = client.create_run(
                    brief=brief,
                    files=file_tuples,
                    run_name=run_name,
                    provider=provider_choice,
                    mode=mode_choice,
                    human_checkpoint=human_cp,
                    max_iterations=max_iters,
                    time_budget_minutes=int(time_budget),
                )
                select_run(created["run_id"])
                st.success(f"Run #{created['run_id']} queued!")
                st.rerun()
            except APIError as exc:
                st.error(f"Validation / API Error: {exc.detail}")
            except Exception as exc:
                st.error(f"Connection Error: {exc}")

    st.divider()

    if run_status_data:
        st.subheader(f"Active Run #{run_status_data['id']}: `{run_status_data['run_name']}`")
        r_status = run_status_data["status"]
        render_stage_stepper(run_status_data.get("current_stage", "queued"), r_status)
        st.progress(min(max(float(run_status_data.get("progress_percent", 0.0)) / 100.0, 0.0), 1.0))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Status", r_status.upper())
        m2.metric("Iteration", run_status_data.get("iteration", 0))
        m3.metric("Elapsed", f"{run_status_data.get('elapsed_seconds', 0.0):.1f}s")
        m4.metric("Tokens", run_status_data.get("total_tokens", 0))

        if r_status in ("queued", "running", "awaiting_answers", "awaiting_approval"):
            if st.button("🛑 Cancel Run"):
                try:
                    client.cancel_run(run_status_data["id"])
                    st.warning("Cancellation requested.")
                    st.rerun()
                except APIError as exc:
                    st.error(exc.detail)

        # Interactive Q&A prompt
        if r_status == "awaiting_answers":
            questions = run_status_data.get("pending_questions", [])
            st.warning("Intake needs your answers to clarify the brief:")
            with st.form("intake_answers_form"):
                ans_inputs = [
                    st.text_input(f"Q{i+1}: {q}", key=f"q_{run_status_data['id']}_{i}")
                    for i, q in enumerate(questions)
                ]
                if st.form_submit_button("Submit Answers"):
                    client.submit_answers(run_status_data["id"], ans_inputs)
                    st.success("Answers submitted; resuming pipeline.")
                    st.rerun()

        # Human checkpoint approval
        if r_status == "awaiting_approval":
            st.warning("Human Checkpoint: Review or edit extracted requirements before generation.")
            req_art = _safe_get_artifact(client, run_status_data["id"], "requirements.json")
            req_str = json.dumps(req_art, indent=2) if req_art else "{}"
            with st.form("checkpoint_form"):
                edited_json = st.text_area("requirements.json", value=req_str, height=260)
                c_ok, c_no = st.columns(2)
                approve_btn = c_ok.form_submit_button("✅ Approve & Continue", type="primary")
                reject_btn = c_no.form_submit_button("❌ Reject & Cancel")
                if approve_btn:
                    try:
                        parsed_req = json.loads(edited_json)
                        client.approve(run_status_data["id"], approved=True, requirements=parsed_req)
                        st.success("Approved! Resuming pipeline.")
                        st.rerun()
                    except json.JSONDecodeError as exc:
                        st.error(f"Invalid JSON: {exc}")
                elif reject_btn:
                    client.approve(run_status_data["id"], approved=False)
                    st.rerun()

        if run_status_data.get("error_message"):
            st.error(f"Error: {run_status_data['error_message']}")

        if r_status == "failed":
            if st.button("🔄 Resume Run from Checkpoint", type="primary"):
                try:
                    client.resume_run(run_status_data["id"])
                    st.success("Run re-queued! Resuming from last saved checkpoint...")
                    st.rerun()
                except APIError as exc:
                    st.error(exc.detail)

        # Event log polling
        try:
            ev_data = client.get_events(
                run_status_data["id"], since=st.session_state["events_cursor"]
            )
            if ev_data.get("events"):
                st.session_state["events_cache"].extend(ev_data["events"])
                st.session_state["events_cursor"] = ev_data["next_since"]
        except Exception:
            pass

        with st.expander("Live Event Log", expanded=True):
            for ev in reversed(st.session_state["events_cache"][-25:]):
                lvl = ev.get("level", "info").upper()
                st.text(f"[{ev.get('timestamp', '')[:19]}] [{lvl}] ({ev.get('stage')}) {ev.get('message')}")

        if r_status in ("queued", "running"):
            # Guard: skip auto-rerun in test environments (AppTest sets STREAMLIT_TESTING)
            import os
            if not os.environ.get("STREAMLIT_TESTING"):
                time.sleep(2.0)
                st.rerun()


# ── TAB 2: REVIEW ─────────────────────────────────────────────────────────────
with tab_review:
    st.header("Requirements, Groundability & Agent Diff")
    if not active_run_id:
        st.info("Select or start a run first.")
    else:
        req_data = _safe_get_artifact(client, active_run_id, "requirements.json")
        if req_data:
            st.subheader("Extracted Requirements")
            c1, c2, c3 = st.columns(3)
            c1.write(f"**Audience:** {req_data.get('audience', '')}")
            c2.write(f"**Tone:** {req_data.get('tone', '')}")
            c3.write(f"**Scope:** {req_data.get('scope', '')}")
            st.write("**Must Answer Topics:**", req_data.get("must_answer_topics", []))
            st.write("**Must Refuse Topics:**", req_data.get("must_refuse_topics", []))

        st.subheader("Groundability Heatmap")
        ground_data = _safe_get_artifact(client, active_run_id, "groundability.json")
        if ground_data:
            render_groundability_heatmap(ground_data)
        else:
            st.info("groundability.json not produced yet.")

        st.subheader("Agent Definition & Version Diff")
        agent_v0 = _safe_get_artifact(client, active_run_id, "agent_v0.json")
        agent_final = _safe_get_artifact(client, active_run_id, "agent.json")
        if agent_v0 and agent_final:
            render_agent_diff(agent_v0, agent_final)
        elif agent_final or agent_v0:
            st.json(agent_final or agent_v0)
        else:
            st.info("No agent definition artifacts found yet.")


# ── TAB 3: CHAT ───────────────────────────────────────────────────────────────
with tab_chat:
    st.header("Chat With Your Produced Agent")
    if not active_run_id:
        st.info("Select a completed run to chat.")
    else:
        show_ctx = st.toggle("Show retrieved context & tool calls", value=False)

        # Starter questions from evals.json
        evals_data = _safe_get_artifact(client, active_run_id, "evals.json")
        if evals_data and evals_data.get("cases"):
            sample_qs = [c["question"] for c in evals_data["cases"][:3]]
            st.caption("Starter questions from generated eval suite:")
            q_cols = st.columns(len(sample_qs))
            for idx, sq in enumerate(sample_qs):
                if q_cols[idx].button(sq[:60] + ("..." if len(sq) > 60 else ""), key=f"starter_{idx}"):
                    st.session_state["pending_starter_q"] = sq

        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    st.caption("Sources: " + ", ".join(f"`{s}`" for s in msg["sources"]))
                if msg.get("refused"):
                    st.warning("Agent refused this question (out of scope).")
                if show_ctx and msg.get("retrieved_chunks"):
                    with st.expander("Retrieved Context & Tool Calls"):
                        for ch in msg["retrieved_chunks"]:
                            st.markdown(f"**[{ch['source']}]** {ch['text']}")

        prompt_input = st.chat_input("Ask the agent a question...")
        user_q = prompt_input or st.session_state.pop("pending_starter_q", None)

        if user_q:
            st.session_state["chat_history"].append({"role": "user", "content": user_q})
            try:
                reply = client.chat(
                    active_run_id,
                    message=user_q,
                    history=[
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state["chat_history"][:-1]
                    ],
                    show_context=show_ctx,
                )
                st.session_state["chat_history"].append(
                    {
                        "role": "assistant",
                        "content": reply.get("answer", ""),
                        "sources": reply.get("sources", []),
                        "refused": reply.get("refused", False),
                        "retrieved_chunks": reply.get("retrieved_chunks", []),
                    }
                )
                st.rerun()
            except APIError as exc:
                if exc.status_code == 409:
                    st.warning("Pipeline is currently running on CPU. Please wait for it to finish before chatting.")
                else:
                    st.error(f"Chat error: {exc.detail}")


# ── TAB 4: REPORT ─────────────────────────────────────────────────────────────
with tab_report:
    st.header("Honest Evaluation Report & Artifacts")
    if not active_run_id:
        st.info("Select a run to view its report.")
    else:
        scorecard = _safe_get_artifact(client, active_run_id, "scorecard.json")
        report_art = _safe_get_artifact(client, active_run_id, "report.md")

        if scorecard:
            trust_ok = scorecard.get("judge_reliable", False)
            if trust_ok:
                st.success("Judge Self-Test: PASS (Reliable)")
            else:
                st.error("⚠️ JUDGE UNRELIABLE — Judge self-test failed. Treat scores with caution.")

            iters = scorecard.get("iterations", [])
            last_it = iters[-1] if iters else {}
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Final Pass Rate", f"{float(scorecard.get('final_pass_rate', 0.0)) * 100:.1f}%")
            c2.metric("Cases Passed", f"{last_it.get('passed', 0)}/{last_it.get('total_cases', 0)}")
            c3.metric("Total Tokens", last_it.get("total_tokens", 0))
            c4.metric("LLM Latency", f"{float(last_it.get('latency_seconds', 0.0)):.1f}s")

            render_score_trend_chart(scorecard)

            failures = scorecard.get("remaining_failures", [])
            st.subheader("What Still Fails and Why")
            if not failures:
                st.info("No failing cases remain in the eval set.")
            else:
                fail_rows = [
                    {
                        "Case ID": f.get("case_id"),
                        "Verdict": f.get("verdict"),
                        "Failure Class": f.get("failure_class") or "unclassified",
                        "Evidence": "; ".join(f.get("evidence", [])),
                    }
                    for f in failures
                ]
                st.dataframe(fail_rows, use_container_width=True, hide_index=True)

        if report_art and "content" in report_art:
            with st.expander("Full Markdown Report (report.md)", expanded=False):
                st.markdown(report_art["content"])

        # Downloads
        col_dl1, col_dl2 = st.columns(2)
        if report_art and "content" in report_art:
            col_dl1.download_button(
                "⬇️ Download report.md",
                data=report_art["content"],
                file_name=f"forgeai_run_{active_run_id}_report.md",
                mime="text/markdown",
            )
        try:
            zip_bytes = client.download_zip(active_run_id)
            col_dl2.download_button(
                "📦 Download All Artifacts (.zip)",
                data=zip_bytes,
                file_name=f"forgeai_run_{active_run_id}_artifacts.zip",
                mime="application/zip",
            )
        except APIError:
            pass
