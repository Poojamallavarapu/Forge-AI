"""
ui/components.py
────────────────
Reusable Streamlit visual components for ForgeAI (pure presentation; no forgeai imports).
"""

from __future__ import annotations

import difflib
import json
from typing import Any

import plotly.graph_objects as go
import streamlit as st

PIPELINE_STAGES = [
    ("intake", "1. Intake"),
    ("guard", "2. Guard"),
    ("generator", "3. Generator"),
    ("evalgen", "4. Evalgen"),
    ("judge", "5. Judge"),
    ("critic", "6. Critic"),
    ("report", "7. Report"),
]


def render_stage_stepper(current_stage: str, status: str) -> None:
    """Render a 7-stage horizontal pipeline progress indicator."""
    stage_order = [s[0] for s in PIPELINE_STAGES]
    try:
        cur_idx = stage_order.index(current_stage)
    except ValueError:
        cur_idx = len(stage_order) if status == "done" else -1

    cols = st.columns(len(PIPELINE_STAGES))
    for idx, (_key, label) in enumerate(PIPELINE_STAGES):
        with cols[idx]:
            if status == "done" or idx < cur_idx:
                st.success(label, icon="✅")
            elif idx == cur_idx and status == "failed":
                st.error(label, icon="❌")
            elif idx == cur_idx and status in ("running", "awaiting_answers", "awaiting_approval"):
                st.info(label, icon="⏳")
            else:
                st.caption(label)


def render_groundability_heatmap(groundability: dict[str, Any]) -> None:
    """Render Groundability Guard coverage table with GREEN/YELLOW/RED badges."""
    topics = groundability.get("topics", [])
    if not topics:
        st.info("No groundability topic records available yet.")
        return

    summary = groundability.get("summary", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Topics", summary.get("total", len(topics)))
    c2.metric("GREEN (Supported)", summary.get("green", 0))
    c3.metric("YELLOW (Partial)", summary.get("yellow", 0))
    c4.metric("RED (Unsupported)", summary.get("red", 0))

    badge_map = {"green": "🟢 GREEN", "yellow": "🟡 YELLOW", "red": "🔴 RED"}
    rows = []
    for t in topics:
        st_val = str(t.get("status", "yellow")).lower()
        rows.append(
            {
                "Topic": t.get("topic", ""),
                "Coverage": badge_map.get(st_val, st_val.upper()),
                "Moved to Refuse?": "Yes" if t.get("unsupported") else "No",
                "Best Score": round(float(t.get("best_chunk_score", 0.0)), 4),
                "Evidence Snippet": (t.get("evidence_snippet") or "")[:120],
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)


def render_agent_diff(agent_before: dict[str, Any], agent_after: dict[str, Any]) -> None:
    """Render unified diff between two AgentDef JSON versions."""
    before_txt = json.dumps(agent_before, indent=2).splitlines(keepends=True)
    after_txt = json.dumps(agent_after, indent=2).splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            before_txt,
            after_txt,
            fromfile="agent_v0.json",
            tofile="agent_final.json",
        )
    )
    if not diff_lines:
        st.info("No changes between initial and final AgentDef.")
    else:
        st.code("".join(diff_lines), language="diff")


def render_score_trend_chart(scorecard: dict[str, Any]) -> None:
    """Render Plotly line chart of pass/grounded/correct rates across iterations."""
    iterations = scorecard.get("iterations", [])
    if not iterations:
        st.info("No iteration score data available.")
        return

    xs = [f"Iter {it.get('iteration', i)}" for i, it in enumerate(iterations)]
    pass_rates = [round(float(it.get("pass_rate", 0.0)) * 100, 1) for it in iterations]
    grounded_rates = [round(float(it.get("grounded_rate", 0.0)) * 100, 1) for it in iterations]
    correct_rates = [round(float(it.get("correct_rate", 0.0)) * 100, 1) for it in iterations]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=pass_rates, mode="lines+markers", name="Pass Rate (%)"))
    fig.add_trace(go.Scatter(x=xs, y=grounded_rates, mode="lines+markers", name="Grounded (%)"))
    fig.add_trace(go.Scatter(x=xs, y=correct_rates, mode="lines+markers", name="Correct (%)"))
    fig.update_layout(
        title="Score Progression Across Iterations",
        yaxis=dict(range=[0, 105], title="Percentage (%)"),
        xaxis=dict(title="Iteration"),
        height=340,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)
