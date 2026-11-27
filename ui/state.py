"""
ui/state.py
───────────
Session-state defaults and helpers for the Streamlit UI.
"""

from __future__ import annotations

import os
from typing import Any

import streamlit as st

from ui.api_client import ForgeAPIClient


def init_session_state() -> None:
    """Initialize required keys in st.session_state once."""
    defaults: dict[str, Any] = {
        "api_url": os.environ.get("FORGEAI_API_URL", "http://127.0.0.1:8000"),
        "api_token": os.environ.get("FORGEAI_API_TOKEN", "forgeai-dev-token"),
        "active_run_id": None,
        "events_cache": [],
        "events_cursor": 0,
        "chat_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def get_client() -> ForgeAPIClient:
    """Build a ForgeAPIClient from current session state."""
    return ForgeAPIClient(
        base_url=st.session_state.get("api_url", "http://127.0.0.1:8000"),
        token=st.session_state.get("api_token", ""),
    )


def select_run(run_id: int | None) -> None:
    """Switch active run and reset per-run UI caches."""
    if st.session_state.get("active_run_id") != run_id:
        st.session_state["active_run_id"] = run_id
        st.session_state["events_cache"] = []
        st.session_state["events_cursor"] = 0
        st.session_state["chat_history"] = []
