"""tests/test_ui.py – Streamlit UI smoke tests using AppTest and HTTP-isolation checks."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def test_ui_never_imports_forgeai_internals() -> None:
    """Ensure ui/ talks ONLY to FastAPI over HTTP and never imports forgeai."""
    ui_dir = Path("ui")
    for py_file in ui_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "import forgeai" not in content, f"{py_file} imports forgeai"
        assert "from forgeai" not in content, f"{py_file} imports from forgeai"


def test_streamlit_app_renders_with_mocked_api() -> None:
    """Verify ui/app.py renders cleanly with a mocked ForgeAPIClient."""
    sample_runs = [
        {
            "id": 1,
            "run_name": "hr-demo",
            "brief_excerpt": "HR assistant...",
            "status": "done",
            "final_pass_rate": 0.85,
            "judge_reliable": True,
            "created_at": "2026-11-27T12:00:00",
            "provider": "ollama",
        }
    ]
    sample_run_detail = {
        "id": 1,
        "run_name": "hr-demo",
        "status": "done",
        "current_stage": "done",
        "iteration": 1,
        "progress_percent": 100.0,
        "elapsed_seconds": 42.5,
        "total_tokens": 1200,
        "final_pass_rate": 0.85,
        "judge_reliable": True,
        "pending_questions": [],
        "error_message": "",
    }
    sample_scorecard = {
        "agent_name": "HRBot",
        "judge_reliable": True,
        "final_pass_rate": 0.85,
        "iterations": [
            {
                "iteration": 1,
                "total_cases": 20,
                "passed": 17,
                "pass_rate": 0.85,
                "grounded_rate": 0.95,
                "correct_rate": 0.85,
                "total_tokens": 1200,
                "latency_seconds": 42.5,
            }
        ],
        "remaining_failures": [],
    }

    def fake_artifact(self, run_id: int, name: str):
        if name == "scorecard.json":
            return sample_scorecard
        if name == "report.md":
            return {"name": "report.md", "content": "# HRBot Report\nPass rate: 85.0%"}
        if name == "groundability.json":
            return {
                "topics": [{"topic": "annual leave", "status": "green", "unsupported": False, "best_chunk_score": 0.03}],
                "summary": {"total": 1, "green": 1, "yellow": 0, "red": 0},
            }
        return {}

    import os

    with (
        patch("ui.api_client.ForgeAPIClient.health", return_value={"status": "ok", "provider": "ollama", "ollama_reachable": True, "models_ready": ["qwen2.5:7b"]}),
        patch("ui.api_client.ForgeAPIClient.list_runs", return_value=sample_runs),
        patch("ui.api_client.ForgeAPIClient.get_run", return_value=sample_run_detail),
        patch("ui.api_client.ForgeAPIClient.get_events", return_value={"events": [], "next_since": 0}),
        patch("ui.api_client.ForgeAPIClient.get_artifact", side_effect=fake_artifact, autospec=True),
        patch("ui.api_client.ForgeAPIClient.download_zip", return_value=b"PK\x03\x04"),
        patch.dict(os.environ, {"STREAMLIT_TESTING": "1"}),
    ):
        app_path = str(Path(__file__).resolve().parent.parent / "ui" / "app.py")
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
        assert not at.exception
        assert len(at.tabs) == 4


def test_user_app_never_imports_forgeai_internals() -> None:
    """Ensure ui/app_user.py also talks ONLY to FastAPI over HTTP."""
    user_app = Path("ui/app_user.py")
    if user_app.exists():
        content = user_app.read_text(encoding="utf-8")
        assert "import forgeai" not in content, "app_user.py imports forgeai"
        assert "from forgeai" not in content, "app_user.py imports from forgeai"
