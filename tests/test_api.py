"""tests/test_api.py – FastAPI endpoint, auth, upload validation, worker, and chat tests."""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials

from api import worker
from api.main import (
    AnswersRequest,
    ChatRequest,
    chat_with_run_agent,
    create_run,
    download_artifacts,
    get_artifact,
    get_run,
    get_run_events,
    health,
    list_artifacts,
    list_runs,
    post_answers,
    post_cancel,
    verify_token,
)
from forgeai.db import Run, SessionLocal, init_db
from forgeai.schemas import AgentDef, OutputContract


def test_health_endpoint() -> None:
    res = health()
    assert res["status"] == "ok"
    assert "provider" in res
    assert isinstance(res["ollama_reachable"], bool)
    assert isinstance(res["configured_models"], list)


def test_verify_token_rejects_missing_env(monkeypatch) -> None:
    monkeypatch.delenv("FORGEAI_API_TOKEN", raising=False)
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="anything")
    with pytest.raises(HTTPException) as exc_info:
        verify_token(creds)
    assert exc_info.value.status_code == 401


def test_verify_token_rejects_wrong_token(monkeypatch) -> None:
    monkeypatch.setenv("FORGEAI_API_TOKEN", "secret-token")
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="wrong")
    with pytest.raises(HTTPException) as exc_info:
        verify_token(creds)
    assert exc_info.value.status_code == 401


def test_verify_token_accepts_valid_token(monkeypatch) -> None:
    monkeypatch.setenv("FORGEAI_API_TOKEN", "secret-token")
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="secret-token")
    assert verify_token(creds) == "secret-token"


def test_runs_get_not_found() -> None:
    init_db()
    with pytest.raises(HTTPException) as exc_info:
        get_run(99999, "secret-token")
    assert exc_info.value.status_code == 404


def test_upload_validation_rejects_short_brief() -> None:
    up = UploadFile(filename="doc.txt", file=io.BytesIO(b"Hello world policy text."))
    with pytest.raises(HTTPException) as exc_info:
        create_run(
            brief="Too short brief.",
            files=[up],
            _="secret",
        )
    assert exc_info.value.status_code == 422
    assert "20 words" in exc_info.value.detail


def test_upload_validation_rejects_bad_extension() -> None:
    long_brief = " ".join(["word"] * 25)
    up = UploadFile(filename="malware.exe", file=io.BytesIO(b"MZ"))
    with pytest.raises(HTTPException) as exc_info:
        create_run(brief=long_brief, files=[up], _="secret")
    assert exc_info.value.status_code == 422
    assert "Unsupported file type" in exc_info.value.detail


def test_upload_validation_rejects_scanned_pdf(tmp_path: Path) -> None:
    long_brief = " ".join(["word"] * 25)
    up = UploadFile(filename="scan.pdf", file=io.BytesIO(b"%PDF-1.4 empty"))
    with (
        patch("api.main.load_document", return_value="   "),
        pytest.raises(HTTPException) as exc_info,
    ):
        create_run(brief=long_brief, files=[up], _="secret")
    assert exc_info.value.status_code == 422
    assert "scanned" in exc_info.value.detail.lower()


def test_create_list_events_and_cancel(tmp_path: Path, monkeypatch) -> None:
    init_db()
    monkeypatch.chdir(tmp_path)
    long_brief = (
        "Build an HR policy assistant for shore staff covering annual leave, "
        "sick leave, carryover rules, meal caps, and travel expenses."
    )
    up = UploadFile(
        filename="leave.txt",
        file=io.BytesIO(b"Shore staff receive 28 days of paid annual leave per year."),
    )

    with patch("api.main.enqueue_run") as mock_enq:
        res = create_run(
            brief=long_brief,
            files=[up],
            run_name="test-hr-run",
            mode="unattended",
            _="secret",
        )
        mock_enq.assert_called_once()

    run_id = res["run_id"]
    assert res["status"] == "queued"

    runs = list_runs("secret")
    assert any(r["id"] == run_id and r["run_name"] == "test-hr-run" for r in runs)

    ev_resp = get_run_events(run_id, since=0, _="secret")
    assert len(ev_resp["events"]) >= 1
    ev_resp2 = get_run_events(run_id, since=ev_resp["next_since"], _="secret")
    assert ev_resp2["events"] == []

    cancel_resp = post_cancel(run_id, "secret")
    assert cancel_resp["cancelled"] is True
    assert get_run(run_id, "secret")["status"] == "cancelled"


def test_awaiting_answers_and_cancel_flow(tmp_path: Path) -> None:
    """Verify interactive mode pauses at awaiting_answers and resumes on POST /answers."""
    init_db()
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "policy.txt").write_text(
        "Employees get 28 days annual leave.\nMeals are $50 per day.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "artifacts"
    out_dir.mkdir()

    db = SessionLocal()
    try:
        row = Run(
            run_name="interactive-test",
            brief="Build an HR assistant for employees covering leave and meal expenses in detail.",
            doc_folder=str(docs_dir),
            output_dir=str(out_dir),
            status="queued",
            mode="interactive",
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        run_id = row.id
    finally:
        db.close()

    with worker._state_lock:
        worker._answer_events[run_id] = threading.Event()
        worker._approval_events[run_id] = threading.Event()
        worker._cancel_events[run_id] = threading.Event()

    def stub_propose(*args, **kwargs):
        return "doc_inspection", ["What tone should the bot use?"]

    def stub_extract(*args, **kwargs):
        raise RuntimeError("stop_after_answers_for_test")

    t = threading.Thread(
        target=worker.execute_run,
        args=(run_id,),
        kwargs={"skip_dense": True, "use_llm_judge": False},
        daemon=True,
    )
    with (
        patch("api.worker.propose_intake_questions", side_effect=stub_propose),
        patch("api.worker._extract_requirements", side_effect=stub_extract),
    ):
        t.start()
        # Wait until status becomes awaiting_answers
        deadline = time.time() + 5.0
        while time.time() < deadline:
            info = get_run(run_id, "secret")
            if info["status"] == "awaiting_answers":
                break
            time.sleep(0.05)

        assert get_run(run_id, "secret")["status"] == "awaiting_answers"
        assert get_run(run_id, "secret")["pending_questions"] == ["What tone should the bot use?"]

        ans_res = post_answers(run_id, AnswersRequest(answers=["Friendly"]), "secret")
        assert ans_res["accepted"] is True
        t.join(timeout=5.0)

    worker._cleanup_run_sync(run_id)


def test_artifacts_download_and_chat_with_busy_check(tmp_path: Path) -> None:
    init_db()
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "leave.txt").write_text(
        "Shore staff receive 28 days of paid annual leave per year.", encoding="utf-8"
    )
    out_dir = tmp_path / "artifacts"
    out_dir.mkdir()

    agent = AgentDef(
        name="HRBot",
        system_prompt="Answer from docs and cite source.",
        output_contract=OutputContract(),
        doc_folder=str(docs_dir),
    )
    (out_dir / "agent.json").write_text(agent.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text("# Report\nAll good.", encoding="utf-8")

    db = SessionLocal()
    try:
        row = Run(
            run_name="chat-test",
            brief="Build HR assistant.",
            doc_folder=str(docs_dir),
            output_dir=str(out_dir),
            status="done",
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        run_id = row.id
    finally:
        db.close()

    # Artifacts listing & fetch
    arts = list_artifacts(run_id, "secret")
    names = [a["name"] for a in arts["artifacts"]]
    assert "agent.json" in names
    assert "report.md" in names

    rep = get_artifact(run_id, "report.md", "secret")
    assert "All good" in rep["content"]
    ag_json = get_artifact(run_id, "agent.json", "secret")
    assert ag_json["name"] == "HRBot"

    # Download ZIP
    zip_resp = download_artifacts(run_id, "secret")
    assert zip_resp.media_type == "application/zip"

    # Busy check (409 when pipeline active)
    with patch("api.main.is_pipeline_busy", return_value=True), pytest.raises(HTTPException) as exc_info:
        chat_with_run_agent(run_id, ChatRequest(message="How many leave days?"), "secret")
    assert exc_info.value.status_code == 409

    # Normal chat with citations (mock embed_texts so no live Ollama needed)
    with (
        patch("api.main.is_pipeline_busy", return_value=False),
        patch("forgeai.llm.embed_texts", return_value=[[0.1] * 8]),
        patch("forgeai.runner_core.call_llm", return_value="According to leave.txt, staff get 28 days."),
        patch("forgeai.llm.call_llm", return_value="According to leave.txt, staff get 28 days."),
    ):
        chat_res = chat_with_run_agent(
            run_id,
            ChatRequest(message="How many leave days?", show_context=True),
            "secret",
        )
    assert "28 days" in chat_res["answer"]
    assert "leave.txt" in chat_res["sources"]
    assert len(chat_res["retrieved_chunks"]) >= 1
