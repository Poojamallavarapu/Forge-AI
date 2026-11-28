"""
api/main.py
───────────
FastAPI backend for ForgeAI with bearer-token auth, SQLite persistence,
multipart file uploads, background execution, interactive Q&A / approval,
artifact serving, ZIP download, and chat runner.
"""

from __future__ import annotations

import io
import json
import os
import uuid
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from api.worker import (
    enqueue_run,
    ensure_worker_started,
    is_pipeline_busy,
    request_cancel,
    submit_answers,
    submit_approval,
)
from forgeai.db import Run, SessionLocal, init_db
from forgeai.llm import _get_base_url, _get_provider, get_config
from forgeai.rag import load_document
from forgeai.runner_core import load_agent_def, run_agent

ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf", ".csv"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB total per run
MIN_BRIEF_WORDS = 20


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    ensure_worker_started()
    yield


app = FastAPI(title="ForgeAI API", version="0.2.0", lifespan=lifespan)
security = HTTPBearer()


def verify_token(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> str:
    """Validate bearer token against FORGEAI_API_TOKEN env var."""
    expected = os.environ.get("FORGEAI_API_TOKEN", "")
    if not expected or credentials.credentials != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing bearer token",
        )
    return credentials.credentials


# ─────────────────────────── Request / Response Models ───────────────────────


class AnswersRequest(BaseModel):
    answers: list[str] = Field(default_factory=list)


class ApproveRequest(BaseModel):
    approved: bool = True
    requirements: dict[str, Any] | None = None


class ChatRequest(BaseModel):
    message: str
    history: list[dict[str, str]] = Field(default_factory=list)
    show_context: bool = False


# ─────────────────────────── Health ──────────────────────────────────────────


@app.get("/health")
def health() -> dict[str, Any]:
    """Report API readiness, provider, Ollama reachability, and installed models."""
    provider = _get_provider().value
    base_url = _get_base_url().rstrip("/")
    cfg = get_config()
    configured_models = list((cfg.get("llm", {}).get("models", {}) or {}).values())

    ollama_reachable = False
    installed_models: list[str] = []
    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(f"{base_url}/api/tags")
            if resp.status_code == 200:
                ollama_reachable = True
                tags = resp.json().get("models", [])
                installed_models = [m.get("name", "") for m in tags if m.get("name")]
    except Exception:
        ollama_reachable = False

    matched_models = [
        m for m in configured_models if any(m in inst or inst.startswith(m) for inst in installed_models)
    ]

    return {
        "status": "ok",
        "provider": provider,
        "ollama_url": base_url,
        "ollama_reachable": ollama_reachable,
        "configured_models": configured_models,
        "installed_models": installed_models,
        "models_ready": matched_models,
        "pipeline_busy": is_pipeline_busy(),
    }


# ─────────────────────────── Create & List Runs ──────────────────────────────


@app.post("/runs")
def create_run(
    brief: Annotated[str, Form()],
    files: Annotated[list[UploadFile], File()],
    run_name: Annotated[str, Form()] = "",
    provider: Annotated[str, Form()] = "ollama",
    mode: Annotated[str, Form()] = "unattended",
    human_checkpoint: Annotated[bool, Form()] = False,
    max_iterations: Annotated[int, Form()] = 3,
    time_budget_minutes: Annotated[int, Form()] = 30,
    _: str = Depends(verify_token),
) -> dict[str, Any]:
    """Upload brief + documents, validate, and enqueue a ForgeAI run."""
    init_db()

    words = [w for w in brief.strip().split() if w]
    if len(words) < MIN_BRIEF_WORDS:
        raise HTTPException(
            status_code=422,
            detail=f"Brief must be at least {MIN_BRIEF_WORDS} words (got {len(words)}).",
        )

    if mode not in ("interactive", "unattended"):
        raise HTTPException(status_code=422, detail="mode must be 'interactive' or 'unattended'.")

    if not (1 <= max_iterations <= 3):
        raise HTTPException(status_code=422, detail="max_iterations must be between 1 and 3.")

    if not files:
        raise HTTPException(status_code=422, detail="At least one document file is required.")

    run_slug = f"run_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    base_run_dir = Path("runs") / run_slug
    docs_dir = base_run_dir / "docs"
    artifacts_dir = base_run_dir / "artifacts"
    docs_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    total_bytes = 0
    file_summaries: list[dict[str, Any]] = []

    for upload in files:
        safe_name = Path(upload.filename or "document.txt").name
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported file type '{ext}' for '{safe_name}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
            )
        content = upload.file.read()
        total_bytes += len(content)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Total upload size exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
            )
        dest = docs_dir / safe_name
        dest.write_bytes(content)

        # Scanned PDF / unreadable file detection
        if ext == ".pdf":
            try:
                extracted = load_document(dest)
            except Exception as exc:
                raise HTTPException(
                    status_code=422,
                    detail=f"Could not read PDF '{safe_name}': {exc}",
                )
            if len(extracted.strip()) < 20:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"PDF '{safe_name}' appears to be scanned or has no extractable text "
                        "(< 20 chars). Upload a text-based PDF or .txt/.md file."
                    ),
                )

        file_summaries.append({"filename": safe_name, "bytes": len(content)})

    effective_name = run_name.strip() or run_slug
    db = SessionLocal()
    try:
        run_row = Run(
            run_name=effective_name,
            brief=brief.strip(),
            doc_folder=str(docs_dir),
            output_dir=str(artifacts_dir),
            status="queued",
            mode=mode,
            human_checkpoint=human_checkpoint,
            max_iterations=max_iterations,
            time_budget_minutes=time_budget_minutes,
            current_stage="queued",
            progress_percent=0.0,
            provider=provider,
            events_json=[
                {
                    "seq": 0,
                    "timestamp": datetime.utcnow().isoformat(),
                    "stage": "queued",
                    "level": "info",
                    "message": f"Run queued with {len(file_summaries)} document(s).",
                    "data": {"files": file_summaries},
                }
            ],
        )
        db.add(run_row)
        db.commit()
        db.refresh(run_row)
        run_id = run_row.id
    finally:
        db.close()

    enqueue_run(run_id)

    return {
        "run_id": run_id,
        "run_name": effective_name,
        "status": "queued",
        "files": file_summaries,
        "output_dir": str(artifacts_dir),
    }


@app.get("/runs")
def list_runs(_: str = Depends(verify_token)) -> list[dict[str, Any]]:
    """List all past and active runs."""
    init_db()
    db = SessionLocal()
    try:
        rows = db.query(Run).order_by(Run.created_at.desc()).all()
        return [
            {
                "id": r.id,
                "run_name": r.run_name,
                "brief_excerpt": (r.brief[:120] + "...") if len(r.brief) > 120 else r.brief,
                "status": r.status,
                "final_pass_rate": r.final_pass_rate,
                "judge_reliable": r.judge_reliable,
                "created_at": r.created_at.isoformat() if r.created_at else "",
                "provider": r.provider,
            }
            for r in rows
        ]
    finally:
        db.close()


@app.get("/runs/{run_id}")
def get_run(run_id: int, _: str = Depends(verify_token)) -> dict[str, Any]:
    """Fetch full status and metrics for a run."""
    db = SessionLocal()
    try:
        row = db.query(Run).filter(Run.id == run_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return {
            "id": row.id,
            "run_name": row.run_name,
            "status": row.status,
            "mode": row.mode,
            "human_checkpoint": row.human_checkpoint,
            "current_stage": row.current_stage,
            "iteration": row.current_iteration,
            "progress_percent": row.progress_percent,
            "elapsed_seconds": row.total_latency_seconds,
            "total_tokens": row.total_tokens,
            "final_pass_rate": row.final_pass_rate,
            "judge_reliable": row.judge_reliable,
            "pending_questions": row.pending_questions_json or [],
            "error_message": row.error_message or "",
            "output_dir": row.output_dir,
            "provider": row.provider,
            "created_at": row.created_at.isoformat() if row.created_at else "",
            "finished_at": row.finished_at.isoformat() if row.finished_at else None,
        }
    finally:
        db.close()


@app.get("/runs/{run_id}/events")
def get_run_events(
    run_id: int,
    since: int = Query(0, ge=0),
    _: str = Depends(verify_token),
) -> dict[str, Any]:
    """Return incremental events starting at index `since`."""
    db = SessionLocal()
    try:
        row = db.query(Run).filter(Run.id == run_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail="Run not found")
        all_events = list(row.events_json or [])
        return {
            "run_id": run_id,
            "status": row.status,
            "next_since": len(all_events),
            "events": all_events[since:],
        }
    finally:
        db.close()


# ─────────────────────────── Interactive Controls ────────────────────────────


@app.post("/runs/{run_id}/answers")
def post_answers(
    run_id: int,
    req: AnswersRequest,
    _: str = Depends(verify_token),
) -> dict[str, Any]:
    """Submit user answers to intake questions (max 5)."""
    db = SessionLocal()
    try:
        row = db.query(Run).filter(Run.id == run_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail="Run not found")
        if row.status != "awaiting_answers":
            raise HTTPException(
                status_code=409,
                detail=f"Run is in status '{row.status}', not 'awaiting_answers'.",
            )
    finally:
        db.close()

    if len(req.answers) > 5:
        raise HTTPException(status_code=422, detail="Maximum 5 answers allowed.")

    ok = submit_answers(run_id, req.answers)
    if not ok:
        raise HTTPException(status_code=409, detail="Run is no longer waiting for answers.")
    return {"run_id": run_id, "accepted": True}


@app.post("/runs/{run_id}/approve")
def post_approve(
    run_id: int,
    req: ApproveRequest,
    _: str = Depends(verify_token),
) -> dict[str, Any]:
    """Approve or submit edited requirements.json at human checkpoint."""
    db = SessionLocal()
    try:
        row = db.query(Run).filter(Run.id == run_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail="Run not found")
        if row.status != "awaiting_approval":
            raise HTTPException(
                status_code=409,
                detail=f"Run is in status '{row.status}', not 'awaiting_approval'.",
            )
    finally:
        db.close()

    if not req.approved:
        request_cancel(run_id)
        return {"run_id": run_id, "approved": False, "cancelled": True}

    ok = submit_approval(run_id, req.requirements)
    if not ok:
        raise HTTPException(status_code=409, detail="Run is no longer awaiting approval.")
    return {"run_id": run_id, "approved": True}


@app.post("/runs/{run_id}/cancel")
def post_cancel(
    run_id: int,
    _: str = Depends(verify_token),
) -> dict[str, Any]:
    """Cancel a queued, paused, or running run."""
    db = SessionLocal()
    try:
        row = db.query(Run).filter(Run.id == run_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail="Run not found")
        if row.status in ("done", "failed", "cancelled"):
            return {"run_id": run_id, "status": row.status, "cancelled": False}
        if row.status in ("queued", "awaiting_answers", "awaiting_approval"):
            row.status = "cancelled"
            row.finished_at = datetime.utcnow()
            db.commit()
    finally:
        db.close()

    request_cancel(run_id)
    return {"run_id": run_id, "cancelled": True}


@app.post("/runs/{run_id}/resume")
def post_resume(
    run_id: int,
    _: str = Depends(verify_token),
) -> dict[str, Any]:
    """Resume a failed run from where it stopped, reusing saved artifacts."""
    from api.worker import enqueue_run as _enqueue

    db = SessionLocal()
    try:
        row = db.query(Run).filter(Run.id == run_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail="Run not found")
        if row.status != "failed":
            raise HTTPException(
                status_code=409,
                detail=f"Only failed runs can be resumed (current status: {row.status})"
            )
        # Reset status to queued so the worker picks it up
        row.status = "queued"
        row.error_message = None
        row.finished_at = None
        db.commit()
    finally:
        db.close()

    _enqueue(run_id)
    return {"run_id": run_id, "resumed": True, "message": "Run re-queued; will resume from last checkpoint."}


# ─────────────────────────── Artifacts & Download ────────────────────────────


def _get_run_output_dir(run_id: int) -> Path:
    db = SessionLocal()
    try:
        row = db.query(Run).filter(Run.id == run_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return Path(row.output_dir)
    finally:
        db.close()


@app.get("/runs/{run_id}/artifacts")
def list_artifacts(run_id: int, _: str = Depends(verify_token)) -> dict[str, Any]:
    """List artifacts produced by a run and their sizes."""
    out_dir = _get_run_output_dir(run_id)
    if not out_dir.exists():
        return {"run_id": run_id, "artifacts": []}

    items = [
        {"name": p.name, "bytes": p.stat().st_size}
        for p in sorted(out_dir.iterdir())
        if p.is_file()
    ]
    return {"run_id": run_id, "artifacts": items}


@app.get("/runs/{run_id}/artifacts/{name}")
def get_artifact(run_id: int, name: str, _: str = Depends(verify_token)) -> Any:
    """Return a single artifact (parsed JSON for .json, text payload for .md)."""
    out_dir = _get_run_output_dir(run_id)
    safe_name = Path(name).name
    target = out_dir / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Artifact '{safe_name}' not found")

    raw = target.read_text(encoding="utf-8")
    if target.suffix.lower() == ".json":
        return json.loads(raw)
    return {"name": safe_name, "content": raw}


@app.get("/runs/{run_id}/download")
def download_artifacts(run_id: int, _: str = Depends(verify_token)) -> StreamingResponse:
    """Stream a ZIP archive containing all artifacts for a run."""
    out_dir = _get_run_output_dir(run_id)
    if not out_dir.exists():
        raise HTTPException(status_code=404, detail="No artifacts directory found")

    files = [p for p in sorted(out_dir.iterdir()) if p.is_file()]
    if not files:
        raise HTTPException(status_code=404, detail="No artifacts available to download")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, arcname=f.name)
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="forgeai_run_{run_id}.zip"'},
    )


# ─────────────────────────── Chat Endpoint ───────────────────────────────────


@app.post("/runs/{run_id}/chat")
def chat_with_run_agent(
    run_id: int,
    req: ChatRequest,
    _: str = Depends(verify_token),
) -> dict[str, Any]:
    """Chat with the run's produced agent via runner_core."""
    if is_pipeline_busy():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Pipeline is currently running; chat is temporarily busy.",
        )

    out_dir = _get_run_output_dir(run_id)
    agent_path = out_dir / "agent.json"
    if not agent_path.exists():
        candidates = sorted(out_dir.glob("agent_v*.json"))
        if candidates:
            agent_path = candidates[-1]
        else:
            raise HTTPException(status_code=404, detail="Produced agent.json not found for this run")

    agent_def = load_agent_def(agent_path)

    question = req.message.strip()
    if req.history:
        recent = req.history[-4:]
        hist_text = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in recent
        )
        question_with_history = f"Conversation history:\n{hist_text}\n\nCurrent question: {question}"
    else:
        question_with_history = question

    resp = run_agent(
        question=question_with_history,
        agent_def=agent_def,
        base_dir=out_dir,
    )

    payload: dict[str, Any] = {
        "answer": resp.answer,
        "sources": resp.sources,
        "tool_calls": resp.tool_calls,
        "refused": resp.refused,
    }
    if req.show_context:
        payload["retrieved_chunks"] = [
            {"source": src, "text": txt}
            for src, txt in zip(resp.retrieved_sources, resp.retrieved_chunks)
        ]
    return payload
