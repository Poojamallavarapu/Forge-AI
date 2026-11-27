"""
api/main.py
───────────
FastAPI wrapper for ForgeAI with bearer-token auth and SQLite persistence.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from forgeai.db import Run, SessionLocal, init_db
from forgeai.graph import run_forge_pipeline

app = FastAPI(title="ForgeAI API", version="0.1.0")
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


@app.on_event("startup")
def on_startup() -> None:
    init_db()


class ForgeRunRequest(BaseModel):
    run_name: str
    brief: str
    doc_folder: str
    output_dir: str = "./runs/api_run"
    skip_dense: bool = False


class ForgeRunResponse(BaseModel):
    run_id: int
    run_name: str
    status: str
    final_pass_rate: float | None
    judge_reliable: bool
    output_dir: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/runs", response_model=ForgeRunResponse)
def create_run(
    req: ForgeRunRequest,
    _: str = Depends(verify_token),
) -> ForgeRunResponse:
    """Trigger a ForgeAI pipeline run and persist results to SQLite."""
    init_db()
    db = SessionLocal()
    run_row = Run(
        run_name=req.run_name,
        brief=req.brief,
        doc_folder=req.doc_folder,
        output_dir=req.output_dir,
        status="running",
    )
    db.add(run_row)
    db.commit()
    db.refresh(run_row)

    try:
        final_state = run_forge_pipeline(
            brief=req.brief,
            doc_folder=req.doc_folder,
            output_dir=req.output_dir,
            non_interactive=True,
            skip_dense=req.skip_dense,
        )
        pass_rate = (
            final_state.scorecard.final_pass_rate if final_state.scorecard else 0.0
        )
        judge_ok = (
            final_state.scorecard.judge_reliable if final_state.scorecard else True
        )
        run_row.status = "done"
        run_row.final_pass_rate = pass_rate
        run_row.judge_reliable = judge_ok
        run_row.finished_at = datetime.utcnow()
        db.commit()

        return ForgeRunResponse(
            run_id=run_row.id,
            run_name=run_row.run_name,
            status=run_row.status,
            final_pass_rate=pass_rate,
            judge_reliable=judge_ok,
            output_dir=req.output_dir,
        )
    except Exception as exc:
        run_row.status = "failed"
        run_row.finished_at = datetime.utcnow()
        db.commit()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        db.close()


@app.get("/runs/{run_id}")
def get_run(run_id: int, _: str = Depends(verify_token)) -> dict[str, Any]:
    """Fetch a run record by ID."""
    db = SessionLocal()
    try:
        row = db.query(Run).filter(Run.id == run_id).first()
        if row is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return {
            "id": row.id,
            "run_name": row.run_name,
            "status": row.status,
            "final_pass_rate": row.final_pass_rate,
            "judge_reliable": row.judge_reliable,
            "output_dir": row.output_dir,
            "created_at": row.created_at.isoformat(),
        }
    finally:
        db.close()
