"""
forgeai/db.py
─────────────
SQLAlchemy ORM models + session factory.

Tables
------
Run        – one row per forge run (brief, doc_folder, status, timestamps)
Iteration  – one row per critic/judge cycle within a run
CaseScore  – per-case judge result per iteration
CallLog    – per-LLM-call record for latency/token auditing
"""

from __future__ import annotations

import os
from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./forgeai.db")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


# ─────────────────────────── ORM models ──────────────────────────────────────


class Run(Base):
    """Top-level record for a forge run."""

    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    run_name: Mapped[str] = mapped_column(String(256), index=True)
    brief: Mapped[str] = mapped_column(Text)
    doc_folder: Mapped[str] = mapped_column(String(512))
    output_dir: Mapped[str] = mapped_column(String(512))
    status: Mapped[str] = mapped_column(String(64), default="queued")
    mode: Mapped[str] = mapped_column(String(32), default="unattended")
    human_checkpoint: Mapped[bool] = mapped_column(Boolean, default=False)
    max_iterations: Mapped[int] = mapped_column(Integer, default=3)
    time_budget_minutes: Mapped[int] = mapped_column(Integer, default=30)
    current_stage: Mapped[str] = mapped_column(String(64), default="queued")
    current_iteration: Mapped[int] = mapped_column(Integer, default=0)
    progress_percent: Mapped[float] = mapped_column(Float, default=0.0)
    provider: Mapped[str] = mapped_column(String(64), default="ollama")
    model_agent: Mapped[str] = mapped_column(String(128), default="")
    model_judge: Mapped[str] = mapped_column(String(128), default="")
    final_pass_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    judge_reliable: Mapped[bool] = mapped_column(Boolean, default=True)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_latency_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    pending_questions_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
    events_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    iterations: Mapped[list[IterationRecord]] = relationship(
        "IterationRecord", back_populates="run", cascade="all, delete-orphan"
    )
    call_logs: Mapped[list[CallLog]] = relationship(
        "CallLog", back_populates="run", cascade="all, delete-orphan"
    )


class IterationRecord(Base):
    """One judge/critic iteration within a run."""

    __tablename__ = "iterations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    run_id: Mapped[int] = mapped_column(Integer, ForeignKey("runs.id"), index=True)
    iteration_number: Mapped[int] = mapped_column(Integer)
    score_before: Mapped[float] = mapped_column(Float, default=0.0)
    score_after: Mapped[float] = mapped_column(Float, default=0.0)
    patches_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    regressions: Mapped[list | None] = mapped_column(JSON, nullable=True)
    stopped_early: Mapped[bool] = mapped_column(Boolean, default=False)
    stop_reason: Mapped[str] = mapped_column(String(256), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    run: Mapped[Run] = relationship("Run", back_populates="iterations")
    case_scores: Mapped[list[CaseScore]] = relationship(
        "CaseScore", back_populates="iteration", cascade="all, delete-orphan"
    )


class CaseScore(Base):
    """Per-case judge result for one iteration."""

    __tablename__ = "case_scores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    iteration_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("iterations.id"), index=True
    )
    case_id: Mapped[str] = mapped_column(String(128))
    verdict: Mapped[str] = mapped_column(String(32))
    grounded: Mapped[bool] = mapped_column(Boolean)
    correct: Mapped[bool] = mapped_column(Boolean)
    refused_correctly: Mapped[bool] = mapped_column(Boolean)
    failure_class: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    judge_used: Mapped[bool] = mapped_column(Boolean, default=False)

    iteration: Mapped[IterationRecord] = relationship(
        "IterationRecord", back_populates="case_scores"
    )


class CallLog(Base):
    """Per-LLM-call latency and token record."""

    __tablename__ = "call_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    run_id: Mapped[int] = mapped_column(Integer, ForeignKey("runs.id"), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    provider: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(128))
    call_type: Mapped[str] = mapped_column(String(64))
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    success: Mapped[bool] = mapped_column(Boolean, default=True)
    repair_attempts: Mapped[int] = mapped_column(Integer, default=0)

    run: Mapped[Run] = relationship("Run", back_populates="call_logs")


# ─────────────────────────── Helpers ─────────────────────────────────────────


def init_db() -> None:
    """Create all tables (idempotent) and add any missing columns on existing SQLite DBs."""
    from sqlalchemy import text

    Base.metadata.create_all(bind=engine)
    # Lightweight column migration for existing SQLite runs table
    needed_cols = {
        "mode": "VARCHAR(32) DEFAULT 'unattended'",
        "human_checkpoint": "BOOLEAN DEFAULT 0",
        "max_iterations": "INTEGER DEFAULT 3",
        "time_budget_minutes": "INTEGER DEFAULT 30",
        "current_stage": "VARCHAR(64) DEFAULT 'queued'",
        "current_iteration": "INTEGER DEFAULT 0",
        "progress_percent": "FLOAT DEFAULT 0.0",
        "pending_questions_json": "JSON",
        "events_json": "JSON",
        "error_message": "TEXT DEFAULT ''",
    }
    with engine.connect() as conn:
        existing = {
            row[1] for row in conn.execute(text("PRAGMA table_info(runs)")).fetchall()
        }
        for col, ddl in needed_cols.items():
            if col not in existing:
                conn.execute(text(f"ALTER TABLE runs ADD COLUMN {col} {ddl}"))
        conn.commit()


def get_session() -> sessionmaker:  # type: ignore[type-arg]
    """Return the session factory."""
    return SessionLocal
