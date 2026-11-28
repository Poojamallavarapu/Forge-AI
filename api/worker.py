"""
api/worker.py
─────────────
Background single-worker pipeline runner for FastAPI.
Enforces one active run at a time (CPU-only Ollama), emits incremental events,
supports interactive Q&A pause, human-checkpoint approval pause, cancellation,
and time-budget enforcement.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from forgeai.critic import run_critic
from forgeai.db import Run, SessionLocal, init_db
from forgeai.evalgen import run_evalgen
from forgeai.generator import run_generator
from forgeai.graph import _should_continue_after_judge
from forgeai.guard import run_guard
from forgeai.intake import _extract_requirements, _self_answer, propose_intake_questions
from forgeai.judge import run_judge
from forgeai.llm import LLMCallLog, get_model_for_role
from forgeai.report import run_report
from forgeai.schemas import AgentDef, CaseResult, EvalSet, ForgeState, Requirements

logger = logging.getLogger(__name__)

# Single-worker queue & active-run lock (chat returns 409 while locked)
_run_queue: queue.Queue[int] = queue.Queue()
_active_run_lock = threading.Lock()
_worker_started = False
_worker_start_lock = threading.Lock()

# Per-run synchronization primitives
_state_lock = threading.Lock()
_answer_events: dict[int, threading.Event] = {}
_answer_payloads: dict[int, list[str]] = {}
_approval_events: dict[int, threading.Event] = {}
_approval_payloads: dict[int, dict[str, Any] | None] = {}
_cancel_events: dict[int, threading.Event] = {}


def is_pipeline_busy() -> bool:
    """Return True if a background pipeline run is currently executing."""
    return _active_run_lock.locked()


def ensure_worker_started() -> None:
    """Start the background worker thread once (idempotent)."""
    global _worker_started
    with _worker_start_lock:
        if _worker_started:
            return
        t = threading.Thread(target=_worker_loop, name="forgeai-worker", daemon=True)
        t.start()
        _worker_started = True


def enqueue_run(run_id: int) -> None:
    """Register sync primitives and enqueue a run ID."""
    with _state_lock:
        _answer_events[run_id] = threading.Event()
        _approval_events[run_id] = threading.Event()
        _cancel_events[run_id] = threading.Event()
    ensure_worker_started()
    _run_queue.put(run_id)


def submit_answers(run_id: int, answers: list[str]) -> bool:
    """Deliver answers to a run waiting in `awaiting_answers`."""
    with _state_lock:
        ev = _answer_events.get(run_id)
        if ev is None:
            return False
        _answer_payloads[run_id] = answers
        ev.set()
        return True


def submit_approval(run_id: int, requirements_dict: dict[str, Any] | None = None) -> bool:
    """Deliver approval (and optional edited requirements) to `awaiting_approval`."""
    with _state_lock:
        ev = _approval_events.get(run_id)
        if ev is None:
            return False
        _approval_payloads[run_id] = requirements_dict
        ev.set()
        return True


def request_cancel(run_id: int) -> bool:
    """Signal cancellation for a queued/running/paused run."""
    with _state_lock:
        ev = _cancel_events.get(run_id)
        if ev is not None:
            ev.set()
        # Wake up any paused wait loops
        if run_id in _answer_events:
            _answer_events[run_id].set()
        if run_id in _approval_events:
            _approval_events[run_id].set()
        return True


def _is_cancelled(run_id: int) -> bool:
    with _state_lock:
        ev = _cancel_events.get(run_id)
        return ev.is_set() if ev is not None else False


def _update_run(run_id: int, **fields: Any) -> None:
    db = SessionLocal()
    try:
        row = db.query(Run).filter(Run.id == run_id).first()
        if row is not None:
            for k, v in fields.items():
                setattr(row, k, v)
            db.commit()
    finally:
        db.close()


def _emit_event(
    run_id: int,
    stage: str,
    message: str,
    level: str = "info",
    data: dict[str, Any] | None = None,
) -> None:
    db = SessionLocal()
    try:
        row = db.query(Run).filter(Run.id == run_id).first()
        if row is None:
            return
        events = list(row.events_json or [])
        events.append(
            {
                "seq": len(events),
                "timestamp": datetime.utcnow().isoformat(),
                "stage": stage,
                "level": level,
                "message": message,
                "data": data or {},
            }
        )
        row.events_json = events
        db.commit()
    finally:
        db.close()


def _cleanup_run_sync(run_id: int) -> None:
    with _state_lock:
        _answer_events.pop(run_id, None)
        _answer_payloads.pop(run_id, None)
        _approval_events.pop(run_id, None)
        _approval_payloads.pop(run_id, None)
        _cancel_events.pop(run_id, None)


def _worker_loop() -> None:
    while True:
        run_id = _run_queue.get()
        try:
            with _active_run_lock:
                execute_run(run_id)
        except Exception as exc:
            logger.exception("Worker crashed on run %d: %s", run_id, exc)
        finally:
            _cleanup_run_sync(run_id)
            _run_queue.task_done()


def execute_run(run_id: int, skip_dense: bool = False, use_llm_judge: bool = True) -> None:
    """Execute one ForgeAI run stage-by-stage with DB progress & pause support."""
    init_db()
    db = SessionLocal()
    try:
        row = db.query(Run).filter(Run.id == run_id).first()
        if row is None:
            return
        if row.status == "cancelled" or _is_cancelled(run_id):
            _update_run(run_id, status="cancelled", finished_at=datetime.utcnow())
            _emit_event(run_id, "cancelled", "Run cancelled before start.", level="warning")
            return

        brief = row.brief
        doc_folder = row.doc_folder
        output_dir = row.output_dir
        mode = row.mode or "unattended"
        human_checkpoint = bool(row.human_checkpoint)
        max_iterations = max(1, min(int(row.max_iterations or 3), 3))
        time_budget_sec = max(60, int(row.time_budget_minutes or 30) * 60)
        provider = row.provider or "ollama"
    finally:
        db.close()

    os.environ["LLM_PROVIDER"] = provider
    t0 = time.perf_counter()

    def elapsed() -> float:
        return time.perf_counter() - t0

    def budget_exceeded() -> bool:
        return elapsed() >= time_budget_sec

    try:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        req_file = out_path / "requirements.json"
        ground_file = out_path / "groundability.json"
        agent_v0_file = out_path / "agent_v0.json"
        evals_file = out_path / "evals.json"
        results_file = out_path / "results.json"

        state = ForgeState(
            brief=brief,
            doc_folder=doc_folder,
            output_dir=output_dir,
            non_interactive=(mode != "interactive"),
        )
        call_logs: list[LLMCallLog] = []
        warnings: list[str] = []
        model = get_model_for_role("agent")

        # ── 1 & 2. Intake + Guard (skip if checkpoints exist) ──────────────
        if req_file.exists() and ground_file.exists():
            loaded_req = Requirements.model_validate_json(req_file.read_text(encoding="utf-8"))
            state = state.model_copy(
                update={"requirements": loaded_req, "groundability_path": str(ground_file)}
            )
            _update_run(run_id, status="running", current_stage="guard", progress_percent=30.0)
            _emit_event(run_id, "guard", "Resuming: loaded requirements & groundability from checkpoint.")
        else:
            if req_file.exists():
                loaded_req = Requirements.model_validate_json(req_file.read_text(encoding="utf-8"))
                state = state.model_copy(update={"requirements": loaded_req})
                _update_run(run_id, status="running", current_stage="intake", progress_percent=20.0)
                _emit_event(run_id, "intake", "Resuming: loaded requirements.json from checkpoint.")
            else:
                _update_run(run_id, status="running", current_stage="intake", progress_percent=5.0)
                _emit_event(run_id, "intake", "Starting Intake stage...")

                doc_inspection, questions = propose_intake_questions(
                    brief, Path(doc_folder), call_logs, warnings
                )

                if mode == "interactive" and questions:
                    _update_run(
                        run_id,
                        status="awaiting_answers",
                        current_stage="intake",
                        progress_percent=12.0,
                        pending_questions_json=questions,
                        total_latency_seconds=elapsed(),
                    )
                    _emit_event(
                        run_id,
                        "intake",
                        f"Waiting for user answers to {len(questions)} clarifying questions.",
                        data={"questions": questions},
                    )
                    with _state_lock:
                        ev = _answer_events.get(run_id)
                    if ev is not None:
                        ev.wait(timeout=time_budget_sec)

                    if _is_cancelled(run_id):
                        _update_run(run_id, status="cancelled", finished_at=datetime.utcnow())
                        _emit_event(run_id, "cancelled", "Run cancelled while awaiting answers.", level="warning")
                        return

                    with _state_lock:
                        user_answers = _answer_payloads.pop(run_id, [])

                    qa_answers = []
                    for idx, q in enumerate(questions):
                        ans_text = user_answers[idx].strip() if idx < len(user_answers) else ""
                        assumed = not bool(ans_text)
                        if assumed:
                            ans_text = "(skipped – default assumed)"
                        qa_answers.append({"question": q, "answer": ans_text, "assumed": assumed})

                    _update_run(run_id, status="running", pending_questions_json=None)
                else:
                    qa_answers = _self_answer(questions, brief, doc_inspection, model, call_logs, warnings)

                requirements = _extract_requirements(
                    brief, doc_inspection, qa_answers, model, call_logs, warnings
                )
                state = state.model_copy(
                    update={"requirements": requirements, "llm_call_logs": call_logs, "warnings": warnings}
                )
                req_file.write_text(requirements.model_dump_json(indent=2), encoding="utf-8")
                _emit_event(run_id, "intake", "Intake complete.")

            if _is_cancelled(run_id):
                _update_run(run_id, status="cancelled", finished_at=datetime.utcnow())
                return

            # ── 2. Guard ───────────────────────────────────────────────────
            _update_run(run_id, current_stage="guard", progress_percent=25.0, total_latency_seconds=elapsed())
            _emit_event(run_id, "guard", "Checking document groundability...")
            state = run_guard(state, skip_dense=skip_dense)
            if state.requirements is not None:
                req_file.write_text(state.requirements.model_dump_json(indent=2), encoding="utf-8")
            _emit_event(run_id, "guard", "Groundability check complete.")

            if human_checkpoint:
                _update_run(
                    run_id,
                    status="awaiting_approval",
                    current_stage="guard",
                    progress_percent=30.0,
                    total_latency_seconds=elapsed(),
                )
                _emit_event(run_id, "guard", "Awaiting human checkpoint approval of requirements.")
                with _state_lock:
                    ev = _approval_events.get(run_id)
                if ev is not None:
                    ev.wait(timeout=time_budget_sec)

                if _is_cancelled(run_id):
                    _update_run(run_id, status="cancelled", finished_at=datetime.utcnow())
                    _emit_event(run_id, "cancelled", "Run cancelled at human checkpoint.", level="warning")
                    return

                with _state_lock:
                    edited_req = _approval_payloads.pop(run_id, None)
                if edited_req:
                    new_req = Requirements.model_validate(edited_req)
                    state = state.model_copy(update={"requirements": new_req})
                    req_file.write_text(new_req.model_dump_json(indent=2), encoding="utf-8")
                    _emit_event(run_id, "guard", "Applied edited requirements from human checkpoint.")
                _update_run(run_id, status="running")

        if _is_cancelled(run_id):
            _update_run(run_id, status="cancelled", finished_at=datetime.utcnow())
            return

        # ── 3. Generator ───────────────────────────────────────────────────
        if agent_v0_file.exists():
            loaded_agent = AgentDef.model_validate_json(agent_v0_file.read_text(encoding="utf-8"))
            if loaded_agent.doc_folder != doc_folder:
                loaded_agent = loaded_agent.model_copy(update={"doc_folder": doc_folder})
                agent_v0_file.write_text(loaded_agent.model_dump_json(indent=2), encoding="utf-8")
            state = state.model_copy(update={"agent_def": loaded_agent})
            _update_run(run_id, current_stage="generator", progress_percent=40.0, total_latency_seconds=elapsed())
            _emit_event(run_id, "generator", f"Resuming: loaded agent '{loaded_agent.name}' from checkpoint.")
        else:
            _update_run(run_id, current_stage="generator", progress_percent=40.0, total_latency_seconds=elapsed())
            _emit_event(run_id, "generator", "Generating AgentDef specification...")
            state = run_generator(state)

            if state.agent_def is not None and state.agent_def.doc_folder != doc_folder:
                state = state.model_copy(
                    update={"agent_def": state.agent_def.model_copy(update={"doc_folder": doc_folder})}
                )

            if state.agent_def is not None:
                agent_v0_file.write_text(state.agent_def.model_dump_json(indent=2), encoding="utf-8")
            _emit_event(run_id, "generator", f"Generated agent '{state.agent_def.name if state.agent_def else ''}'.")

        if _is_cancelled(run_id):
            _update_run(run_id, status="cancelled", finished_at=datetime.utcnow())
            return

        # ── 4. Evalgen ─────────────────────────────────────────────────────
        if evals_file.exists():
            loaded_evals = EvalSet.model_validate_json(evals_file.read_text(encoding="utf-8"))
            state = state.model_copy(update={"eval_set": loaded_evals})
            _update_run(run_id, current_stage="evalgen", progress_percent=55.0, total_latency_seconds=elapsed())
            _emit_event(run_id, "evalgen", f"Resuming: loaded {len(loaded_evals.cases)} eval cases from checkpoint.")
        else:
            _update_run(run_id, current_stage="evalgen", progress_percent=55.0, total_latency_seconds=elapsed())
            _emit_event(run_id, "evalgen", "Generating grounded evaluation suite...")
            state = run_evalgen(state)
            n_cases = len(state.eval_set.cases) if state.eval_set else 0
            _emit_event(run_id, "evalgen", f"Generated {n_cases} validated eval cases.")

            if state.eval_set is not None:
                evals_file.write_text(state.eval_set.model_dump_json(indent=2), encoding="utf-8")

        if _is_cancelled(run_id):
            _update_run(run_id, status="cancelled", finished_at=datetime.utcnow())
            return

        # ── 5. Judge ───────────────────────────────────────────────────────
        if results_file.exists():
            raw_res = json.loads(results_file.read_text(encoding="utf-8"))
            loaded_res = [CaseResult.model_validate(r) for r in raw_res]
            state = state.model_copy(update={"results": loaded_res})
            _update_run(run_id, current_stage="judge", progress_percent=70.0, total_latency_seconds=elapsed())
            passed = sum(1 for r in loaded_res if r.verdict == "pass")
            _emit_event(
                run_id,
                "judge",
                f"Resuming: loaded {len(loaded_res)} judge results from checkpoint ({passed}/{len(loaded_res)} passed).",
            )
        else:
            _update_run(run_id, current_stage="judge", progress_percent=70.0, total_latency_seconds=elapsed())
            _emit_event(run_id, "judge", "Evaluating agent on eval suite...")
            state = run_judge(state, skip_dense=skip_dense, use_llm_judge=use_llm_judge)
            if state.results:
                results_file.write_text(
                    json.dumps([r.model_dump() for r in state.results], indent=2),
                    encoding="utf-8",
                )
                passed = sum(1 for r in state.results if r.verdict == "pass")
                _emit_event(
                    run_id,
                    "judge",
                    f"Initial evaluation pass rate: {passed}/{len(state.results)} ({passed/len(state.results):.1%})",
                )

        # ── 6. Critic loop ─────────────────────────────────────────────────
        while (
            state.iteration < max_iterations
            and not _is_cancelled(run_id)
            and not budget_exceeded()
            and _should_continue_after_judge(state) == "critic"
        ):
            next_it = state.iteration + 1
            _update_run(
                run_id,
                current_stage="critic",
                current_iteration=next_it,
                progress_percent=min(75.0 + next_it * 6.0, 92.0),
                total_latency_seconds=elapsed(),
            )
            _emit_event(run_id, "critic", f"Running Critic iteration {next_it}/{max_iterations}...")
            state = run_critic(state, skip_dense=skip_dense, use_llm_judge=use_llm_judge)
            if state.results:
                (out_path / "results.json").write_text(
                    json.dumps([r.model_dump() for r in state.results], indent=2),
                    encoding="utf-8",
                )
            if state.iteration_logs:
                last_log = state.iteration_logs[-1]
                _emit_event(
                    run_id,
                    "critic",
                    f"Iteration {last_log.iteration}: {last_log.score_before:.1%} -> {last_log.score_after:.1%}",
                    data={"patches": [p.patch_type.value for p in last_log.patches_applied]},
                )

        if budget_exceeded():
            _emit_event(run_id, "critic", "Time budget reached; proceeding to report.", level="warning")

        if _is_cancelled(run_id):
            _update_run(run_id, status="cancelled", finished_at=datetime.utcnow())
            _emit_event(run_id, "cancelled", "Run cancelled before report.", level="warning")
            return

        # ── 7. Report ──────────────────────────────────────────────────────
        _update_run(run_id, current_stage="report", progress_percent=95.0, total_latency_seconds=elapsed())
        _emit_event(run_id, "report", "Writing honest scorecard and report...")
        state = run_report(state)
        if state.agent_def is not None:
            (out_path / "agent.json").write_text(
                state.agent_def.model_dump_json(indent=2), encoding="utf-8"
            )

        total_tokens = sum(
            log.prompt_tokens + log.completion_tokens for log in state.llm_call_logs
        )
        pass_rate = state.scorecard.final_pass_rate if state.scorecard else 0.0
        judge_ok = state.scorecard.judge_reliable if state.scorecard else True

        _update_run(
            run_id,
            status="done",
            current_stage="done",
            progress_percent=100.0,
            final_pass_rate=pass_rate,
            judge_reliable=judge_ok,
            total_tokens=total_tokens,
            total_latency_seconds=elapsed(),
            finished_at=datetime.utcnow(),
        )
        _emit_event(run_id, "done", f"Completed with final pass rate {pass_rate:.1%}.")

    except Exception as exc:
        logger.exception("Run %d failed: %s", run_id, exc)
        _update_run(
            run_id,
            status="failed",
            current_stage="failed",
            error_message=str(exc),
            total_latency_seconds=elapsed(),
            finished_at=datetime.utcnow(),
        )
        _emit_event(run_id, "failed", f"Run failed: {exc}", level="error")
