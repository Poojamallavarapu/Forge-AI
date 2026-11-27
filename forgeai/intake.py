"""
forgeai/intake.py
─────────────────
Node 1: Intake Interviewer

Inputs
------
- state.brief       : user's one-paragraph brief
- state.doc_folder  : path to the document folder

Outputs
-------
- state.requirements : validated Requirements object
- state.warnings     : any assumptions flagged (non-interactive mode)

Behaviour
---------
1. Inspect the document folder (file names, sizes, content samples).
2. LLM proposes AT MOST 5 clarifying questions about genuinely ambiguous things.
   The 5-question cap is enforced by code (truncation), not just the prompt.
3. CLI collects answers (interactive) OR LLM self-answers with "assumed" flags
   (--non-interactive mode).
4. LLM extracts structured Requirements from brief + Q&A.

Failure modes
-------------
- doc_folder missing or empty: raises ValueError.
- LLM produces > 5 questions: truncated to 5 (logged as warning).
- LLM produces malformed JSON: repaired and retried up to max_json_repair times.
- Brief too short: returns minimal Requirements with assumption flags.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from forgeai.llm import LLMCallLog, call_llm_structured, get_model_for_role
from forgeai.rag import inspect_folder
from forgeai.schemas import ForgeState, Requirements

logger = logging.getLogger(__name__)

MAX_QUESTIONS = 5  # Hard cap enforced by code


# ─────────────────────────── Helper models for LLM responses ─────────────────


class _QuestionList(BaseModel):
    questions: list[str] = Field(default_factory=list)


class _SelfAnswerItem(BaseModel):
    question: str
    answer: str
    assumed: bool = True


class _SelfAnswerList(BaseModel):
    answers: list[_SelfAnswerItem] = Field(default_factory=list)


# ─────────────────────────── Intake node ─────────────────────────────────────


def propose_intake_questions(
    brief: str,
    doc_folder: Path,
    call_logs: list[LLMCallLog],
    warnings: list[str],
) -> tuple[str, list[str]]:
    """
    Inspect `doc_folder` and propose up to MAX_QUESTIONS (5) clarifying questions.
    Returns (doc_inspection, questions).
    """
    from prompts import load_prompt

    model = get_model_for_role("agent")
    doc_inspection = inspect_folder(doc_folder)
    logger.info("Doc inspection:\n%s", doc_inspection)

    questions_prompt = (
        load_prompt("intake_questions")
        + f"\n\nBRIEF:\n{brief}\n\nDOC_INSPECTION:\n{doc_inspection}"
    )

    try:
        q_response = call_llm_structured(
            prompt=questions_prompt,
            model=model,
            schema=_QuestionList,
            call_type="intake_questions",
            temperature=0.2,
            call_logs=call_logs,
        )
        questions = q_response.questions
    except Exception as exc:
        logger.warning("Question generation failed: %s. Proceeding with no questions.", exc)
        questions = []

    if len(questions) > MAX_QUESTIONS:
        logger.warning(
            "LLM proposed %d questions; truncating to %d.", len(questions), MAX_QUESTIONS
        )
        warnings.append(
            f"LLM proposed {len(questions)} clarifying questions; truncated to {MAX_QUESTIONS}."
        )
        questions = questions[:MAX_QUESTIONS]

    return doc_inspection, questions


def run_intake(state: ForgeState) -> ForgeState:
    """
    Node 1: Intake Interviewer.

    Parameters
    ----------
    state : ForgeState with brief and doc_folder set

    Returns
    -------
    Updated ForgeState with requirements set.
    """
    brief = state.brief.strip()
    if not brief:
        raise ValueError("Brief is empty. Provide --brief text.")

    doc_folder = Path(state.doc_folder)
    if not doc_folder.exists():
        raise ValueError(f"Document folder does not exist: {doc_folder}")

    model = get_model_for_role("agent")
    call_logs: list[LLMCallLog] = list(state.llm_call_logs)
    warnings: list[str] = list(state.warnings)

    # 1 & 2. Inspect folder and propose questions
    doc_inspection, questions = propose_intake_questions(
        brief, doc_folder, call_logs, warnings
    )

    # 3. Collect answers
    qa_answers: list[dict[str, Any]] = []

    if state.non_interactive:
        qa_answers = _self_answer(questions, brief, doc_inspection, model, call_logs, warnings)
    else:
        qa_answers = _interactive_qa(questions)

    # 4. Extract structured requirements
    requirements = _extract_requirements(
        brief, doc_inspection, qa_answers, model, call_logs, warnings
    )

    return state.model_copy(
        update={
            "requirements": requirements,
            "llm_call_logs": call_logs,
            "warnings": warnings,
        }
    )


# ─────────────────────────── Self-answer (non-interactive) ───────────────────


def _self_answer(
    questions: list[str],
    brief: str,
    doc_inspection: str,
    model: str,
    call_logs: list[LLMCallLog],
    warnings: list[str],
) -> list[dict[str, Any]]:
    """LLM self-answers clarifying questions with sensible defaults."""
    from prompts import render_prompt

    if not questions:
        return []

    prompt = render_prompt(
        "intake_self_answer",
        brief=brief,
        doc_inspection=doc_inspection,
        questions="\n".join(f"- {q}" for q in questions),
    )

    try:
        response = call_llm_structured(
            prompt=prompt,
            model=model,
            schema=_SelfAnswerList,
            call_type="intake_questions",
            temperature=0.1,
            call_logs=call_logs,
        )
        answers = response.answers
    except Exception as exc:
        logger.warning("Self-answer failed: %s. Using empty answers.", exc)
        answers = [
            _SelfAnswerItem(question=q, answer="(assumed default; no answer available)", assumed=True)
            for q in questions
        ]

    for ans in answers:
        warnings.append(f"Assumed: {ans.question} → {ans.answer}")

    return [{"question": a.question, "answer": a.answer, "assumed": a.assumed} for a in answers]


# ─────────────────────────── Interactive Q&A ─────────────────────────────────


def _interactive_qa(questions: list[str]) -> list[dict[str, Any]]:
    """Display questions to user and collect answers interactively."""
    if not questions:
        return []

    print("\n" + "=" * 60)
    print("ForgeAI has a few clarifying questions about your brief.")
    print("Press Enter to skip a question (a default will be assumed).")
    print("=" * 60 + "\n")

    answers: list[dict[str, Any]] = []
    for i, q in enumerate(questions, 1):
        print(f"Q{i}: {q}")
        try:
            answer = input("Answer: ").strip()
        except (EOFError, KeyboardInterrupt):
            answer = ""

        assumed = not bool(answer)
        if assumed:
            answer = "(skipped – default assumed)"
            print(f"  → Assuming default for: {q}")

        answers.append({"question": q, "answer": answer, "assumed": assumed})
        print()

    return answers


# ─────────────────────────── Requirements extractor ──────────────────────────


def _extract_requirements(
    brief: str,
    doc_inspection: str,
    qa_answers: list[dict[str, Any]],
    model: str,
    call_logs: list[LLMCallLog],
    warnings: list[str],
) -> Requirements:
    """Extract structured Requirements from the brief + Q&A."""
    from prompts import render_prompt

    qa_text = "\n".join(
        f"Q: {item['question']}\nA: {item['answer']}" for item in qa_answers
    ) if qa_answers else "(No Q&A – proceeding from brief only)"

    prompt = render_prompt(
        "intake_extract",
        brief=brief,
        doc_inspection=doc_inspection,
        qa_answers=qa_text,
    )

    try:
        raw = call_llm_structured(
            prompt=prompt,
            model=model,
            schema=Requirements,
            call_type="intake_questions",
            temperature=0.1,
            call_logs=call_logs,
        )
        # Merge in assumed flags from Q&A
        assumed_notes = [
            f"Assumed: {item['question']} → {item['answer']}"
            for item in qa_answers
            if item.get("assumed")
        ]
        # Avoid duplicates with existing assumptions
        existing = set(raw.assumptions)
        for note in assumed_notes:
            if note not in existing:
                raw.assumptions.append(note)
        return raw

    except Exception as exc:
        logger.warning("Requirements extraction failed: %s. Building minimal fallback.", exc)
        warnings.append(f"Requirements extraction failed: {exc}; using minimal fallback.")
        return Requirements(
            scope=brief[:200],
            audience="general users",
            tone="neutral",
            must_answer_topics=[],
            must_refuse_topics=[],
            assumptions=[f"Full extraction failed: {exc}"],
        )
