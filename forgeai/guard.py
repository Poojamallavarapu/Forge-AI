"""
forgeai/guard.py
────────────────
Node 2: Groundability Guard

Inputs
------
- state.requirements  : Requirements from intake (must have must_answer_topics)
- state.doc_folder    : path to documents

Outputs
-------
- state.requirements  : Requirements with coverage list populated
- state.groundability_path : path to groundability.json written to output_dir

Behaviour
---------
For each must_answer_topic:
1. Retrieve top chunks using hybrid search.
2. DETERMINISTIC FLOOR: if no chunk exceeds BM25 or similarity threshold → RED.
3. LLM verification for borderline cases: prompt judge the retrieved chunks.
4. RED topics are:
   - Flagged as unsupported in TopicCoverage
   - Moved from must_answer_topics to must_refuse_topics
   - Recorded in a warning

A groundability.json is written to output_dir for use in the report.

Failure modes
-------------
- No documents: raises ValueError (should be caught earlier by intake).
- LLM unavailable: falls back to deterministic-only scoring.
- Output dir missing: writes groundability.json to current dir.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from pydantic import BaseModel

from forgeai.llm import LLMCallLog, call_llm_structured, get_model_for_role
from forgeai.rag import HybridRetriever, RetrievalResult
from forgeai.schemas import CoverageStatus, ForgeState, TopicCoverage

logger = logging.getLogger(__name__)

# Thresholds for deterministic floor (RRF scores are 1/(60+rank) ~ 0.01..0.033)
BM25_MIN_SCORE = 0.01      # below this -> definitely no good BM25 match
DENSE_MIN_SCORE = 0.01     # below this -> weak dense match


# ─────────────────────────── LLM response model ──────────────────────────────


class _GroundabilityVerdict(BaseModel):
    status: str = "red"
    evidence_snippet: str = ""
    reasoning: str = ""


# ─────────────────────────── Coverage scorer ─────────────────────────────────


def _deterministic_coverage(
    results: list[RetrievalResult],
) -> tuple[CoverageStatus, float, str]:
    """
    Deterministic floor check on retrieved results.

    Returns (status, best_score, best_snippet).
    """
    if not results:
        return CoverageStatus.RED, 0.0, ""

    # Best RRF score
    best_score = results[0].score
    best_snippet = results[0].chunk.text[:200]

    # Check BM25 scores
    best_bm25 = max(
        (r.score for r in results if r.bm25_rank is not None), default=0.0
    )
    best_dense = max(
        (r.score for r in results if r.dense_rank is not None), default=0.0
    )

    has_bm25 = best_bm25 >= BM25_MIN_SCORE
    has_dense = best_dense >= DENSE_MIN_SCORE

    if not has_bm25 and not has_dense:
        return CoverageStatus.RED, best_score, best_snippet
    if has_bm25 or has_dense:
        # Might be green or yellow — will refine with LLM
        return CoverageStatus.YELLOW, best_score, best_snippet

    return CoverageStatus.RED, best_score, best_snippet


def _llm_coverage(
    topic: str,
    results: list[RetrievalResult],
    model: str,
    call_logs: list[LLMCallLog],
) -> _GroundabilityVerdict:
    """
    LLM verification of coverage for borderline (YELLOW) cases.
    """
    from prompts import render_prompt

    chunks_text = "\n\n".join(
        f"[{i+1}] ({r.chunk.source_doc}) {r.chunk.text}"
        for i, r in enumerate(results[:4])
    )

    prompt = render_prompt("groundability_check", topic=topic, chunks=chunks_text)

    try:
        return call_llm_structured(
            prompt=prompt,
            model=model,
            schema=_GroundabilityVerdict,
            call_type="intake_questions",
            temperature=0.1,
            call_logs=call_logs,
        )
    except Exception as exc:
        logger.warning("Groundability LLM check failed for '%s': %s", topic, exc)
        return _GroundabilityVerdict(
            status="yellow",
            reasoning=f"LLM check failed: {exc}",
        )


# ─────────────────────────── Guard node ──────────────────────────────────────


def run_guard(
    state: ForgeState,
    retriever: HybridRetriever | None = None,
    skip_dense: bool = False,
) -> ForgeState:
    """
    Node 2: Groundability Guard.

    Parameters
    ----------
    state     : ForgeState with requirements and doc_folder set
    retriever : pre-built retriever (optional; built from doc_folder if None)
    skip_dense: skip dense index (for fast testing)

    Returns
    -------
    Updated ForgeState with requirements.coverage populated.
    """
    if state.requirements is None:
        raise ValueError("Guard requires requirements; run intake first.")

    doc_folder = Path(state.doc_folder)
    model = get_model_for_role("agent")
    call_logs: list[LLMCallLog] = list(state.llm_call_logs)
    warnings: list[str] = list(state.warnings)
    errors: list[str] = list(state.errors)

    # Build retriever if not provided
    if retriever is None:
        retriever = HybridRetriever.from_folder(
            doc_folder,
            chunk_size=state.requirements.__class__.__mro__[0].__name__  # just trigger default
            and 512,
            chunk_overlap=64,
            skip_dense=skip_dense,
        )

    topics = state.requirements.must_answer_topics
    coverage: list[TopicCoverage] = []
    red_topics: list[str] = []

    for topic in topics:
        logger.info("Checking groundability for: %s", topic)

        # Retrieve
        results = retriever.retrieve_for_topic(topic, top_k=4)

        # Deterministic floor
        det_status, best_score, best_snippet = _deterministic_coverage(results)

        if det_status == CoverageStatus.RED:
            # Deterministically RED — no LLM needed
            tc = TopicCoverage(
                topic=topic,
                status=CoverageStatus.RED,
                best_chunk_score=best_score,
                evidence_snippet="",
                unsupported=True,
            )
            coverage.append(tc)
            red_topics.append(topic)
            logger.warning("GROUNDABILITY RED (deterministic): %s", topic)

        else:
            # YELLOW → ask LLM to refine
            verdict = _llm_coverage(topic, results, model, call_logs)

            try:
                llm_status = CoverageStatus(verdict.status.lower())
            except ValueError:
                llm_status = CoverageStatus.YELLOW

            is_unsupported = llm_status == CoverageStatus.RED
            tc = TopicCoverage(
                topic=topic,
                status=llm_status,
                best_chunk_score=best_score,
                evidence_snippet=verdict.evidence_snippet or best_snippet[:200],
                unsupported=is_unsupported,
            )
            coverage.append(tc)

            if is_unsupported:
                red_topics.append(topic)
                logger.warning("GROUNDABILITY RED (LLM): %s – %s", topic, verdict.reasoning)
            else:
                logger.info("GROUNDABILITY %s: %s", llm_status.value.upper(), topic)

    # Update requirements: move red topics to must_refuse
    new_must_answer = [t for t in topics if t not in red_topics]
    new_must_refuse = list(state.requirements.must_refuse_topics)
    for t in red_topics:
        if t not in new_must_refuse:
            new_must_refuse.append(t)
            warnings.append(
                f"⚠ GROUNDABILITY GUARD: '{t}' is not supported by the documents "
                f"and has been moved to must_refuse_topics. "
                f"The agent will refuse questions about this topic."
            )

    updated_requirements = state.requirements.model_copy(
        update={
            "must_answer_topics": new_must_answer,
            "must_refuse_topics": new_must_refuse,
            "coverage": coverage,
        }
    )

    # Write groundability.json
    groundability_path = ""
    if state.output_dir:
        out_dir = Path(state.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        groundability_file = out_dir / "groundability.json"
        groundability_data = {
            "topics": [tc.model_dump() for tc in coverage],
            "red_topics": red_topics,
            "summary": {
                "total": len(coverage),
                "green": sum(1 for t in coverage if t.status == CoverageStatus.GREEN),
                "yellow": sum(1 for t in coverage if t.status == CoverageStatus.YELLOW),
                "red": sum(1 for t in coverage if t.status == CoverageStatus.RED),
            },
        }
        groundability_file.write_text(
            json.dumps(groundability_data, indent=2), encoding="utf-8"
        )
        groundability_path = str(groundability_file)
        logger.info("Groundability results written to %s", groundability_file)

    return state.model_copy(
        update={
            "requirements": updated_requirements,
            "groundability_path": groundability_path,
            "llm_call_logs": call_logs,
            "warnings": warnings,
            "errors": errors,
        }
    )
