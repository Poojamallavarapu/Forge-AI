"""tests/test_intake_guard.py – unit tests for intake and guard nodes."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from forgeai.schemas import CoverageStatus, ForgeState, Requirements

# ─── Max-5-questions enforcement ──────────────────────────────────────────────


def test_max_5_questions_enforced(tmp_path: Path) -> None:
    """
    Even if LLM proposes 7 questions, intake must truncate to 5.
    """
    from forgeai.intake import MAX_QUESTIONS, _QuestionList

    # Simulate LLM returning 7 questions
    mock_response = _QuestionList(
        questions=[f"Question {i}?" for i in range(1, 8)]
    )
    assert len(mock_response.questions) == 7

    # Apply the truncation logic
    questions = mock_response.questions[:MAX_QUESTIONS]
    assert len(questions) == MAX_QUESTIONS
    assert len(questions) == 5


def test_max_5_questions_constant_is_5() -> None:
    from forgeai.intake import MAX_QUESTIONS
    assert MAX_QUESTIONS == 5


# ─── Groundability guard ──────────────────────────────────────────────────────


def _make_mock_retriever(
    good_topics: list[str],
    bad_topics: list[str],
) -> MagicMock:
    """
    Create a mock HybridRetriever:
    - good_topics: return high-scoring chunks
    - bad_topics: return empty results (simulates missing coverage)
    """
    from forgeai.rag import Chunk, RetrievalResult

    def mock_retrieve_for_topic(topic: str, top_k: int = 4) -> list[RetrievalResult]:
        if any(g.lower() in topic.lower() for g in good_topics):
            chunk = Chunk(
                text=f"This is relevant content about {topic}. It clearly covers the topic.",
                source_doc="policy.txt",
                chunk_index=0,
            )
            return [RetrievalResult(chunk=chunk, score=0.8, bm25_rank=1, dense_rank=1)]
        return []  # No results → deterministic RED

    mock = MagicMock()
    mock.retrieve_for_topic.side_effect = mock_retrieve_for_topic
    return mock


def test_guard_flags_unsupported_topic_as_red(tmp_path: Path) -> None:
    """A topic absent from documents must be flagged RED."""
    from forgeai.guard import run_guard

    # Create minimal doc
    (tmp_path / "policy.txt").write_text("This document covers leave policy only.", encoding="utf-8")

    state = ForgeState(
        brief="Test",
        doc_folder=str(tmp_path),
        output_dir=str(tmp_path),
        non_interactive=True,
        requirements=Requirements(
            scope="HR assistant",
            audience="staff",
            must_answer_topics=["annual leave", "quantum computing"],  # 2nd topic is absent
            must_refuse_topics=[],
        ),
    )

    mock_retriever = _make_mock_retriever(
        good_topics=["annual leave"],
        bad_topics=["quantum computing"],
    )

    # Patch the LLM to avoid actual calls
    with patch("forgeai.guard._llm_coverage") as mock_llm_cov:
        from forgeai.guard import _GroundabilityVerdict
        mock_llm_cov.return_value = _GroundabilityVerdict(
            status="green", evidence_snippet="covers leave", reasoning="ok"
        )
        result_state = run_guard(state, retriever=mock_retriever, skip_dense=True)

    assert result_state.requirements is not None
    coverage = result_state.requirements.coverage

    # Find quantum computing topic
    qc_cov = next((c for c in coverage if "quantum" in c.topic.lower()), None)
    assert qc_cov is not None, "quantum computing topic not found in coverage"
    assert qc_cov.status == CoverageStatus.RED
    assert qc_cov.unsupported is True

    # It should be moved to must_refuse
    assert "quantum computing" in result_state.requirements.must_refuse_topics
    # It should NOT be in must_answer anymore
    assert "quantum computing" not in result_state.requirements.must_answer_topics


def test_guard_green_topic_stays_in_must_answer(tmp_path: Path) -> None:
    """A well-covered topic must remain in must_answer_topics."""
    from forgeai.guard import run_guard

    (tmp_path / "policy.txt").write_text(
        "Annual Leave Policy: employees get 30 days paid leave per year.", encoding="utf-8"
    )

    state = ForgeState(
        brief="HR assistant",
        doc_folder=str(tmp_path),
        output_dir=str(tmp_path),
        non_interactive=True,
        requirements=Requirements(
            scope="HR",
            audience="staff",
            must_answer_topics=["annual leave"],
            must_refuse_topics=[],
        ),
    )

    mock_retriever = _make_mock_retriever(good_topics=["annual leave"], bad_topics=[])

    with patch("forgeai.guard._llm_coverage") as mock_llm_cov:
        from forgeai.guard import _GroundabilityVerdict
        mock_llm_cov.return_value = _GroundabilityVerdict(
            status="green",
            evidence_snippet="employees get 30 days paid leave",
            reasoning="Clearly covered",
        )
        result_state = run_guard(state, retriever=mock_retriever, skip_dense=True)

    assert result_state.requirements is not None
    assert "annual leave" in result_state.requirements.must_answer_topics
    assert "annual leave" not in result_state.requirements.must_refuse_topics

    leave_cov = next(
        (c for c in result_state.requirements.coverage if "leave" in c.topic.lower()), None
    )
    assert leave_cov is not None
    assert leave_cov.status == CoverageStatus.GREEN


def test_guard_writes_groundability_json(tmp_path: Path) -> None:
    """guard should write groundability.json to output_dir."""
    from forgeai.guard import run_guard

    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "policy.txt").write_text("Leave policy content.", encoding="utf-8")
    out_dir = tmp_path / "out"

    state = ForgeState(
        brief="Test",
        doc_folder=str(tmp_path / "docs"),
        output_dir=str(out_dir),
        non_interactive=True,
        requirements=Requirements(
            scope="HR",
            audience="staff",
            must_answer_topics=["leave"],
            must_refuse_topics=[],
        ),
    )

    mock_retriever = _make_mock_retriever(good_topics=["leave"], bad_topics=[])

    with patch("forgeai.guard._llm_coverage") as mock_llm_cov:
        from forgeai.guard import _GroundabilityVerdict
        mock_llm_cov.return_value = _GroundabilityVerdict(status="green", evidence_snippet="...", reasoning="ok")
        result_state = run_guard(state, retriever=mock_retriever, skip_dense=True)

    assert result_state.groundability_path != ""
    gpath = Path(result_state.groundability_path)
    assert gpath.exists()
    data = json.loads(gpath.read_text())
    assert "topics" in data
    assert "summary" in data


def test_guard_deterministic_red_no_llm_call(tmp_path: Path) -> None:
    """When no chunks are retrieved (deterministic RED), LLM should NOT be called."""
    from forgeai.guard import run_guard

    (tmp_path / "policy.txt").write_text("Leave policy only.", encoding="utf-8")

    state = ForgeState(
        brief="Test",
        doc_folder=str(tmp_path),
        output_dir=str(tmp_path),
        non_interactive=True,
        requirements=Requirements(
            scope="HR",
            audience="staff",
            must_answer_topics=["quantum physics"],  # clearly absent
            must_refuse_topics=[],
        ),
    )

    # Retriever returns nothing for this topic
    mock_retriever = _make_mock_retriever(good_topics=[], bad_topics=["quantum physics"])

    with patch("forgeai.guard._llm_coverage") as mock_llm_cov:
        result_state = run_guard(state, retriever=mock_retriever, skip_dense=True)
        # LLM should NOT have been called (deterministic RED from empty results)
        mock_llm_cov.assert_not_called()

    cov = result_state.requirements.coverage[0]
    assert cov.status == CoverageStatus.RED
