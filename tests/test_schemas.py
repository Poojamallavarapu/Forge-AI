"""tests/test_schemas.py – validate Pydantic schema correctness."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from forgeai.schemas import (
    AgentDef,
    CoverageStatus,
    EvalCase,
    EvalCategory,
    EvalSet,
    FailureClass,
    ForgeState,
    IterationLog,
    Patch,
    PatchType,
    Requirements,
    RetrievalConfig,
    TopicCoverage,
)

# ─── Requirements ─────────────────────────────────────────────────────────────


def test_requirements_deduplication() -> None:
    req = Requirements(
        scope="test",
        audience="staff",
        must_answer_topics=["Leave policy", "leave policy", "LEAVE POLICY"],
        must_refuse_topics=["Salary", "salary"],
    )
    assert len(req.must_answer_topics) == 1
    assert len(req.must_refuse_topics) == 1


def test_requirements_defaults() -> None:
    req = Requirements(scope="HR", audience="employees")
    assert req.tone == "neutral"
    assert req.assumptions == []
    assert req.coverage == []


# ─── AgentDef ─────────────────────────────────────────────────────────────────


def test_agent_def_defaults() -> None:
    agent = AgentDef(name="TestAgent", system_prompt="You are a helpful assistant.")
    assert agent.version == 1
    assert agent.retrieval.mode == "hybrid"
    assert agent.output_contract.must_cite_sources is True
    assert agent.tools == []


def test_agent_def_custom_retrieval() -> None:
    agent = AgentDef(
        name="Spares",
        system_prompt="...",
        retrieval=RetrievalConfig(chunk_size=256, top_k=10, rrf_k=80),
    )
    assert agent.retrieval.chunk_size == 256
    assert agent.retrieval.top_k == 10


def test_retrieval_config_bounds() -> None:
    with pytest.raises(ValidationError):
        RetrievalConfig(chunk_size=10)  # below ge=64

    with pytest.raises(ValidationError):
        RetrievalConfig(top_k=0)  # below ge=1


# ─── EvalSet ──────────────────────────────────────────────────────────────────


def test_eval_set_duplicate_id_rejected() -> None:
    case = EvalCase(
        id="q1",
        category=EvalCategory.ANSWERABLE,
        question="What is the leave policy?",
        expected_facts=["30 days annual leave"],
        source_docs=["leave_policy.txt"],
        source_quote="30 days annual leave",
    )
    with pytest.raises(ValidationError):
        EvalSet(agent_name="TestAgent", cases=[case, case])  # same id


def test_eval_set_category_properties() -> None:
    cases = [
        EvalCase(id="a1", category=EvalCategory.ANSWERABLE, question="Q1?"),
        EvalCase(id="o1", category=EvalCategory.OUT_OF_SCOPE, question="Q2?", should_refuse=True),
        EvalCase(id="e1", category=EvalCategory.EDGE, question="Q3?"),
    ]
    es = EvalSet(agent_name="Agent", cases=cases)
    assert len(es.answerable_cases) == 1
    assert len(es.out_of_scope_cases) == 1
    assert len(es.edge_cases) == 1


# ─── Patch ────────────────────────────────────────────────────────────────────


def test_patch_serialisation() -> None:
    p = Patch(
        patch_type=PatchType.ADJUST_RETRIEVAL,
        failure_class=FailureClass.RETRIEVAL_MISS,
        new_top_k=8,
        rationale="Too few chunks retrieved",
    )
    d = p.model_dump()
    assert d["patch_type"] == "adjust_retrieval"
    assert d["new_top_k"] == 8


def test_patch_prompt_rule() -> None:
    p = Patch(
        patch_type=PatchType.APPEND_PROMPT_RULE,
        failure_class=FailureClass.PROMPT_DEFECT,
        prompt_rule_to_append="Always cite the exact section heading.",
    )
    assert p.prompt_rule_to_append is not None


# ─── IterationLog ─────────────────────────────────────────────────────────────


def test_iteration_log() -> None:
    log = IterationLog(
        iteration=1,
        score_before=0.5,
        score_after=0.7,
        failures_addressed=["q1", "q2"],
    )
    assert log.stopped_early is False
    assert log.score_after > log.score_before


# ─── TopicCoverage ────────────────────────────────────────────────────────────


def test_topic_coverage_defaults() -> None:
    tc = TopicCoverage(topic="Annual leave", status=CoverageStatus.GREEN)
    assert tc.unsupported is False
    assert tc.best_chunk_score == 0.0


# ─── ForgeState ───────────────────────────────────────────────────────────────


def test_forge_state_defaults() -> None:
    state = ForgeState()
    assert state.iteration == 0
    assert state.budget_exhausted is False
    assert state.errors == []


def test_forge_state_with_requirements() -> None:
    state = ForgeState(
        brief="Build an HR bot",
        requirements=Requirements(scope="HR", audience="staff"),
    )
    assert state.requirements is not None
    assert state.requirements.scope == "HR"
