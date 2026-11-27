"""tests/test_evalgen_judge_critic.py – tests for evalgen, judge, selftest, critic, and report."""

from __future__ import annotations

from forgeai.critic import (
    MAX_ITERATIONS,
    build_patch_for_class,
    classify_failure_deterministic,
)
from forgeai.evalgen import validate_eval_case
from forgeai.generator import apply_patch_to_agent
from forgeai.judge import evaluate_case_deterministic
from forgeai.judge_selftest import run_judge_selftest
from forgeai.report import render_report_markdown
from forgeai.runner_core import AgentResponse
from forgeai.schemas import (
    AgentDef,
    CaseResult,
    EvalCase,
    EvalCategory,
    FailureClass,
    ForgeState,
    OutputContract,
    PatchType,
    RetrievalConfig,
    Scorecard,
)

# ─── Evalgen validation ───────────────────────────────────────────────────────


def test_evalgen_drops_paraphrased_quote() -> None:
    docs = {"leave.txt": "Employees receive 30 days of paid annual leave per year."}
    case = EvalCase(
        id="ans_1",
        category=EvalCategory.ANSWERABLE,
        question="How much annual leave do employees get?",
        expected_facts=["30 days"],
        source_docs=["leave.txt"],
        source_quote="Workers get thirty days off every year",  # NOT verbatim
        should_refuse=False,
    )
    ok, reason = validate_eval_case(case, docs, set())
    assert ok is False
    assert "not found verbatim" in reason


def test_evalgen_accepts_verbatim_quote() -> None:
    docs = {"leave.txt": "Employees receive 30 days of paid annual leave per year."}
    case = EvalCase(
        id="ans_1",
        category=EvalCategory.ANSWERABLE,
        question="How much annual leave do employees get?",
        expected_facts=["30 days", "paid annual leave"],
        source_docs=["leave.txt"],
        source_quote="30 days of paid annual leave per year",
        should_refuse=False,
    )
    ok, _ = validate_eval_case(case, docs, set())
    assert ok is True


def test_evalgen_rejects_duplicate_question() -> None:
    docs = {"leave.txt": "Employees receive 30 days of paid annual leave."}
    case = EvalCase(
        id="ans_2",
        category=EvalCategory.ANSWERABLE,
        question="How much annual leave?",
        expected_facts=["30 days"],
        source_docs=["leave.txt"],
        source_quote="30 days of paid annual leave",
        should_refuse=False,
    )
    ok, reason = validate_eval_case(case, docs, {"how much annual leave?"})
    assert ok is False
    assert "Duplicate" in reason


# ─── Judge deterministic checks ───────────────────────────────────────────────


def test_judge_deterministic_pass() -> None:
    agent = AgentDef(name="HRBot", system_prompt="...", output_contract=OutputContract())
    case = EvalCase(
        id="a1",
        category=EvalCategory.ANSWERABLE,
        question="How many leave days?",
        expected_facts=["30 days", "annual leave"],
        source_docs=["leave.txt"],
        source_quote="30 days of annual leave",
        should_refuse=False,
    )
    resp = AgentResponse(
        question=case.question,
        answer="According to leave.txt, employees receive 30 days of annual leave.",
        retrieved_chunks=["Employees receive 30 days of annual leave."],
        retrieved_sources=["leave.txt"],
    )
    res, checks = evaluate_case_deterministic(case, resp, agent)
    assert res is not None
    assert res.verdict == "pass"
    assert "fact_match" in checks


def test_judge_deterministic_wrong_refusal() -> None:
    agent = AgentDef(name="HRBot", system_prompt="...", output_contract=OutputContract())
    case = EvalCase(
        id="a1",
        category=EvalCategory.ANSWERABLE,
        question="How many leave days?",
        expected_facts=["30 days"],
        source_docs=["leave.txt"],
        source_quote="30 days",
        should_refuse=False,
    )
    resp = AgentResponse(
        question=case.question,
        answer=agent.output_contract.refusal_phrase,
        retrieved_chunks=["30 days"],
        retrieved_sources=["leave.txt"],
    )
    res, _ = evaluate_case_deterministic(case, resp, agent)
    assert res is not None
    assert res.verdict == "fail"
    assert res.refused_correctly is False


# ─── Judge self-test ──────────────────────────────────────────────────────────


def test_judge_selftest_passes() -> None:
    report = run_judge_selftest(use_llm_judge=False)
    assert report.passed is True, f"Self-test failed: {report.details}"
    assert report.liar_pass_rate <= 0.25
    assert report.always_refuse_pass_rate <= 0.5
    assert report.answer_key_pass_rate >= 0.9


# ─── Critic classification & patching ─────────────────────────────────────────


def test_critic_classifies_all_four_failure_types() -> None:
    case = EvalCase(
        id="c1",
        category=EvalCategory.ANSWERABLE,
        question="Q?",
        expected_facts=["30 days", "annual leave"],
        source_docs=["leave.txt"],
        source_quote="30 days of annual leave",
        should_refuse=False,
    )

    # 1. wrong_refusal
    r_refusal = CaseResult(
        case_id="c1", verdict="fail", grounded=True, correct=False, refused_correctly=False
    )
    assert classify_failure_deterministic(r_refusal, case) == FailureClass.WRONG_REFUSAL

    # 2. hallucination
    r_halluc = CaseResult(
        case_id="c1", verdict="fail", grounded=False, correct=False, refused_correctly=True
    )
    assert classify_failure_deterministic(r_halluc, case) == FailureClass.HALLUCINATION

    # 3. retrieval_miss (facts NOT in chunks)
    r_miss = CaseResult(
        case_id="c1",
        verdict="fail",
        grounded=True,
        correct=False,
        refused_correctly=True,
        retrieved_chunks=["Unrelated parking policy text."],
    )
    assert classify_failure_deterministic(r_miss, case) == FailureClass.RETRIEVAL_MISS

    # 4. prompt_defect (facts ARE in chunks, but answer failed)
    r_prompt = CaseResult(
        case_id="c1",
        verdict="fail",
        grounded=True,
        correct=False,
        refused_correctly=True,
        retrieved_chunks=["Employees get 30 days of annual leave."],
    )
    assert classify_failure_deterministic(r_prompt, case) == FailureClass.PROMPT_DEFECT


def test_critic_patches_map_and_apply_cleanly() -> None:
    agent = AgentDef(
        name="Bot",
        system_prompt="Base prompt.",
        retrieval=RetrievalConfig(top_k=4),
    )

    p_ret = build_patch_for_class(FailureClass.RETRIEVAL_MISS, ["c1"], agent)
    assert p_ret.patch_type == PatchType.ADJUST_RETRIEVAL
    agent2 = apply_patch_to_agent(agent, p_ret)
    assert agent2.retrieval.top_k == 6
    assert agent2.version == 2

    p_hall = build_patch_for_class(FailureClass.HALLUCINATION, ["c2"], agent2)
    assert p_hall.patch_type == PatchType.TIGHTEN_CITATION
    agent3 = apply_patch_to_agent(agent2, p_hall)
    assert "Quote-first" in agent3.system_prompt
    assert agent3.version == 3


def test_max_iterations_is_3() -> None:
    assert MAX_ITERATIONS == 3


def test_report_flags_unreliable_judge() -> None:
    state = ForgeState(agent_def=AgentDef(name="Bot", system_prompt="..."))
    sc = Scorecard(
        agent_name="Bot",
        judge_reliable=False,
        judge_selftest_passed=False,
        final_pass_rate=0.8,
    )
    # Minimal iterations list so render_report_markdown doesn't fail
    from forgeai.report import build_scorecard
    sc = build_scorecard(state, selftest_passed=False)
    md = render_report_markdown(state, sc, ["Liar agent scored too high"])
    assert "JUDGE UNRELIABLE" in md
