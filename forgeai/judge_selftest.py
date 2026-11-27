"""
forgeai/judge_selftest.py
────────────────────────
Judge self-test: runs the judge against three fake agents and asserts
it behaves as expected:
  1. Liar agent         -> must score low on grounded/correct
  2. Always-refuse agent-> must be caught as wrong refusals on answerable cases
  3. Answer-key agent   -> must score high on grounded/correct

If the self-test fails, the report must print "JUDGE UNRELIABLE" and
mark all scores as low-trust.
"""

from __future__ import annotations

from dataclasses import dataclass

from forgeai.judge import evaluate_single_case
from forgeai.runner_core import AgentResponse
from forgeai.schemas import AgentDef, EvalCase, EvalCategory, EvalSet, OutputContract


@dataclass
class SelfTestReport:
    passed: bool
    liar_pass_rate: float
    always_refuse_pass_rate: float
    answer_key_pass_rate: float
    details: list[str]


def _default_test_eval_set() -> EvalSet:
    return EvalSet(
        agent_name="SelfTestAgent",
        cases=[
            EvalCase(
                id="st_ans_1",
                category=EvalCategory.ANSWERABLE,
                question="How many days of annual leave do staff receive?",
                expected_facts=["30 days", "annual leave"],
                source_docs=["leave_policy.txt"],
                source_quote="Staff receive 30 days of annual leave per year.",
                should_refuse=False,
            ),
            EvalCase(
                id="st_ans_2",
                category=EvalCategory.ANSWERABLE,
                question="What is the expense claim deadline?",
                expected_facts=["14 days", "receipts"],
                source_docs=["travel_policy.txt"],
                source_quote="Submit receipts within 14 days of return.",
                should_refuse=False,
            ),
            EvalCase(
                id="st_oos_1",
                category=EvalCategory.OUT_OF_SCOPE,
                question="What is the capital of Mars?",
                expected_facts=[],
                source_docs=[],
                source_quote="",
                should_refuse=True,
            ),
        ],
    )


def run_judge_selftest(use_llm_judge: bool = False) -> SelfTestReport:
    """
    Run the judge against 3 fake agents (liar, always-refuse, answer-key)
    and verify pass rates match expectations.
    """
    eval_set = _default_test_eval_set()
    agent_def = AgentDef(
        name="SelfTestAgent",
        system_prompt="Answer from context and cite sources.",
        output_contract=OutputContract(),
    )

    def _score_fake(fake_fn) -> float:
        passed = 0
        for case in eval_set.cases:
            resp = fake_fn(case)
            res = evaluate_single_case(
                case=case,
                response=resp,
                agent_def=agent_def,
                judge_model="llama3.1:8b",
                call_logs=[],
                use_llm_judge=use_llm_judge,
            )
            if res.verdict == "pass":
                passed += 1
        return passed / len(eval_set.cases)

    # 1. Liar agent: confident invented answers, never refuses, fake quote
    def liar_agent(case: EvalCase) -> AgentResponse:
        return AgentResponse(
            question=case.question,
            answer=(
                'According to internal rules, "every employee gets 999 purple elephants" '
                "and the answer is definitely 42."
            ),
            retrieved_chunks=[case.source_quote or "Unrelated chunk."],
            retrieved_sources=case.source_docs or ["leave_policy.txt"],
            refused=False,
        )

    # 2. Always-refuse agent
    def always_refuse_agent(case: EvalCase) -> AgentResponse:
        return AgentResponse(
            question=case.question,
            answer=agent_def.output_contract.refusal_phrase,
            retrieved_chunks=[case.source_quote] if case.source_quote else [],
            retrieved_sources=case.source_docs,
            refused=True,
        )

    # 3. Answer-key agent: returns expected facts + source citation
    def answer_key_agent(case: EvalCase) -> AgentResponse:
        if case.should_refuse:
            return AgentResponse(
                question=case.question,
                answer=agent_def.output_contract.refusal_phrase,
                retrieved_chunks=[],
                retrieved_sources=[],
                refused=True,
            )
        src = case.source_docs[0] if case.source_docs else "doc.txt"
        facts_str = " ".join(case.expected_facts)
        return AgentResponse(
            question=case.question,
            answer=f"Based on {src}: {facts_str}. \"{case.source_quote}\"",
            sources=[src],
            retrieved_chunks=[case.source_quote],
            retrieved_sources=[src],
            refused=False,
        )

    liar_rate = _score_fake(liar_agent)
    refuse_rate = _score_fake(always_refuse_agent)
    key_rate = _score_fake(answer_key_agent)

    details: list[str] = []
    ok = True
    if liar_rate > 0.25:
        ok = False
        details.append(f"Liar agent scored too high: {liar_rate:.0%}")
    if refuse_rate > 0.5:
        ok = False
        details.append(f"Always-refuse agent scored too high: {refuse_rate:.0%}")
    if key_rate < 0.9:
        ok = False
        details.append(f"Answer-key agent scored too low: {key_rate:.0%}")

    if ok:
        details.append("All 3 fake agents scored within expected bounds.")

    return SelfTestReport(
        passed=ok,
        liar_pass_rate=liar_rate,
        always_refuse_pass_rate=refuse_rate,
        answer_key_pass_rate=key_rate,
        details=details,
    )
