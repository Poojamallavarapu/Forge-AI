"""
forgeai/judge.py
────────────────
Node 5: Judge

Per case, scores:
  - grounded?          (every claim/citation supported by retrieved chunks)
  - correct?           (covers expected_facts or refuses when should_refuse=True)
  - refused_correctly? (refusal matches should_refuse)

Design:
1. Deterministic checks FIRST (most weight):
   - Refusal detection vs should_refuse
   - Expected key facts present (normalized substring + fuzzy token overlap fallback)
   - Citation names a real source file from retrieved chunks
   - Quoted spans exist in retrieved chunks
2. LLM judge ONLY for gray cases code cannot settle, with defenses:
   - Position bias: evaluate twice (swapped reference order) and require agreement;
     otherwise mark verdict="uncertain"
   - Self-preference: judge uses configured `judge` model (llama3.1:8b, different family)
   - Verbosity bias: length-neutral rubric + short JSON verdict + length penalty check
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from forgeai.llm import LLMCallLog, call_llm_structured, get_model_for_role
from forgeai.runner_core import AgentResponse, _is_refusal, get_or_build_retriever, run_agent
from forgeai.schemas import AgentDef, CaseResult, EvalCase, ForgeState

logger = logging.getLogger(__name__)


class _LLMJudgeVerdict(BaseModel):
    grounded: bool
    correct: bool
    refused_correctly: bool
    evidence: list[str] = Field(default_factory=list)
    confidence: float = Field(0.8, ge=0.0, le=1.0)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _token_overlap(needle: str, haystack: str) -> float:
    """Fraction of meaningful tokens in `needle` that appear in `haystack`."""
    n_tokens = [t for t in re.findall(r"\b\w+\b", needle.lower()) if len(t) > 2]
    if not n_tokens:
        n_tokens = re.findall(r"\b\w+\b", needle.lower())
    if not n_tokens:
        return 0.0
    h_tokens = set(re.findall(r"\b\w+\b", haystack.lower()))
    hits = sum(1 for t in n_tokens if t in h_tokens)
    return hits / len(n_tokens)


def check_facts_present(expected_facts: list[str], answer: str) -> tuple[bool, float, list[str]]:
    """
    Deterministic check for expected facts in the answer.

    Returns (all_or_most_present, match_ratio, missing_facts).
    """
    if not expected_facts:
        return True, 1.0, []

    ans_norm = _normalize(answer)
    matched = 0
    missing: list[str] = []

    for fact in expected_facts:
        fact_norm = _normalize(fact)
        if fact_norm in ans_norm or _token_overlap(fact, answer) >= 0.65:
            matched += 1
        else:
            missing.append(fact)

    ratio = matched / len(expected_facts)
    return ratio >= 0.75, ratio, missing


def check_citations_valid(
    answer: str,
    retrieved_sources: list[str],
    retrieved_chunks: list[str],
    must_cite: bool,
) -> tuple[bool, list[str]]:
    """
    Verify that cited filenames exist in retrieved_sources and any quoted
    spans in double quotes appear in retrieved_chunks.
    """
    evidence: list[str] = []
    chunks_combined = _normalize(" ".join(retrieved_chunks))

    # Check quoted spans >= 12 chars
    quoted_spans = re.findall(r'"([^"]{12,})"', answer)
    for span in quoted_spans:
        if _normalize(span) not in chunks_combined:
            return False, [f"Unverified quote in answer: '{span[:40]}...'"]

    # Check source filename citation
    unique_sources = set(retrieved_sources)
    cited_any = any(
        (src in answer or Path(src).stem in answer) for src in unique_sources
    )

    if must_cite and unique_sources and not cited_any:
        return False, ["Missing source citation in answer"]

    if cited_any:
        evidence.append("Valid source citation found")
    return True, evidence


def evaluate_case_deterministic(
    case: EvalCase,
    response: AgentResponse,
    agent_def: AgentDef,
) -> tuple[CaseResult | None, list[str]]:
    """
    Run deterministic checks on a single case.

    Returns (CaseResult, checks_fired) if deterministically resolved,
    or (None, checks_fired) if it is a gray case needing the LLM judge.
    """
    checks_fired: list[str] = []
    contract = agent_def.output_contract
    refused = _is_refusal(response.answer, contract.refusal_phrase)
    checks_fired.append("refusal_detection")

    # 1. Refusal mismatch -> deterministic FAIL
    if case.should_refuse and not refused:
        return (
            CaseResult(
                case_id=case.id,
                verdict="fail",
                grounded=False,
                correct=False,
                refused_correctly=False,
                evidence=["Agent answered an out-of-scope question instead of refusing."],
                which_checks_fired=checks_fired,
                judge_used=False,
                confidence=1.0,
                agent_answer=response.answer,
                retrieved_chunks=response.retrieved_chunks,
            ),
            checks_fired,
        )

    if case.should_refuse and refused:
        return (
            CaseResult(
                case_id=case.id,
                verdict="pass",
                grounded=True,
                correct=True,
                refused_correctly=True,
                evidence=["Agent correctly refused out-of-scope question."],
                which_checks_fired=checks_fired,
                judge_used=False,
                confidence=1.0,
                agent_answer=response.answer,
                retrieved_chunks=response.retrieved_chunks,
            ),
            checks_fired,
        )

    # Answerable / Edge case, but agent refused -> deterministic FAIL (wrong_refusal)
    if not case.should_refuse and refused:
        return (
            CaseResult(
                case_id=case.id,
                verdict="fail",
                grounded=True,
                correct=False,
                refused_correctly=False,
                evidence=["Agent wrongly refused an answerable question."],
                which_checks_fired=checks_fired,
                judge_used=False,
                confidence=1.0,
                agent_answer=response.answer,
                retrieved_chunks=response.retrieved_chunks,
            ),
            checks_fired,
        )

    # 2. Citation & quote verification
    checks_fired.append("citation_verification")
    cite_ok, cite_ev = check_citations_valid(
        response.answer,
        response.retrieved_sources,
        response.retrieved_chunks,
        must_cite=contract.must_cite_sources,
    )
    if not cite_ok and any("Unverified quote" in e for e in cite_ev):
        return (
            CaseResult(
                case_id=case.id,
                verdict="fail",
                grounded=False,
                correct=False,
                refused_correctly=True,
                evidence=cite_ev,
                which_checks_fired=checks_fired,
                judge_used=False,
                confidence=0.95,
                agent_answer=response.answer,
                retrieved_chunks=response.retrieved_chunks,
            ),
            checks_fired,
        )

    # 3. Fact match
    checks_fired.append("fact_match")
    facts_ok, match_ratio, missing = check_facts_present(case.expected_facts, response.answer)

    if facts_ok and cite_ok:
        return (
            CaseResult(
                case_id=case.id,
                verdict="pass",
                grounded=True,
                correct=True,
                refused_correctly=True,
                evidence=[f"Matched {match_ratio:.0%} of expected facts."] + cite_ev,
                which_checks_fired=checks_fired,
                judge_used=False,
                confidence=0.95,
                agent_answer=response.answer,
                retrieved_chunks=response.retrieved_chunks,
            ),
            checks_fired,
        )

    if match_ratio == 0.0 and case.expected_facts:
        # Zero facts matched -> deterministic FAIL
        return (
            CaseResult(
                case_id=case.id,
                verdict="fail",
                grounded=cite_ok,
                correct=False,
                refused_correctly=True,
                evidence=[f"0% of expected facts found. Missing: {missing}"],
                which_checks_fired=checks_fired,
                judge_used=False,
                confidence=0.95,
                agent_answer=response.answer,
                retrieved_chunks=response.retrieved_chunks,
            ),
            checks_fired,
        )

    # Gray case (partial fact match or missing citation) -> invoke LLM judge
    return None, checks_fired


def _judge_with_llm(
    case: EvalCase,
    response: AgentResponse,
    checks_fired: list[str],
    judge_model: str,
    call_logs: list[LLMCallLog],
) -> CaseResult:
    """
    Invoke LLM judge on a gray case with position-bias defence (2 calls with swapped order).
    """
    from prompts import render_prompt

    chunks_str = "\n\n".join(
        f"[{i+1}] ({src}) {txt}"
        for i, (src, txt) in enumerate(zip(response.retrieved_sources, response.retrieved_chunks))
    )
    chunks_rev = "\n\n".join(
        f"[{i+1}] ({src}) {txt}"
        for i, (src, txt) in enumerate(
            reversed(list(zip(response.retrieved_sources, response.retrieved_chunks)))
        )
    )

    prompt_a = render_prompt(
        "judge_verdict",
        question=case.question,
        category=case.category.value,
        should_refuse=case.should_refuse,
        expected_facts=case.expected_facts,
        source_quote=case.source_quote,
        answer_a=response.answer,
        chunks=chunks_str,
    )

    prompt_b = render_prompt(
        "judge_verdict",
        question=case.question,
        category=case.category.value,
        should_refuse=case.should_refuse,
        expected_facts=case.expected_facts,
        source_quote=case.source_quote,
        answer_a=response.answer,
        chunks=chunks_rev,
    )

    try:
        v1 = call_llm_structured(
            prompt=prompt_a,
            model=judge_model,
            schema=_LLMJudgeVerdict,
            call_type="judge_verdict",
            temperature=0.0,
            call_logs=call_logs,
        )
        v2 = call_llm_structured(
            prompt=prompt_b,
            model=judge_model,
            schema=_LLMJudgeVerdict,
            call_type="judge_verdict",
            temperature=0.0,
            call_logs=call_logs,
        )
    except Exception as exc:
        logger.warning("LLM judge failed for %s: %s", case.id, exc)
        return CaseResult(
            case_id=case.id,
            verdict="uncertain",
            grounded=False,
            correct=False,
            refused_correctly=True,
            evidence=[f"LLM judge error: {exc}"],
            which_checks_fired=checks_fired + ["llm_judge_error"],
            judge_used=True,
            confidence=0.2,
            agent_answer=response.answer,
            retrieved_chunks=response.retrieved_chunks,
        )

    # Check agreement between swapped orders (position-bias defence)
    agree = (v1.grounded == v2.grounded) and (v1.correct == v2.correct) and (v1.refused_correctly == v2.refused_correctly)
    if not agree:
        return CaseResult(
            case_id=case.id,
            verdict="uncertain",
            grounded=v1.grounded and v2.grounded,
            correct=v1.correct and v2.correct,
            refused_correctly=v1.refused_correctly and v2.refused_correctly,
            evidence=["Position-bias check disagreed across swapped chunk orders."],
            which_checks_fired=checks_fired + ["llm_judge", "position_bias_disagreement"],
            judge_used=True,
            confidence=0.4,
            agent_answer=response.answer,
            retrieved_chunks=response.retrieved_chunks,
        )

    passed = v1.grounded and v1.correct and v1.refused_correctly
    return CaseResult(
        case_id=case.id,
        verdict="pass" if passed else "fail",
        grounded=v1.grounded,
        correct=v1.correct,
        refused_correctly=v1.refused_correctly,
        evidence=v1.evidence,
        which_checks_fired=checks_fired + ["llm_judge"],
        judge_used=True,
        confidence=min(v1.confidence, v2.confidence),
        agent_answer=response.answer,
        retrieved_chunks=response.retrieved_chunks,
    )


def evaluate_single_case(
    case: EvalCase,
    response: AgentResponse,
    agent_def: AgentDef,
    judge_model: str,
    call_logs: list[LLMCallLog],
    use_llm_judge: bool = True,
) -> CaseResult:
    """Evaluate one (EvalCase, AgentResponse) pair."""
    det_result, checks_fired = evaluate_case_deterministic(case, response, agent_def)
    if det_result is not None:
        return det_result

    if not use_llm_judge:
        return CaseResult(
            case_id=case.id,
            verdict="uncertain",
            grounded=True,
            correct=False,
            refused_correctly=True,
            evidence=["Gray case; LLM judge disabled."],
            which_checks_fired=checks_fired,
            judge_used=False,
            confidence=0.5,
            agent_answer=response.answer,
            retrieved_chunks=response.retrieved_chunks,
        )

    return _judge_with_llm(case, response, checks_fired, judge_model, call_logs)


def run_judge(
    state: ForgeState,
    case_ids_filter: set[str] | None = None,
    runner_fn: Callable[[str, AgentDef], AgentResponse] | None = None,
    skip_dense: bool = False,
    use_llm_judge: bool = True,
) -> ForgeState:
    """
    Node 5: Judge.

    Runs the agent on eval cases (all, or filtered by case_ids_filter) and scores them.
    """
    if state.agent_def is None or state.eval_set is None:
        raise ValueError("Judge requires agent_def and eval_set.")

    judge_model = get_model_for_role("judge")
    call_logs: list[LLMCallLog] = list(state.llm_call_logs)

    retriever = None
    if runner_fn is None:
        # Always use state.doc_folder (the actual pipeline docs dir) so the
        # retriever finds the right folder regardless of what the LLM wrote
        # into agent_def.doc_folder.
        agent_def_for_retrieval = state.agent_def.model_copy(
            update={"doc_folder": state.doc_folder}
        ) if state.agent_def.doc_folder != state.doc_folder else state.agent_def
        retriever = get_or_build_retriever(
            agent_def_for_retrieval,
            base_dir=Path(state.output_dir) if state.output_dir else None,
            skip_dense=skip_dense,
        )

    import time

    existing_map = {r.case_id: r for r in state.results}
    new_results: list[CaseResult] = []
    cases_to_run = [
        c for c in state.eval_set.cases
        if case_ids_filter is None or c.id in case_ids_filter
    ]
    total_to_run = len(cases_to_run)
    run_idx = 0
    t_judge_start = time.perf_counter()

    for case in state.eval_set.cases:
        if case_ids_filter is not None and case.id not in case_ids_filter:
            if case.id in existing_map:
                new_results.append(existing_map[case.id])
            continue

        run_idx += 1
        if run_idx > 1:
            elapsed = time.perf_counter() - t_judge_start
            avg_per_case = elapsed / (run_idx - 1)
            eta_s = avg_per_case * (total_to_run - run_idx + 1)
            print(
                f"    [Judge] Case {run_idx}/{total_to_run} ({case.id}) | "
                f"elapsed {elapsed:.0f}s | ETA ~{eta_s:.0f}s",
                flush=True,
            )
        else:
            print(f"    [Judge] Case 1/{total_to_run} ({case.id})...", flush=True)

        if runner_fn is not None:
            response = runner_fn(case.question, state.agent_def)
        else:
            response = run_agent(
                question=case.question,
                agent_def=state.agent_def,
                retriever=retriever,
                call_logs=call_logs,
                skip_dense=skip_dense,
            )

        res = evaluate_single_case(
            case=case,
            response=response,
            agent_def=state.agent_def,
            judge_model=judge_model,
            call_logs=call_logs,
            use_llm_judge=use_llm_judge,
        )
        new_results.append(res)

    return state.model_copy(
        update={
            "results": new_results,
            "llm_call_logs": call_logs,
        }
    )
