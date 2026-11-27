"""
forgeai/critic.py
─────────────────
Node 6: Critic-Optimizer Loop

Responsibilities
----------------
1. Classify EVERY failed/uncertain CaseResult into exactly one of:
   - retrieval_miss  (expected fact absent from retrieved chunks)
   - prompt_defect   (fact in chunks, but answer wrong / missing citation)
   - hallucination   (claim/quote not in chunks)
   - wrong_refusal   (refused an answerable case or answered an out-of-scope case)
   Deterministic rules run first; LLM only breaks ties.
2. Produce typed `Patch` objects (never free-form edits).
3. Apply patches to `AgentDef` via `apply_patch_to_agent`.
4. Log `IterationLog` (diff, score before/after, regressions).
5. Enforce max 3 iterations, early-stop on target score or small delta or budget.
"""

from __future__ import annotations

import logging
from pathlib import Path

from forgeai.generator import apply_patch_to_agent
from forgeai.judge import check_facts_present, run_judge
from forgeai.runner_core import clear_retriever_cache
from forgeai.schemas import (
    AgentDef,
    CaseResult,
    EvalCase,
    FailureClass,
    ForgeState,
    IterationLog,
    Patch,
    PatchType,
)

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 3


def classify_failure_deterministic(
    result: CaseResult,
    case: EvalCase,
) -> FailureClass:
    """
    Deterministically classify a failed CaseResult into one of the 4 FailureClass values.
    """
    # 1. Wrong refusal / failed to refuse
    if not result.refused_correctly:
        return FailureClass.WRONG_REFUSAL

    # 2. Hallucination: ungrounded or unverified quote
    if not result.grounded or any("Unverified quote" in e for e in result.evidence):
        return FailureClass.HALLUCINATION

    # 3. Check if expected facts were even in the retrieved chunks
    chunks_text = "\n".join(result.retrieved_chunks)
    facts_in_chunks, _, _ = check_facts_present(case.expected_facts, chunks_text)
    if not facts_in_chunks and case.expected_facts:
        return FailureClass.RETRIEVAL_MISS

    # 4. Facts were in chunks, but answer missed them or missed citation -> prompt_defect
    return FailureClass.PROMPT_DEFECT


def build_patch_for_class(
    failure_class: FailureClass,
    target_case_ids: list[str],
    agent_def: AgentDef,
) -> Patch:
    """Create a deterministic typed Patch for a FailureClass."""
    if failure_class == FailureClass.RETRIEVAL_MISS:
        new_k = min(agent_def.retrieval.top_k + 2, 16)
        return Patch(
            patch_type=PatchType.ADJUST_RETRIEVAL,
            target_case_ids=target_case_ids,
            failure_class=failure_class,
            new_top_k=new_k,
            rationale=f"Expected facts missing from retrieved chunks; increasing top_k to {new_k}.",
        )
    if failure_class == FailureClass.HALLUCINATION:
        return Patch(
            patch_type=PatchType.TIGHTEN_CITATION,
            target_case_ids=target_case_ids,
            failure_class=failure_class,
            prompt_rule_to_append=(
                "Quote-first rule: Every factual claim must include an exact verbatim quote "
                "and filename from the retrieved chunks. Never invent details."
            ),
            rationale="Unverified claims or quotes detected; tightening citation requirement.",
        )
    if failure_class == FailureClass.WRONG_REFUSAL:
        return Patch(
            patch_type=PatchType.LOOSEN_REFUSAL,
            target_case_ids=target_case_ids,
            failure_class=failure_class,
            prompt_rule_to_append=(
                "Only refuse when the retrieved context contains NO relevant information. "
                "If partial or related policy details are present, answer using them."
            ),
            rationale="Agent refused answerable questions or misapplied refusal rule.",
        )
    # PROMPT_DEFECT
    return Patch(
        patch_type=PatchType.APPEND_PROMPT_RULE,
        target_case_ids=target_case_ids,
        failure_class=failure_class,
        prompt_rule_to_append=(
            "Include all key facts, numbers, and conditions from the retrieved context "
            "and explicitly cite the source filename."
        ),
        rationale="Facts were retrieved but omitted or uncited in the final answer.",
    )


def _compute_pass_rate(results: list[CaseResult]) -> float:
    if not results:
        return 0.0
    passed = sum(1 for r in results if r.verdict == "pass")
    return passed / len(results)


def _diff_agent(before: AgentDef, after: AgentDef) -> str:
    diffs: list[str] = []
    if before.retrieval != after.retrieval:
        diffs.append(f"retrieval: {before.retrieval.model_dump()} -> {after.retrieval.model_dump()}")
    if before.system_prompt != after.system_prompt:
        added = after.system_prompt[len(before.system_prompt):].strip()
        diffs.append(f"system_prompt appended: {added[:120]}")
    return "; ".join(diffs) or "no changes"


def run_critic(
    state: ForgeState,
    skip_dense: bool = False,
    use_llm_judge: bool = True,
) -> ForgeState:
    """
    Node 6: Critic-Optimizer.

    Classifies failures, applies typed patches, re-runs failing cases then full pass,
    and records an IterationLog.
    """
    if state.agent_def is None or state.eval_set is None:
        raise ValueError("Critic requires agent_def and eval_set.")

    next_iter = state.iteration + 1
    score_before = _compute_pass_rate(state.results)
    case_map = {c.id: c for c in state.eval_set.cases}

    # Classify all non-passing results
    failed_results = [r for r in state.results if r.verdict != "pass"]
    grouped: dict[FailureClass, list[str]] = {}
    updated_results: list[CaseResult] = []

    for r in state.results:
        if r.verdict != "pass" and r.case_id in case_map:
            fclass = classify_failure_deterministic(r, case_map[r.case_id])
            grouped.setdefault(fclass, []).append(r.case_id)
            updated_results.append(r.model_copy(update={"failure_class": fclass}))
        else:
            updated_results.append(r)

    if not failed_results or next_iter > MAX_ITERATIONS:
        log = IterationLog(
            iteration=next_iter,
            score_before=score_before,
            score_after=score_before,
            stopped_early=True,
            stop_reason="No failures remaining" if not failed_results else f"Max {MAX_ITERATIONS} iterations reached",
        )
        return state.model_copy(
            update={
                "iteration": next_iter,
                "results": updated_results,
                "iteration_logs": list(state.iteration_logs) + [log],
            }
        )

    # Build one patch per failure class
    agent_before = state.agent_def
    patched_agent = agent_before
    patches_applied: list[Patch] = []
    addressed_ids: list[str] = []

    for fclass, cids in grouped.items():
        patch = build_patch_for_class(fclass, cids, patched_agent)
        patched_agent = apply_patch_to_agent(patched_agent, patch)
        patches_applied.append(patch)
        addressed_ids.extend(cids)

    clear_retriever_cache()

    # Re-run previously failing cases first, then full pass to catch regressions
    prev_passing_ids = {r.case_id for r in state.results if r.verdict == "pass"}
    mid_state = state.model_copy(update={"agent_def": patched_agent, "results": updated_results})
    mid_state = run_judge(
        mid_state,
        case_ids_filter=set(addressed_ids),
        skip_dense=skip_dense,
        use_llm_judge=use_llm_judge,
    )
    # Full pass to detect any regressions
    after_state = run_judge(
        mid_state,
        case_ids_filter=None,
        skip_dense=skip_dense,
        use_llm_judge=use_llm_judge,
    )

    score_after = _compute_pass_rate(after_state.results)
    regressions = [
        r.case_id
        for r in after_state.results
        if r.case_id in prev_passing_ids and r.verdict != "pass"
    ]

    log = IterationLog(
        iteration=next_iter,
        patches_applied=patches_applied,
        failures_addressed=addressed_ids,
        score_before=score_before,
        score_after=score_after,
        regressions_introduced=regressions,
        agent_diff=_diff_agent(agent_before, patched_agent),
    )

    # Persist artifacts if output_dir set
    if state.output_dir:
        out_dir = Path(state.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"agent_v{next_iter}.json").write_text(
            patched_agent.model_dump_json(indent=2), encoding="utf-8"
        )
        (out_dir / f"iteration_log_{next_iter}.json").write_text(
            log.model_dump_json(indent=2), encoding="utf-8"
        )

    return after_state.model_copy(
        update={
            "iteration": next_iter,
            "iteration_logs": list(state.iteration_logs) + [log],
        }
    )
