"""
forgeai/report.py
─────────────────
Node 7: Honest Report Generator

Outputs
-------
- report.md
- scorecard.json

Design rules:
- Never round up or claim 100%.
- Include judge self-test result (if failed, print "JUDGE UNRELIABLE").
- Include groundability heatmap, per-iteration scores, provider/models,
  token/latency totals, and "What still fails and why".
"""

from __future__ import annotations

import logging
from pathlib import Path

from forgeai.judge_selftest import run_judge_selftest
from forgeai.llm import get_config, get_model_for_role
from forgeai.schemas import (
    ForgeState,
    IterationScore,
    Scorecard,
)

logger = logging.getLogger(__name__)


def build_scorecard(state: ForgeState, selftest_passed: bool) -> Scorecard:
    """Build a Scorecard object from the final ForgeState."""
    cfg = get_config()
    provider = cfg.get("llm", {}).get("provider", "ollama")
    agent_model = state.agent_def.model if state.agent_def else get_model_for_role("agent")
    judge_model = get_model_for_role("judge")

    total_tokens = sum(
        log.prompt_tokens + log.completion_tokens for log in state.llm_call_logs
    )
    total_latency = sum(log.latency_ms for log in state.llm_call_logs) / 1000.0

    results = state.results
    total = len(results)
    passed = sum(1 for r in results if r.verdict == "pass")
    failed = sum(1 for r in results if r.verdict == "fail")
    uncertain = sum(1 for r in results if r.verdict == "uncertain")

    pass_rate = (passed / total) if total else 0.0
    grounded_rate = (sum(1 for r in results if r.grounded) / total) if total else 0.0
    correct_rate = (sum(1 for r in results if r.correct) / total) if total else 0.0
    refused_rate = (sum(1 for r in results if r.refused_correctly) / total) if total else 0.0

    iter_scores: list[IterationScore] = []
    for log in state.iteration_logs:
        iter_scores.append(
            IterationScore(
                iteration=log.iteration,
                total_cases=total,
                passed=int(round(log.score_after * total)) if total else 0,
                failed=total - int(round(log.score_after * total)) if total else 0,
                uncertain=0,
                pass_rate=log.score_after,
                grounded_rate=grounded_rate,
                correct_rate=correct_rate,
                refused_correctly_rate=refused_rate,
                provider=provider,
                model_agent=agent_model,
                model_judge=judge_model,
                latency_seconds=total_latency,
                total_tokens=total_tokens,
            )
        )

    if not iter_scores:
        iter_scores.append(
            IterationScore(
                iteration=state.iteration,
                total_cases=total,
                passed=passed,
                failed=failed,
                uncertain=uncertain,
                pass_rate=pass_rate,
                grounded_rate=grounded_rate,
                correct_rate=correct_rate,
                refused_correctly_rate=refused_rate,
                provider=provider,
                model_agent=agent_model,
                model_judge=judge_model,
                latency_seconds=total_latency,
                total_tokens=total_tokens,
            )
        )

    remaining_failures = [r for r in results if r.verdict != "pass"]

    return Scorecard(
        agent_name=state.agent_def.name if state.agent_def else "UnknownAgent",
        iterations=iter_scores,
        judge_reliable=selftest_passed,
        judge_selftest_passed=selftest_passed,
        final_pass_rate=pass_rate,
        remaining_failures=remaining_failures,
    )


def render_report_markdown(
    state: ForgeState,
    scorecard: Scorecard,
    selftest_details: list[str],
) -> str:
    """Render the honest markdown report."""
    lines: list[str] = []
    agent_name = scorecard.agent_name

    lines.append(f"# ForgeAI Quality Report: `{agent_name}`\n")

    if not scorecard.judge_reliable:
        lines.append("> **WARNING: JUDGE UNRELIABLE** — Judge self-test failed. All scores below are low-trust.\n")

    # Summary
    final_pct = scorecard.final_pass_rate * 100.0
    last_iter = scorecard.iterations[-1]
    lines.append("## 1. Executive Summary\n")
    lines.append(f"- **Final Pass Rate:** {final_pct:.1f}% ({last_iter.passed}/{last_iter.total_cases} cases)")
    lines.append(f"- **Judge Self-Test:** {'PASS' if scorecard.judge_selftest_passed else 'FAIL (JUDGE UNRELIABLE)'}")
    lines.append(f"- **Provider:** `{last_iter.provider}`")
    lines.append(f"- **Agent Model:** `{last_iter.model_agent}` | **Judge Model:** `{last_iter.model_judge}`")
    lines.append(f"- **Total Tokens:** {last_iter.total_tokens} | **Total LLM Latency:** {last_iter.latency_seconds:.1f}s")
    if state.agent_def:
        lines.append(f"- **Attached Tools:** {', '.join(state.agent_def.tools) or 'none'}")
    if state.eval_set:
        n_ans = len(state.eval_set.answerable_cases)
        n_oos = len(state.eval_set.out_of_scope_cases)
        n_edge = len(state.eval_set.edge_cases)
        lines.append(
            f"- **Eval Set Breakdown:** {len(state.eval_set.cases)} total "
            f"(answerable: {n_ans}, out_of_scope: {n_oos}, edge: {n_edge})"
        )
    lines.append("")

    # Groundability heatmap
    lines.append("## 2. Groundability Heatmap\n")
    if state.requirements and state.requirements.coverage:
        lines.append("| Topic | Status | Unsupported? | Score |")
        lines.append("|---|---|---|---|")
        for tc in state.requirements.coverage:
            badge = {"green": "GREEN", "yellow": "YELLOW", "red": "RED"}.get(tc.status.value, tc.status.value)
            lines.append(f"| {tc.topic} | {badge} | {tc.unsupported} | {tc.best_chunk_score:.3f} |")
    else:
        lines.append("_No coverage data recorded._")
    lines.append("")

    # Per-iteration scorecard
    lines.append("## 3. Iteration Progression\n")
    if state.iteration_logs:
        lines.append("| Iteration | Score Before | Score After | Patches | Regressions |")
        lines.append("|---|---|---|---|---|")
        for log in state.iteration_logs:
            patches_str = ", ".join(p.patch_type.value for p in log.patches_applied) or "none"
            reg_str = ", ".join(log.regressions_introduced) or "none"
            lines.append(
                f"| {log.iteration} | {log.score_before:.1%} | {log.score_after:.1%} | {patches_str} | {reg_str} |"
            )
    else:
        lines.append("_Single evaluation pass (0 critic iterations needed or executed)._")
    lines.append("")

    # Judge self-test
    lines.append("## 4. Judge Self-Test\n")
    for d in selftest_details:
        lines.append(f"- {d}")
    lines.append("")

    # What still fails and why
    lines.append("## 5. What Still Fails and Why\n")
    if not scorecard.remaining_failures:
        lines.append(
            "No failing cases remain in the generated eval set. "
            "**Caveat:** A high score on a small auto-generated eval set (~24 cases) with a local 7B/8B judge "
            "does not guarantee 100% real-world accuracy; unseen phrasing or multi-hop queries may still fail."
        )
    else:
        for r in scorecard.remaining_failures:
            fclass = r.failure_class.value if r.failure_class else "unclassified"
            ev = "; ".join(r.evidence) or "No evidence recorded"
            lines.append(f"- **`{r.case_id}`** (`{fclass}`, verdict={r.verdict}): {ev}")
    lines.append("")

    # Warnings / assumptions
    if state.warnings or (state.requirements and state.requirements.assumptions):
        lines.append("## 6. Assumptions & Warnings\n")
        if state.requirements:
            for a in state.requirements.assumptions:
                lines.append(f"- {a}")
        for w in state.warnings:
            lines.append(f"- {w}")
        lines.append("")

    return "\n".join(lines)


def run_report(state: ForgeState, run_selftest: bool = True) -> ForgeState:
    """
    Node 7: Honest Report Generator.
    Writes scorecard.json and report.md to state.output_dir.
    """
    if run_selftest:
        st = run_judge_selftest(use_llm_judge=False)
        selftest_passed = st.passed
        selftest_details = st.details
    else:
        selftest_passed = True
        selftest_details = ["Judge self-test skipped."]

    scorecard = build_scorecard(state, selftest_passed=selftest_passed)
    report_md = render_report_markdown(state, scorecard, selftest_details)

    if state.output_dir:
        out_dir = Path(state.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "scorecard.json").write_text(
            scorecard.model_dump_json(indent=2), encoding="utf-8"
        )
        (out_dir / "report.md").write_text(report_md, encoding="utf-8")
        logger.info("Report written to %s", out_dir / "report.md")

    return state.model_copy(update={"scorecard": scorecard})
