"""
forgeai/graph.py
────────────────
LangGraph state graph wiring for the fixed ForgeAI pipeline:

  intake -> guard -> generator -> evalgen -> judge -> critic -> (loop max 3) -> report

Routing is deterministic; the LLM never controls graph edges.
Enforces max_iterations (3), pass_score early stop, min_improvement_delta,
and token/time budgets.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Literal

from langgraph.graph import END, StateGraph

from forgeai.critic import MAX_ITERATIONS, run_critic
from forgeai.evalgen import run_evalgen
from forgeai.generator import run_generator
from forgeai.guard import run_guard
from forgeai.intake import run_intake
from forgeai.judge import run_judge
from forgeai.llm import get_config
from forgeai.report import run_report
from forgeai.schemas import ForgeState

logger = logging.getLogger(__name__)


def _should_continue_after_judge(state: ForgeState) -> Literal["critic", "report"]:
    """Deterministic router after Judge node."""
    cfg = get_config()
    pass_target = float(cfg.get("eval", {}).get("pass_score", 0.75))
    min_delta = float(cfg.get("eval", {}).get("min_improvement_delta", 0.05))
    max_tokens = int(cfg.get("pipeline", {}).get("max_tokens_budget", 50000))

    # Check token budget
    tokens_used = sum(log.prompt_tokens + log.completion_tokens for log in state.llm_call_logs)
    if tokens_used >= max_tokens:
        logger.warning("Token budget exhausted (%d >= %d); stopping.", tokens_used, max_tokens)
        return "report"

    # Check max iterations
    if state.iteration >= MAX_ITERATIONS:
        return "report"

    # Check pass rate
    total = len(state.results)
    if total == 0:
        return "report"
    passed = sum(1 for r in state.results if r.verdict == "pass")
    pass_rate = passed / total
    if pass_rate >= pass_target:
        logger.info("Pass rate %.1f%% >= target %.1f%%; stopping.", pass_rate * 100, pass_target * 100)
        return "report"

    # Check delta on previous iteration
    if state.iteration_logs:
        last_log = state.iteration_logs[-1]
        if (last_log.score_after - last_log.score_before) < min_delta and state.iteration >= 1:
            logger.info("Improvement delta below %.2f; stopping early.", min_delta)
            return "report"

    return "critic"


def _timed_node(label: str, fn: Any) -> Any:
    """Wrap a pipeline node to print stage start, elapsed time, and total elapsed."""

    def _wrapper(state: ForgeState) -> ForgeState:
        t0 = time.perf_counter()
        print(f"\n>>> [{label}] Starting...", flush=True)
        result = fn(state)
        dt = time.perf_counter() - t0
        print(f"<<< [{label}] Done in {dt:.1f}s", flush=True)
        return result

    return _wrapper


def build_forge_graph(skip_dense: bool = False, use_llm_judge: bool = True) -> Any:
    """Build and compile the LangGraph StateGraph for ForgeAI."""
    graph = StateGraph(ForgeState)

    graph.add_node("intake", _timed_node("1/7 Intake", run_intake))
    graph.add_node("guard", _timed_node("2/7 Guard", lambda s: run_guard(s, skip_dense=skip_dense)))
    graph.add_node("generator", _timed_node("3/7 Generator", run_generator))
    graph.add_node("evalgen", _timed_node("4/7 Evalgen", run_evalgen))
    graph.add_node(
        "judge",
        _timed_node("5/7 Judge", lambda s: run_judge(s, skip_dense=skip_dense, use_llm_judge=use_llm_judge)),
    )
    graph.add_node(
        "critic",
        _timed_node("6/7 Critic", lambda s: run_critic(s, skip_dense=skip_dense, use_llm_judge=use_llm_judge)),
    )
    graph.add_node("report", _timed_node("7/7 Report", run_report))

    graph.set_entry_point("intake")
    graph.add_edge("intake", "guard")
    graph.add_edge("guard", "generator")
    graph.add_edge("generator", "evalgen")
    graph.add_edge("evalgen", "judge")
    graph.add_conditional_edges(
        "judge",
        _should_continue_after_judge,
        {"critic": "critic", "report": "report"},
    )
    graph.add_conditional_edges(
        "critic",
        _should_continue_after_judge,
        {"critic": "critic", "report": "report"},
    )
    graph.add_edge("report", END)

    return graph.compile()


def run_forge_pipeline(
    brief: str,
    doc_folder: str,
    output_dir: str,
    non_interactive: bool = True,
    skip_dense: bool = False,
    use_llm_judge: bool = True,
) -> ForgeState:
    """Convenience entry point to run the full ForgeAI pipeline."""
    t0 = time.perf_counter()
    compiled = build_forge_graph(skip_dense=skip_dense, use_llm_judge=use_llm_judge)
    initial_state = ForgeState(
        brief=brief,
        doc_folder=doc_folder,
        output_dir=output_dir,
        non_interactive=non_interactive,
    )
    final_dict = compiled.invoke(initial_state)
    final_state = ForgeState.model_validate(final_dict)
    elapsed = time.perf_counter() - t0
    return final_state.model_copy(update={"elapsed_seconds": elapsed})
