"""
forgeai/generator.py
────────────────────
Node 3: Agent Generator

Inputs
------
- state.requirements  : validated Requirements with coverage
- state.doc_folder    : path to documents

Outputs
-------
- state.agent_def : AgentDef (declarative agent specification)

Behaviour
---------
1. LLM drafts a full AgentDef from the requirements and groundability results.
2. Deterministic tool-fit check vetoes each proposed tool against the brief/scope.
   Tools that fail the check are removed and logged.
3. Validate that system prompt includes required elements.
4. Write agent_v0.json to output_dir.

Failure modes
-------------
- LLM produces invalid JSON → repaired and retried.
- LLM proposes unknown tool → removed with warning.
- System prompt too short → appended with required sections.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from forgeai.llm import LLMCallLog, call_llm_structured, get_model_for_role
from forgeai.schemas import (
    AgentDef,
    ForgeState,
    OutputContract,
    Patch,
    PatchType,
    Requirements,
    RetrievalConfig,
)
from forgeai.tools.registry import check_tool_fit, get_tool_def, list_tool_names

logger = logging.getLogger(__name__)

REQUIRED_PROMPT_ELEMENTS = [
    "retrieved context",
    "cite",
    "refuse",
]


def _validate_system_prompt(prompt: str, requirements_scope: str) -> tuple[str, list[str]]:
    """
    Validate that the system prompt includes required instructions.
    Appends missing sections and returns (validated_prompt, warnings).
    """
    warnings: list[str] = []
    prompt_lower = prompt.lower()

    missing: list[str] = []
    if "retrieved context" not in prompt_lower and "provided context" not in prompt_lower and "document" not in prompt_lower:
        missing.append("answer only from retrieved context")
    if "cite" not in prompt_lower and "source" not in prompt_lower:
        missing.append("cite source file")
    if "refuse" not in prompt_lower and "refusal" not in prompt_lower:
        missing.append("refuse out-of-scope questions")

    if missing:
        additions = "\n\n## Additional Instructions (auto-added by ForgeAI)\n"
        for m in missing:
            additions += f"- {m.capitalize()}.\n"
            warnings.append(f"System prompt missing '{m}'; auto-appended.")
        prompt = prompt + additions

    return prompt, warnings


def _veto_tools(
    proposed_tools: list[str],
    brief: str,
    scope: str,
) -> tuple[list[str], list[str]]:
    """
    Deterministic tool-fit check: veto tools whose keywords are absent from brief/scope.

    Returns (approved_tools, rejection_messages).
    """
    approved: list[str] = []
    rejections: list[str] = []
    registry_names = set(list_tool_names())

    for tool_name in proposed_tools:
        if tool_name not in registry_names:
            rejections.append(f"Tool '{tool_name}' not in registry; removed.")
            continue
        fits, reason = check_tool_fit(tool_name, brief, scope)
        if fits:
            approved.append(tool_name)
        else:
            rejections.append(f"Tool '{tool_name}' vetoed: {reason}")

    return approved, rejections


def run_generator(state: ForgeState) -> ForgeState:
    """
    Node 3: Agent Generator.

    Parameters
    ----------
    state : ForgeState with requirements set

    Returns
    -------
    Updated ForgeState with agent_def set.
    """
    from prompts import render_prompt

    if state.requirements is None:
        raise ValueError("Generator requires requirements; run intake and guard first.")

    model = get_model_for_role("agent")
    call_logs: list[LLMCallLog] = list(state.llm_call_logs)
    warnings: list[str] = list(state.warnings)

    req = state.requirements

    # Build tools description for the prompt
    tools_json = json.dumps(
        [
            {
                "name": t,
                "description": get_tool_def(t).description,
                "when_to_use": get_tool_def(t).when_to_use,
            }
            for t in list_tool_names()
        ],
        indent=2,
    )

    groundability_json = json.dumps(
        [
            {
                "topic": tc.topic,
                "status": tc.status.value,
                "unsupported": tc.unsupported,
            }
            for tc in req.coverage
        ],
        indent=2,
    )

    requirements_json = json.dumps(req.model_dump(exclude={"coverage"}), indent=2)

    prompt = render_prompt(
        "generator_draft",
        requirements_json=requirements_json,
        groundability_json=groundability_json,
        tools_json=tools_json,
        doc_folder=state.doc_folder,
        model=model,
    )

    # LLM generates the agent definition
    try:
        agent_def = call_llm_structured(
            prompt=prompt,
            model=model,
            schema=AgentDef,
            call_type="generator_draft",
            temperature=0.2,
            call_logs=call_logs,
        )
    except Exception as exc:
        logger.warning("Generator LLM failed: %s. Building minimal fallback agent.", exc)
        warnings.append(f"Generator LLM failed: {exc}; using minimal agent.")
        agent_def = _build_fallback_agent(req, model, state.doc_folder)

    # Always ensure doc_folder points to the pipeline's actual doc folder,
    # not whatever relative path the LLM may have invented.
    agent_def = agent_def.model_copy(update={"doc_folder": state.doc_folder})

    # Deterministic tool-fit veto
    approved_tools, rejections = _veto_tools(
        agent_def.tools, state.brief, req.scope
    )
    for msg in rejections:
        warnings.append(f"Generator tool veto: {msg}")
        logger.warning("Tool veto: %s", msg)

    # Validate system prompt
    validated_prompt, prompt_warnings = _validate_system_prompt(
        agent_def.system_prompt, req.scope
    )
    warnings.extend(prompt_warnings)

    # Apply all fixes and pin model to active provider's agent model
    agent_def = agent_def.model_copy(
        update={
            "model": model,
            "tools": approved_tools,
            "system_prompt": validated_prompt,
            "version": 1,
        }
    )

    # Write agent_v0.json (version 0 = pre-iteration)
    if state.output_dir:
        out_dir = Path(state.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        agent_file = out_dir / "agent_v0.json"
        agent_file.write_text(
            json.dumps(agent_def.model_dump(), indent=2), encoding="utf-8"
        )
        logger.info("Agent definition written to %s", agent_file)

    return state.model_copy(
        update={
            "agent_def": agent_def,
            "llm_call_logs": call_logs,
            "warnings": warnings,
        }
    )


def _build_fallback_agent(req: Requirements, model: str, doc_folder: str) -> AgentDef:
    """Build a minimal safe agent when LLM generation fails."""

    refuse_topics = ", ".join(req.must_refuse_topics[:5]) or "out-of-scope questions"
    system_prompt = (
        f"You are a helpful assistant for {req.audience}. "
        f"You operate in the domain of: {req.scope}. "
        f"Answer ONLY from the retrieved context provided to you. "
        f"Always cite the source document file name when you use information. "
        f"If the answer is not in the retrieved context, respond with: "
        f'"I don\'t have information about that in the available documents." '
        f"Refuse questions about: {refuse_topics}. "
        f"Tone: {req.tone}."
    )
    return AgentDef(
        name="FallbackAgent",
        system_prompt=system_prompt,
        retrieval=RetrievalConfig(),
        tools=[],
        output_contract=OutputContract(),
        model=model,
        doc_folder=doc_folder,
    )


def apply_patch_to_agent(agent_def: AgentDef, patch: Patch) -> AgentDef:
    """
    Apply a typed Patch to an AgentDef. Returns a new AgentDef.
    Called by critic.py after each iteration.
    """
    updates: dict = {}
    new_retrieval = agent_def.retrieval.model_copy()

    if patch.patch_type == PatchType.ADJUST_RETRIEVAL:
        retrieval_updates: dict = {}
        if patch.new_top_k is not None:
            retrieval_updates["top_k"] = max(1, min(patch.new_top_k, 20))
        if patch.new_chunk_size is not None:
            retrieval_updates["chunk_size"] = max(64, min(patch.new_chunk_size, 4096))
        if patch.new_chunk_overlap is not None:
            retrieval_updates["chunk_overlap"] = max(0, patch.new_chunk_overlap)
        if patch.new_rrf_k is not None:
            retrieval_updates["rrf_k"] = max(1, patch.new_rrf_k)
        if retrieval_updates:
            new_retrieval = new_retrieval.model_copy(update=retrieval_updates)
        updates["retrieval"] = new_retrieval

    elif patch.patch_type in (PatchType.APPEND_PROMPT_RULE, PatchType.TIGHTEN_CITATION, PatchType.LOOSEN_REFUSAL):
        if patch.prompt_rule_to_append:
            new_prompt = agent_def.system_prompt + f"\n\n- {patch.prompt_rule_to_append}"
            updates["system_prompt"] = new_prompt

    updates["version"] = agent_def.version + 1
    return agent_def.model_copy(update=updates)
