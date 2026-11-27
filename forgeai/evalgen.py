"""
forgeai/evalgen.py
──────────────────
Node 4: Eval Generator

Inputs
------
- state.requirements : Requirements
- state.agent_def    : AgentDef
- state.doc_folder   : path to documents

Outputs
-------
- state.eval_set : validated EvalSet with >= 24 cases
  - ~12 answerable (each with expected_facts, source_docs, verbatim source_quote)
  - ~6 out_of_scope (must be refused)
  - ~6 edge (ambiguous phrasing or spanning 2 source_docs)

Deterministic validation
------------------------
1. For answerable and edge cases, `source_quote` must literally appear in at least
   one of the referenced `source_docs` (case-insensitive substring or normalized
   whitespace match). Cases that fail are dropped.
2. No duplicate questions (case-insensitive normalized).
3. Correct category balance; regenerate only the failing/missing slots (up to 3 rounds).
4. Write evals.json to output_dir.

Failure modes
-------------
- Doc folder empty -> raises ValueError.
- LLM fails to produce valid cases after retries -> logs warning and returns whatever
  valid cases were collected.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from pydantic import BaseModel, Field

from forgeai.llm import LLMCallLog, get_model_for_role
from forgeai.rag import load_document
from forgeai.schemas import EvalCase, EvalCategory, EvalSet, ForgeState

logger = logging.getLogger(__name__)


class _EvalCaseList(BaseModel):
    cases: list[EvalCase] = Field(default_factory=list)


def _normalize_ws(text: str) -> str:
    """Collapse whitespace for quote verification."""
    return re.sub(r"\s+", " ", text).strip().lower()


def _load_all_docs(doc_folder: Path) -> dict[str, str]:
    """Load all supported documents in doc_folder into {filename: text}."""
    supported = {".txt", ".md", ".pdf", ".csv"}
    docs: dict[str, str] = {}
    for p in sorted(doc_folder.iterdir()):
        if p.is_file() and p.suffix.lower() in supported:
            try:
                docs[p.name] = load_document(p)
            except Exception as exc:
                logger.warning("Could not load %s for evalgen: %s", p.name, exc)
    return docs


def validate_eval_case(
    case: EvalCase,
    docs_map: dict[str, str],
    seen_questions: set[str],
) -> tuple[bool, str]:
    """
    Deterministically validate a single EvalCase.

    Returns (is_valid, reason).
    """
    q_norm = _normalize_ws(case.question)
    if not q_norm:
        return False, "Empty question"
    if q_norm in seen_questions:
        return False, f"Duplicate question: {case.question[:50]}"

    if case.category == EvalCategory.OUT_OF_SCOPE:
        if not case.should_refuse:
            return False, "Out-of-scope case must have should_refuse=True"
        return True, "ok"

    # Answerable or Edge
    if case.should_refuse:
        return False, f"{case.category.value} case should have should_refuse=False"

    if not case.expected_facts:
        return False, "Missing expected_facts"

    if not case.source_docs:
        return False, "Missing source_docs"

    if case.category == EvalCategory.EDGE and len(case.source_docs) < 2 and len(docs_map) >= 2:
        # Allow ambiguous single-doc edge cases, but prefer 2-doc if available
        pass

    quote = case.source_quote.strip()
    if len(quote) < 6:
        return False, "source_quote too short (< 6 chars)"

    quote_norm = _normalize_ws(quote)

    # Verify source_docs exist and quote literally appears in at least one
    found_in_doc = False
    for src in case.source_docs:
        if src in docs_map:
            doc_norm = _normalize_ws(docs_map[src])
            if quote_norm in doc_norm:
                found_in_doc = True
                break

    if not found_in_doc:
        # Also check all docs in case filename had minor mismatch, but require exact filename if possible
        return False, f"source_quote '{quote[:40]}...' not found verbatim in {case.source_docs}"

    return True, "ok"


def _build_doc_samples(docs_map: dict[str, str], max_chars_per_doc: int = 2500) -> str:
    """Format document samples for the evalgen prompt."""
    parts: list[str] = []
    for fname, content in docs_map.items():
        snippet = content[:max_chars_per_doc]
        parts.append(f"=== FILE: {fname} ===\n{snippet}")
    return "\n\n".join(parts)


def _generate_category_batch(
    category: EvalCategory,
    count: int,
    agent_name: str,
    requirements_json: str,
    doc_samples: str,
    model: str,
    call_logs: list[LLMCallLog],
    existing_questions: list[str],
) -> list[EvalCase]:
    """Ask LLM to generate `count` cases for a specific category."""
    from forgeai.llm import call_llm, parse_json
    from prompts import render_prompt

    prompt = render_prompt(
        "evalgen",
        agent_name=agent_name,
        requirements_json=requirements_json,
        doc_samples=doc_samples,
        count=count,
        category=category.value,
    )
    if existing_questions:
        prompt += "\n\nDo NOT repeat any of these existing questions:\n" + "\n".join(
            f"- {q}" for q in existing_questions[-15:]
        )

    try:
        raw = call_llm(
            prompt=prompt,
            model=model,
            call_type="eval_gen",
            temperature=0.3,
            max_tokens=min(max(count * 100, 400), 900),
            call_logs=call_logs,
        )
    except Exception as exc:
        logger.warning("Evalgen LLM call failed for %s: %s", category.value, exc)
        return []

    try:
        data = parse_json(raw, call_logs=call_logs)
        if isinstance(data, dict) and "cases" in data:
            items = data["cases"]
        elif isinstance(data, list):
            items = data
        else:
            items = []

        cases: list[EvalCase] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            item.setdefault("category", category.value)
            item.setdefault("id", f"{category.value[:3]}_{len(existing_questions) + idx + 1}")
            if category == EvalCategory.OUT_OF_SCOPE:
                item["should_refuse"] = True
            else:
                item["should_refuse"] = False
            try:
                cases.append(EvalCase.model_validate(item))
            except Exception as exc:
                logger.debug("Skipping invalid eval case item: %s", exc)
        return cases
    except Exception as exc:
        logger.warning("Evalgen JSON parse failed for %s: %s", category.value, exc)
        return []


def run_evalgen(
    state: ForgeState,
    target_counts: dict[EvalCategory, int] | None = None,
) -> ForgeState:
    """
    Node 4: Eval Generator.

    Parameters
    ----------
    state         : ForgeState with requirements, agent_def, doc_folder
    target_counts : optional override for {category: count}

    Returns
    -------
    Updated ForgeState with eval_set populated and written to output_dir/evals.json.
    """
    if state.requirements is None or state.agent_def is None:
        raise ValueError("Evalgen requires requirements and agent_def.")

    doc_folder = Path(state.doc_folder)
    docs_map = _load_all_docs(doc_folder)
    if not docs_map:
        raise ValueError(f"No readable documents in {doc_folder}")

    counts = target_counts or {
        EvalCategory.ANSWERABLE: 12,
        EvalCategory.OUT_OF_SCOPE: 6,
        EvalCategory.EDGE: 6,
    }

    model = get_model_for_role("eval_gen")
    call_logs: list[LLMCallLog] = list(state.llm_call_logs)
    warnings: list[str] = list(state.warnings)

    doc_samples = _build_doc_samples(docs_map)
    req_json = json.dumps(state.requirements.model_dump(exclude={"coverage"}), indent=2)

    valid_cases: list[EvalCase] = []
    seen_questions: set[str] = set()
    used_ids: set[str] = set()

    for category, needed in counts.items():
        collected_for_cat = 0
        for round_idx in range(3):  # up to 3 rounds to fill failing slots
            remaining = needed - collected_for_cat
            if remaining <= 0:
                break

            print(
                f"    [Evalgen] {category.value}: round {round_idx + 1}/3 "
                f"({collected_for_cat}/{needed} valid so far)...",
                flush=True,
            )
            batch = _generate_category_batch(
                category=category,
                count=min(remaining, 6),
                agent_name=state.agent_def.name,
                requirements_json=req_json,
                doc_samples=doc_samples,
                model=model,
                call_logs=call_logs,
                existing_questions=[c.question for c in valid_cases],
            )

            for case in batch:
                if collected_for_cat >= needed:
                    break
                ok, reason = validate_eval_case(case, docs_map, seen_questions)
                if not ok:
                    logger.debug("Dropped eval case (%s): %s", case.id, reason)
                    continue

                # Ensure unique ID
                base_id = f"{category.value[:3]}_{collected_for_cat + 1}"
                cid = case.id if case.id not in used_ids else base_id
                while cid in used_ids:
                    cid = f"{cid}_{round_idx}"
                case = case.model_copy(update={"id": cid})

                used_ids.add(cid)
                seen_questions.add(_normalize_ws(case.question))
                valid_cases.append(case)
                collected_for_cat += 1

        if collected_for_cat < needed:
            warnings.append(
                f"Evalgen: only generated {collected_for_cat}/{needed} valid {category.value} cases."
            )

    eval_set = EvalSet(agent_name=state.agent_def.name, cases=valid_cases)

    if state.output_dir:
        out_dir = Path(state.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        evals_file = out_dir / "evals.json"
        evals_file.write_text(
            eval_set.model_dump_json(indent=2), encoding="utf-8"
        )
        logger.info("EvalSet (%d cases) written to %s", len(valid_cases), evals_file)

    return state.model_copy(
        update={
            "eval_set": eval_set,
            "llm_call_logs": call_logs,
            "warnings": warnings,
        }
    )
