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
- state.eval_set : validated EvalSet with >= 20 cases
  - ~12 answerable (each with expected_facts, source_docs, verbatim source_quote)
  - ~6 out_of_scope (must be refused)
  - ~6 edge (ambiguous phrasing or spanning 2 source_docs)

Deterministic validation
------------------------
1. Code extracts numbered candidate passages from each document (skipping headings
   and very short lines). The LLM picks passage_id(s) and writes question +
   expected_facts; code fills source_quote & source_docs verbatim by construction.
2. `validate_eval_case()` remains as a safety net with normalized matching
   (whitespace, curly vs straight quotes, dashes, case).
3. For out_of_scope cases, deterministic similarity check verifies no document
   passage is highly similar to the question.
4. No duplicate questions (case-insensitive normalized).
5. Regenerate only failing/missing slots with a retry cap; fail loudly if < 20 cases.
6. Write evals.json to output_dir.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from forgeai.llm import LLMCallLog, get_model_for_role
from forgeai.rag import load_document
from forgeai.schemas import EvalCase, EvalCategory, EvalSet, ForgeState

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "must", "to", "of", "in",
    "for", "on", "with", "at", "by", "from", "as", "into", "about",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "many", "much", "any", "all", "and", "or", "but", "if", "not", "no",
    "it", "its", "they", "their", "them", "we", "our", "you", "your",
    "this", "that", "these", "those", "there", "here", "get",
})


@dataclass
class CandidatePassage:
    """A verbatim candidate passage extracted from a source document."""

    passage_id: int
    source_doc: str
    text: str


class _GeneratedCaseItem(BaseModel):
    id: str = ""
    category: str = ""
    question: str
    passage_id: int | None = None
    passage_ids: list[int] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    source_docs: list[str] = Field(default_factory=list)
    source_quote: str = ""
    should_refuse: bool = False


class _GeneratedBatch(BaseModel):
    cases: list[_GeneratedCaseItem] = Field(default_factory=list)


def _normalize_text(text: str) -> str:
    """
    Normalize text for quote verification:
    - curly quotes -> straight quotes
    - em/en dashes -> hyphen
    - collapse whitespace -> single space
    - lowercase & strip
    """
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", text).strip().lower()


def _normalize_ws(text: str) -> str:
    """Alias for normalized comparison."""
    return _normalize_text(text)


def _content_tokens(text: str) -> set[str]:
    """Extract meaningful lowercase tokens excluding stopwords."""
    tokens = re.findall(r"[a-z0-9]+", _normalize_text(text))
    return {t for t in tokens if len(t) > 2 and t not in _STOPWORDS}


def extract_candidate_passages(
    docs_map: dict[str, str],
    min_len: int = 25,
    max_len: int = 320,
) -> list[CandidatePassage]:
    """
    Extract numbered verbatim candidate passages from documents.
    Skips markdown headings, horizontal rules, and very short lines.
    """
    passages: list[CandidatePassage] = []
    pid = 1

    for fname in sorted(docs_map.keys()):
        content = docs_map[fname]
        # Split on newlines first so headings & CSV rows stay separate
        raw_lines = content.splitlines()
        for line in raw_lines:
            stripped = line.strip()
            if not stripped:
                continue
            # Skip markdown headings, rules, table separator rows
            if stripped.startswith("#") or re.fullmatch(r"[-=*_|:\s]+", stripped):
                continue
            # If CSV header line with no digits and short, skip if too short
            if len(stripped) < min_len:
                continue

            # Split long paragraphs into sentences, keeping each sentence verbatim
            if len(stripped) <= max_len:
                passages.append(CandidatePassage(passage_id=pid, source_doc=fname, text=stripped))
                pid += 1
            else:
                # Split on sentence boundaries while keeping verbatim substrings
                sentences = re.split(r"(?<=[.!?])\s+", stripped)
                for sent in sentences:
                    s = sent.strip()
                    if len(s) >= min_len:
                        passages.append(
                            CandidatePassage(
                                passage_id=pid,
                                source_doc=fname,
                                text=s[:max_len],
                            )
                        )
                        pid += 1

    return passages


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


def _is_oos_secretly_answerable(question: str, docs_map: dict[str, str]) -> tuple[bool, str]:
    """
    Deterministically check whether an out_of_scope question is secretly
    answerable by any passage in the documents.

    Returns (is_too_similar, reason).
    """
    q_tokens = _content_tokens(question)
    if not q_tokens:
        return False, ""

    passages = extract_candidate_passages(docs_map, min_len=15)
    for p in passages:
        p_tokens = _content_tokens(p.text)
        if not p_tokens:
            continue
        overlap = q_tokens & p_tokens
        ratio = len(overlap) / len(q_tokens)
        if len(overlap) >= 3 and ratio >= 0.65:
            return (
                True,
                f"out_of_scope question shares {len(overlap)}/{len(q_tokens)} content tokens "
                f"with {p.source_doc} (may be answerable)",
            )
    return False, ""


def validate_eval_case(
    case: EvalCase,
    docs_map: dict[str, str],
    seen_questions: set[str],
) -> tuple[bool, str]:
    """
    Deterministically validate a single EvalCase.

    Returns (is_valid, reason).
    """
    q_norm = _normalize_text(case.question)
    if not q_norm:
        return False, "Empty question"
    if q_norm in seen_questions:
        return False, f"Duplicate question: {case.question[:50]}"

    if case.category == EvalCategory.OUT_OF_SCOPE:
        if not case.should_refuse:
            return False, "Out-of-scope case must have should_refuse=True"
        too_similar, sim_reason = _is_oos_secretly_answerable(case.question, docs_map)
        if too_similar:
            return False, sim_reason
        return True, "ok"

    # Answerable or Edge
    if case.should_refuse:
        return False, f"{case.category.value} case should have should_refuse=False"

    if not case.expected_facts:
        return False, "Missing expected_facts"

    if not case.source_docs:
        return False, "Missing source_docs"

    quote = case.source_quote.strip()
    if len(quote) < 6:
        return False, "source_quote too short (< 6 chars)"

    quote_norm = _normalize_text(quote)

    # Verify source_docs exist and quote literally appears in at least one
    found_in_doc = False
    for src in case.source_docs:
        if src in docs_map:
            doc_norm = _normalize_text(docs_map[src])
            if quote_norm in doc_norm:
                found_in_doc = True
                break

    if not found_in_doc:
        return False, f"source_quote '{quote[:40]}...' not found verbatim in {case.source_docs}"

    return True, "ok"


def _format_numbered_passages(
    passages: list[CandidatePassage],
    max_passages: int = 45,
) -> str:
    """Format numbered passages for the evalgen prompt, balanced across documents."""
    if len(passages) <= max_passages:
        selected = passages
    else:
        # Sample evenly across documents so all files are represented
        by_doc: dict[str, list[CandidatePassage]] = {}
        for p in passages:
            by_doc.setdefault(p.source_doc, []).append(p)
        selected = []
        idx = 0
        while len(selected) < max_passages:
            added = False
            for fname in sorted(by_doc.keys()):
                plist = by_doc[fname]
                if idx < len(plist):
                    selected.append(plist[idx])
                    added = True
                    if len(selected) >= max_passages:
                        break
            if not added:
                break
            idx += 1

    return "\n".join(
        f"[{p.passage_id}] ({p.source_doc}) {p.text}" for p in selected
    )


def _resolve_case_from_item(
    item: dict,
    category: EvalCategory,
    passage_map: dict[int, CandidatePassage],
    default_id: str,
) -> EvalCase | None:
    """
    Convert a raw LLM item dict into an EvalCase.
    If passage_id / passage_ids are provided, fill source_quote and source_docs
    verbatim from passage_map by construction.
    """
    question = str(item.get("question", "")).strip()
    if not question:
        return None

    cid = str(item.get("id") or default_id).strip() or default_id

    if category == EvalCategory.OUT_OF_SCOPE:
        return EvalCase(
            id=cid,
            category=category,
            question=question,
            expected_facts=[],
            source_docs=[],
            source_quote="",
            should_refuse=True,
        )

    # Resolve passage IDs
    pids: list[int] = []
    raw_pids = item.get("passage_ids")
    if isinstance(raw_pids, list):
        for val in raw_pids:
            with contextlib.suppress(TypeError, ValueError):
                pids.append(int(val))
    raw_pid = item.get("passage_id")
    if raw_pid is not None:
        with contextlib.suppress(TypeError, ValueError):
            pid_int = int(raw_pid)
            if pid_int not in pids:
                pids.insert(0, pid_int)

    chosen_passages = [passage_map[p] for p in pids if p in passage_map]

    if chosen_passages:
        source_docs = list(dict.fromkeys(p.source_doc for p in chosen_passages))
        source_quote = chosen_passages[0].text
    else:
        # Backward-compatible fallback if stub/caller supplied source_quote directly
        source_docs = list(item.get("source_docs") or [])
        source_quote = str(item.get("source_quote") or "")

    expected_facts = [
        str(f).strip() for f in (item.get("expected_facts") or []) if str(f).strip()
    ]

    return EvalCase(
        id=cid,
        category=category,
        question=question,
        expected_facts=expected_facts,
        source_docs=source_docs,
        source_quote=source_quote,
        should_refuse=False,
    )


def _generate_category_batch(
    category: EvalCategory,
    count: int,
    agent_name: str,
    requirements_json: str,
    numbered_passages_text: str,
    passage_map: dict[int, CandidatePassage],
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
        numbered_passages=numbered_passages_text,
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
            max_tokens=min(max(count * 350, 1200), 3000),
            json_schema=_GeneratedBatch.model_json_schema(),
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
            default_id = f"{category.value[:3]}_{len(existing_questions) + idx + 1}"
            resolved = _resolve_case_from_item(item, category, passage_map, default_id)
            if resolved is not None:
                cases.append(resolved)
        return cases
    except Exception as exc:
        logger.warning("Evalgen JSON parse failed for %s: %s", category.value, exc)
        return []


def run_evalgen(
    state: ForgeState,
    target_counts: dict[EvalCategory, int] | None = None,
    min_total_cases: int | None = None,
) -> ForgeState:
    """
    Node 4: Eval Generator.

    Parameters
    ----------
    state           : ForgeState with requirements, agent_def, doc_folder
    target_counts   : optional override for {category: count}
    min_total_cases : minimum valid cases required (defaults to 20 when target_counts is None)

    Returns
    -------
    Updated ForgeState with eval_set populated and written to output_dir/evals.json.

    Raises
    ------
    ValueError / RuntimeError if documents missing or < min_total_cases valid cases produced.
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
    required_min = (
        min_total_cases
        if min_total_cases is not None
        else (20 if target_counts is None else sum(counts.values()))
    )

    passages = extract_candidate_passages(docs_map)
    if not passages:
        raise ValueError(f"No candidate passages could be extracted from {doc_folder}")
    passage_map = {p.passage_id: p for p in passages}
    numbered_text = _format_numbered_passages(passages)

    model = get_model_for_role("eval_gen")
    call_logs: list[LLMCallLog] = list(state.llm_call_logs)
    warnings: list[str] = list(state.warnings)

    req_json = json.dumps(state.requirements.model_dump(exclude={"coverage"}), indent=2)

    valid_cases: list[EvalCase] = []
    seen_questions: set[str] = set()
    used_ids: set[str] = set()
    cat_counts: dict[str, int] = {c.value: 0 for c in counts}
    drop_reasons: list[str] = []

    max_rounds_per_cat = 4

    for category, needed in counts.items():
        collected_for_cat = 0
        for round_idx in range(max_rounds_per_cat):
            remaining = needed - collected_for_cat
            if remaining <= 0:
                break

            print(
                f"    [Evalgen] {category.value}: round {round_idx + 1}/{max_rounds_per_cat} "
                f"({collected_for_cat}/{needed} valid so far)...",
                flush=True,
            )
            batch = _generate_category_batch(
                category=category,
                count=min(remaining, 6),
                agent_name=state.agent_def.name,
                requirements_json=req_json,
                numbered_passages_text=numbered_text,
                passage_map=passage_map,
                model=model,
                call_logs=call_logs,
                existing_questions=[c.question for c in valid_cases],
            )

            for case in batch:
                if collected_for_cat >= needed:
                    break
                ok, reason = validate_eval_case(case, docs_map, seen_questions)
                if not ok:
                    drop_reasons.append(f"{category.value}: {reason}")
                    logger.debug("Dropped eval case (%s): %s", case.id, reason)
                    continue

                base_id = f"{category.value[:3]}_{collected_for_cat + 1}"
                cid = case.id if case.id not in used_ids else base_id
                while cid in used_ids:
                    cid = f"{cid}_{round_idx}"
                case = case.model_copy(update={"id": cid})

                used_ids.add(cid)
                seen_questions.add(_normalize_text(case.question))
                valid_cases.append(case)
                collected_for_cat += 1
                cat_counts[category.value] = collected_for_cat

        if collected_for_cat < needed:
            warnings.append(
                f"Evalgen: only generated {collected_for_cat}/{needed} valid {category.value} cases."
            )

    if len(valid_cases) < required_min:
        sample_reasons = "; ".join(drop_reasons[:5]) or "LLM returned empty/invalid batches"
        raise RuntimeError(
            f"Evalgen failed to reach minimum {required_min} valid cases "
            f"(got {len(valid_cases)}). Category counts: {cat_counts}. "
            f"Sample drop reasons: {sample_reasons}"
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
