"""
forgeai/runner_core.py
──────────────────────
Core agent runner shared by:
  - cli/chat.py  (interactive chat loop)
  - judge.py     (eval runner for scoring)

This is the single source of truth for how the agent answers questions.
What is tested is what ships.

Responsibilities
────────────────
1. Load AgentDef from JSON.
2. Build (or reuse) a HybridRetriever for the agent's doc folder.
3. For a question:
   a. Retrieve top-k chunks.
   b. Call attached tools if the question triggers them.
   c. Build a context-augmented prompt.
   d. Call the LLM.
   e. Enforce output contract (citation check, refusal phrase, token cap).
4. Return AgentResponse with answer, sources, chunks, tool calls.

Failure modes
─────────────
- AgentDef missing doc_folder → raises ValueError.
- No documents in folder → raises ValueError (guard should catch this earlier).
- LLM call fails → raises LLMError (caller should handle).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from forgeai.llm import LLMCallLog, call_llm
from forgeai.rag import HybridRetriever, RetrievalResult
from forgeai.schemas import AgentDef, Provider

logger = logging.getLogger(__name__)


# ─────────────────────────── Response type ───────────────────────────────────


@dataclass
class AgentResponse:
    """Full response from one agent + question pair."""

    question: str
    answer: str
    sources: list[str] = field(default_factory=list)      # unique source filenames cited
    retrieved_chunks: list[str] = field(default_factory=list)  # top-k chunk texts
    retrieved_sources: list[str] = field(default_factory=list)  # parallel source list
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    refused: bool = False
    answer_tokens_estimate: int = 0


# ─────────────────────────── Retriever cache ─────────────────────────────────

# Simple module-level cache keyed by (doc_folder, chunk_size, chunk_overlap)
# so rebuilding is avoided when the same agent is queried multiple times
# (e.g. during judge runs).
_retriever_cache: dict[tuple[str, int, int], HybridRetriever] = {}


def get_or_build_retriever(
    agent_def: AgentDef,
    base_dir: Path | None = None,
    skip_dense: bool = False,
) -> HybridRetriever:
    """
    Return a cached HybridRetriever for the agent's doc folder, or build one.

    Parameters
    ----------
    agent_def  : agent definition (uses retrieval config)
    base_dir   : base directory to resolve relative doc_folder paths
    skip_dense : skip dense index (for unit tests without Ollama)
    """
    folder_str = agent_def.doc_folder
    if not folder_str:
        raise ValueError("agent_def.doc_folder is empty; cannot build retriever.")

    folder = Path(folder_str)
    if not folder.exists() and not folder.is_absolute() and base_dir:
        folder = base_dir / folder
    if not folder.exists():
        raise ValueError(f"doc_folder does not exist: {folder}")

    cfg = agent_def.retrieval
    cache_key = (str(folder), cfg.chunk_size, cfg.chunk_overlap)

    if cache_key in _retriever_cache:
        return _retriever_cache[cache_key]

    retriever = HybridRetriever.from_folder(
        folder,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        rrf_k=cfg.rrf_k,
        skip_dense=skip_dense,
    )
    _retriever_cache[cache_key] = retriever
    logger.info("Built retriever for %s (%d chunks)", folder, len(retriever.chunks))
    return retriever


def clear_retriever_cache() -> None:
    """Clear the retriever cache (useful when agent config changes mid-run)."""
    _retriever_cache.clear()


# ─────────────────────────── Tool runner ─────────────────────────────────────


def _extract_csv_filters(question: str, csv_path: Path) -> list[dict[str, str]]:
    """
    Deterministically extract candidate {column: value} filters from `question`
    against a CSV file's columns and values (part numbers, SKUs, item names,
    supplier names, etc.).
    """
    import csv as _csv

    if not csv_path.exists() or csv_path.suffix.lower() != ".csv":
        return []

    q_lower = question.lower()
    # Regex for part-number / SKU-like tokens in the question
    code_candidates = set(
        re.findall(r"\b[A-Za-z0-9]{1,8}(?:[-_][A-Za-z0-9]{1,10})+\b", question)
    )
    code_candidates_lower = {c.lower() for c in code_candidates}

    matched_filters: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        reader = _csv.DictReader(fh)
        if not reader.fieldnames:
            return []
        for row in reader:
            for col, raw_val in row.items():
                val = (raw_val or "").strip()
                if len(val) < 3:
                    continue
                val_lower = val.lower()
                # Match either regex-extracted part/SKU code or direct mention of cell value
                is_code_match = val_lower in code_candidates_lower
                is_phrase_match = (
                    len(val_lower) >= 4
                    and re.search(rf"(?<!\w){re.escape(val_lower)}(?!\w)", q_lower) is not None
                )
                if is_code_match or is_phrase_match:
                    key = (col, val)
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        matched_filters.append({col: val})

    return matched_filters


def _resolve_doc_folder(agent_def: AgentDef, base_dir: Path | None = None) -> Path | None:
    """Resolve agent_def.doc_folder directly or against optional base_dir."""
    if not agent_def.doc_folder:
        return None
    folder = Path(agent_def.doc_folder)
    if folder.exists():
        return folder
    if not folder.is_absolute() and base_dir is not None:
        candidate = base_dir / folder
        if candidate.exists():
            return candidate
    return None


def _try_run_tools(
    question: str,
    agent_def: AgentDef,
    base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Heuristic tool invocation: check if the question text signals any
    attached tool and run it. Never calls a tool not in agent_def.tools.

    Returns list of {tool, result, ...} dicts to append to context.
    """
    from forgeai.tools.registry import call_tool

    tool_results: list[dict[str, Any]] = []
    q_lower = question.lower()

    for tool_name in agent_def.tools:
        try:
            if tool_name == "current_date" and any(
                kw in q_lower for kw in ("today", "date", "current date", "what day")
            ):
                result = call_tool("current_date")
                tool_results.append({"tool": "current_date", "result": result})

            elif tool_name == "calculator":
                # Look for a simple arithmetic expression in the question
                match = re.search(r"[\d\s\+\-\*\/\(\)\^\.]+", question)
                if match and any(op in match.group() for op in "+-*/"):
                    expr = match.group().strip()
                    try:
                        result = call_tool("calculator", expression=expr)
                        tool_results.append({"tool": "calculator", "expression": expr, "result": result})
                    except (ValueError, KeyError):
                        pass  # not a valid expression, skip

            elif tool_name == "csv_lookup":
                doc_folder = _resolve_doc_folder(agent_def, base_dir=base_dir)
                if doc_folder is not None:
                    for csv_path in sorted(doc_folder.glob("*.csv")):
                        filters_list = _extract_csv_filters(question, csv_path)
                        collected_rows: list[dict[str, str]] = []
                        seen_rows: set[tuple[tuple[str, str], ...]] = set()
                        for flt in filters_list[:5]:
                            rows = call_tool(
                                "csv_lookup",
                                filepath=str(csv_path),
                                filters=flt,
                                max_rows=10,
                            )
                            for r in rows:
                                sig = tuple(sorted(r.items()))
                                if sig not in seen_rows:
                                    seen_rows.add(sig)
                                    collected_rows.append(r)
                        if collected_rows:
                            tool_results.append(
                                {
                                    "tool": "csv_lookup",
                                    "source_tag": "[tool:csv_lookup]",
                                    "csv_file": csv_path.name,
                                    "filters": filters_list[:5],
                                    "result": json.dumps(collected_rows),
                                }
                            )

        except Exception as exc:
            logger.warning("Tool %s failed: %s", tool_name, exc)

    return tool_results


# ─────────────────────────── Context builder ─────────────────────────────────


def _build_context(
    retrieved: list[RetrievalResult],
    tool_results: list[dict[str, Any]],
) -> str:
    """Build the context string injected into the agent's prompt."""
    parts: list[str] = []

    if retrieved:
        parts.append("=== Retrieved Context ===")
        for i, r in enumerate(retrieved, 1):
            parts.append(
                f"[{i}] Source: {r.chunk.source_doc}\n{r.chunk.text}"
            )

    if tool_results:
        parts.append("=== Tool Results ===")
        for tr in tool_results:
            tool_name = tr.get("tool", "unknown")
            tag = tr.get("source_tag") or f"[tool:{tool_name}]"
            result = tr.get("result", "")
            parts.append(f"{tag} {result}")

    return "\n\n".join(parts)


# ─────────────────────────── Refusal check ───────────────────────────────────


def _is_refusal(text: str, refusal_phrase: str) -> bool:
    """
    Check if the agent's answer is a refusal.

    Uses the configured refusal phrase plus common refusal patterns.
    """
    text_lower = text.lower()
    patterns = [
        refusal_phrase.lower(),
        "i don't have information",
        "i do not have information",
        "not in the available documents",
        "cannot find",
        "i cannot answer",
        "outside my knowledge",
        "not covered",
    ]
    return any(p in text_lower for p in patterns)


# ─────────────────────────── Citation extractor ──────────────────────────────


def _extract_citations(answer: str, available_sources: list[str]) -> list[str]:
    """
    Extract filenames cited in the answer.

    Returns list of unique source filenames that appear in the answer text.
    """
    cited: list[str] = []
    for src in available_sources:
        # Match exact filename or filename without extension
        base = Path(src).stem
        if src in answer or base in answer:
            if src not in cited:
                cited.append(src)
    return cited


# ─────────────────────────── Main runner ─────────────────────────────────────


def run_agent(
    question: str,
    agent_def: AgentDef,
    retriever: HybridRetriever | None = None,
    base_dir: Path | None = None,
    call_logs: list[LLMCallLog] | None = None,
    provider: Provider | None = None,
    skip_dense: bool = False,
) -> AgentResponse:
    """
    Run an agent on a single question.

    Parameters
    ----------
    question   : user question
    agent_def  : declarative agent spec
    retriever  : pre-built retriever (optional; built from agent_def if None)
    base_dir   : base dir to resolve relative doc_folder
    call_logs  : LLM call log list to append to
    provider   : LLM provider override
    skip_dense : skip dense indexing (tests)

    Returns
    -------
    AgentResponse with answer, citations, retrieved chunks, etc.

    Raises
    ------
    LLMError on irrecoverable LLM failure.
    ValueError if doc_folder is missing.
    """
    # 1. Get or build retriever
    if retriever is None:
        retriever = get_or_build_retriever(agent_def, base_dir, skip_dense=skip_dense)

    cfg = agent_def.retrieval
    contract = agent_def.output_contract

    # 2. Retrieve chunks
    retrieved = retriever.retrieve(question, top_k=cfg.top_k, mode=cfg.mode)

    # 3. Try tools
    tool_results = _try_run_tools(question, agent_def, base_dir=base_dir)

    # 4. Build context
    context = _build_context(retrieved, tool_results)

    # 5. Build prompt
    prompt = (
        f"Question: {question}\n\n"
        f"{context}\n\n"
        f"Answer concisely in under {contract.max_answer_tokens} tokens. "
        f"Cite the source file name when you use information from the retrieved context. "
        f"If the answer is not in the retrieved context, respond with: "
        f'"{contract.refusal_phrase}"'
    )

    # 6. Call LLM (resolve Ollama-tagged models if running on a cloud provider)
    from forgeai.llm import _get_provider, get_model_for_role
    from forgeai.schemas import Provider

    active_provider = provider or _get_provider()
    run_model = agent_def.model
    if active_provider != Provider.OLLAMA and (not run_model or ":" in run_model):
        run_model = get_model_for_role("agent", provider=active_provider)

    answer = call_llm(
        prompt=prompt,
        model=run_model,
        call_type="agent_answer",
        system=agent_def.system_prompt,
        temperature=0.1,
        max_tokens=contract.max_answer_tokens,
        provider=provider,
        call_logs=call_logs,
    )

    # 7. Post-process
    answer = answer.strip()
    refused = _is_refusal(answer, contract.refusal_phrase)

    retrieved_chunks = [r.chunk.text for r in retrieved]
    retrieved_sources = [r.chunk.source_doc for r in retrieved]
    for tr in tool_results:
        tag = tr.get("source_tag") or f"[tool:{tr.get('tool', 'unknown')}]"
        retrieved_chunks.append(f"{tag} {tr.get('result', '')}")
        if tr.get("csv_file"):
            retrieved_sources.append(str(tr["csv_file"]))
        retrieved_sources.append(tag)

    available_sources = list(dict.fromkeys(retrieved_sources))
    citations = _extract_citations(answer, available_sources)

    return AgentResponse(
        question=question,
        answer=answer,
        sources=citations,
        retrieved_chunks=retrieved_chunks,
        retrieved_sources=retrieved_sources,
        tool_calls=tool_results,
        refused=refused,
        answer_tokens_estimate=len(answer.split()),
    )


# ─────────────────────────── Load agent from JSON ────────────────────────────


def load_agent_def(path: Path) -> AgentDef:
    """
    Load an AgentDef from a JSON file.

    Raises
    ------
    FileNotFoundError, ValidationError, json.JSONDecodeError
    """
    from pydantic import ValidationError

    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        return AgentDef.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Invalid agent.json at {path}: {exc}") from exc
