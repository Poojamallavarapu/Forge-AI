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
    if not folder.is_absolute() and base_dir:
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


def _try_run_tools(
    question: str,
    agent_def: AgentDef,
) -> list[dict[str, Any]]:
    """
    Heuristic tool invocation: check if the question text signals any
    attached tool and run it.

    Returns list of {tool_name, result_text} dicts to append to context.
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
            result = tr.get("result", "")
            parts.append(f"[{tool_name}] {result}")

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
    tool_results = _try_run_tools(question, agent_def)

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

    # 6. Call LLM
    answer = call_llm(
        prompt=prompt,
        model=agent_def.model,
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

    available_sources = list({r.chunk.source_doc for r in retrieved})
    citations = _extract_citations(answer, available_sources)

    return AgentResponse(
        question=question,
        answer=answer,
        sources=citations,
        retrieved_chunks=[r.chunk.text for r in retrieved],
        retrieved_sources=[r.chunk.source_doc for r in retrieved],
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
