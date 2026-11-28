"""
forgeai/schemas.py
──────────────────
All Pydantic v2 data-models used across the pipeline.

Design rule: every node reads typed input and writes typed output.
Nothing passes as a plain dict between nodes.
"""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

# ─────────────────────────── Enumerations ────────────────────────────────────


class CoverageStatus(str, enum.Enum):
    """Groundability guard coverage result per topic."""

    GREEN = "green"   # clearly covered by docs
    YELLOW = "yellow" # partially covered
    RED = "red"       # not supported


class EvalCategory(str, enum.Enum):
    """Category of an evaluation case."""

    ANSWERABLE = "answerable"
    OUT_OF_SCOPE = "out_of_scope"
    EDGE = "edge"


class FailureClass(str, enum.Enum):
    """Critic failure classification."""

    RETRIEVAL_MISS = "retrieval_miss"
    PROMPT_DEFECT = "prompt_defect"
    HALLUCINATION = "hallucination"
    WRONG_REFUSAL = "wrong_refusal"


class PatchType(str, enum.Enum):
    """Type of targeted patch the critic applies."""

    ADJUST_RETRIEVAL = "adjust_retrieval"
    APPEND_PROMPT_RULE = "append_prompt_rule"
    TIGHTEN_CITATION = "tighten_citation"
    LOOSEN_REFUSAL = "loosen_refusal"


class Provider(str, enum.Enum):
    """LLM provider switch."""

    OLLAMA = "ollama"
    GROQ = "groq"
    GEMINI = "gemini"
    HUGGINGFACE = "huggingface"


# ─────────────────────────── Retrieval config ────────────────────────────────


class RetrievalConfig(BaseModel):
    """Declarative retrieval configuration baked into an AgentDef."""

    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    chunk_size: int = Field(512, ge=64, le=4096)
    chunk_overlap: int = Field(64, ge=0, le=512)
    top_k: int = Field(6, ge=1, le=20)
    rrf_k: int = Field(60, ge=1, le=200)


# ─────────────────────────── Output contract ─────────────────────────────────


class OutputContract(BaseModel):
    """Rules the agent must follow when producing answers."""

    format: Literal["prose", "bullet", "structured"] = "prose"
    must_cite_sources: bool = True
    refusal_phrase: str = "I don't have information about that in the available documents."
    max_answer_tokens: int = Field(150, ge=20, le=2000)


# ─────────────────────────── Tool definition ─────────────────────────────────


class ToolDef(BaseModel):
    """Registry entry for a tool that can be attached to an agent."""

    name: str
    description: str
    parameters_schema: dict[str, Any] = Field(default_factory=dict)
    when_to_use: str = ""


# ─────────────────────────── Requirements ────────────────────────────────────


class TopicCoverage(BaseModel):
    """Coverage record for a single must-answer topic."""

    topic: str
    status: CoverageStatus
    best_chunk_score: float = 0.0
    evidence_snippet: str = ""
    unsupported: bool = False


class Requirements(BaseModel):
    """
    Output of Node 1 (Intake) enriched by Node 2 (Guard).

    scope           – what the agent should handle
    audience        – who will use the agent
    tone            – formal, friendly, neutral, …
    must_answer_topics  – list of topics the docs must support
    must_refuse_topics  – list of topics the agent must refuse
    assumptions     – decisions the LLM made in --non-interactive mode
    coverage        – per-topic groundability results (added by Node 2)
    """

    scope: str
    audience: str
    tone: str = "neutral"
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    coverage: list[TopicCoverage] = Field(default_factory=list)

    @field_validator("must_answer_topics", "must_refuse_topics")
    @classmethod
    def deduplicate(cls, v: list[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for item in v:
            key = item.strip().lower()
            if key not in seen:
                seen.add(key)
                result.append(item.strip())
        return result


# ─────────────────────────── Agent definition ────────────────────────────────


class AgentDef(BaseModel):
    """
    Declarative specification of a produced agent.
    This is the central artefact the pipeline creates and refines.
    """

    name: str
    version: int = 1
    system_prompt: str
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: list[str] = Field(default_factory=list)   # names from tool registry
    output_contract: OutputContract = Field(default_factory=OutputContract)
    model: str = "qwen2.5:7b"
    doc_folder: str = ""   # path relative to run output dir; set by forge CLI


# ─────────────────────────── Eval set ────────────────────────────────────────


class EvalCase(BaseModel):
    """
    A single evaluation case.

    source_docs  – one or two filenames; edge cases may span two docs
    source_quote – verbatim text that must literally appear in the source
    """

    id: str
    category: EvalCategory
    question: str
    expected_facts: list[str] = Field(default_factory=list)
    source_docs: list[str] = Field(default_factory=list)
    source_quote: str = ""
    should_refuse: bool = False


class EvalSet(BaseModel):
    """Full evaluation set for one agent."""

    agent_name: str
    cases: list[EvalCase] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.utcnow)

    @model_validator(mode="after")
    def check_case_ids_unique(self) -> EvalSet:
        ids = [c.id for c in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate case IDs in EvalSet")
        return self

    @property
    def answerable_cases(self) -> list[EvalCase]:
        return [c for c in self.cases if c.category == EvalCategory.ANSWERABLE]

    @property
    def out_of_scope_cases(self) -> list[EvalCase]:
        return [c for c in self.cases if c.category == EvalCategory.OUT_OF_SCOPE]

    @property
    def edge_cases(self) -> list[EvalCase]:
        return [c for c in self.cases if c.category == EvalCategory.EDGE]


# ─────────────────────────── Judge output ────────────────────────────────────


class CaseResult(BaseModel):
    """
    Per-case result from Node 5 (Judge).

    checks_fired – names of deterministic checks that resolved this case
    judge_used   – True if the LLM judge was invoked
    confidence   – 0.0–1.0; lowered for uncertain/position-biased cases
    """

    case_id: str
    verdict: Literal["pass", "fail", "uncertain"]
    grounded: bool
    correct: bool
    refused_correctly: bool
    evidence: list[str] = Field(default_factory=list)
    which_checks_fired: list[str] = Field(default_factory=list)
    judge_used: bool = False
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    failure_class: FailureClass | None = None
    agent_answer: str = ""
    retrieved_chunks: list[str] = Field(default_factory=list)


# ─────────────────────────── Critic / Patches ────────────────────────────────


class Patch(BaseModel):
    """
    A single typed patch produced by Node 6 (Critic).
    Applied by code, never free-form text edits.
    """

    patch_type: PatchType
    target_case_ids: list[str] = Field(default_factory=list)
    failure_class: FailureClass

    # Payload (only the relevant field for each patch_type is populated)
    new_top_k: int | None = None
    new_chunk_size: int | None = None
    new_chunk_overlap: int | None = None
    new_rrf_k: int | None = None
    prompt_rule_to_append: str | None = None
    rationale: str = ""


class IterationLog(BaseModel):
    """
    Per-iteration record from Node 6.
    Captures what changed, why, and how scores shifted.
    """

    iteration: int
    patches_applied: list[Patch] = Field(default_factory=list)
    failures_addressed: list[str] = Field(default_factory=list)
    score_before: float
    score_after: float
    regressions_introduced: list[str] = Field(default_factory=list)
    agent_diff: str = ""   # human-readable diff of AgentDef fields
    stopped_early: bool = False
    stop_reason: str = ""


# ─────────────────────────── Scorecard ───────────────────────────────────────


class IterationScore(BaseModel):
    """Scores for one iteration."""

    iteration: int
    total_cases: int
    passed: int
    failed: int
    uncertain: int
    pass_rate: float
    grounded_rate: float
    correct_rate: float
    refused_correctly_rate: float
    provider: str = ""
    model_agent: str = ""
    model_judge: str = ""
    latency_seconds: float = 0.0
    total_tokens: int = 0


class Scorecard(BaseModel):
    """Full scorecard across all iterations."""

    agent_name: str
    iterations: list[IterationScore] = Field(default_factory=list)
    judge_reliable: bool = True
    judge_selftest_passed: bool = True
    final_pass_rate: float = 0.0
    remaining_failures: list[CaseResult] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────── LLM call log ────────────────────────────────────


class LLMCallLog(BaseModel):
    """Record of a single LLM API call, appended to run log."""

    timestamp: datetime = Field(default_factory=datetime.utcnow)
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    call_type: str = ""   # e.g. "intake", "judge", "eval_gen"
    success: bool = True
    repair_attempts: int = 0


# ─────────────────────────── Pipeline state ──────────────────────────────────


class ForgeState(BaseModel):
    """
    LangGraph state object.
    Carries all data through the pipeline nodes.
    Mutable fields are replaced (never mutated in-place) to keep
    LangGraph's snapshot history correct.
    """

    # ── Inputs ──────────────────────────────────────────────────────────────
    brief: str = ""
    doc_folder: str = ""
    output_dir: str = ""
    non_interactive: bool = False

    # ── Node outputs ────────────────────────────────────────────────────────
    requirements: Requirements | None = None
    groundability_path: str = ""   # path to groundability.json

    agent_def: AgentDef | None = None
    eval_set: EvalSet | None = None

    # ── Iteration tracking ──────────────────────────────────────────────────
    iteration: int = 0
    results: list[CaseResult] = Field(default_factory=list)
    iteration_logs: list[IterationLog] = Field(default_factory=list)
    scorecard: Scorecard | None = None

    # ── Budget counters ──────────────────────────────────────────────────────
    total_tokens_used: int = 0
    elapsed_seconds: float = 0.0
    budget_exhausted: bool = False

    # ── Call logs ────────────────────────────────────────────────────────────
    llm_call_logs: list[LLMCallLog] = Field(default_factory=list)

    # ── Errors / warnings ───────────────────────────────────────────────────
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}
