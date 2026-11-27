# ForgeAI – Architecture

## Overview

ForgeAI is a **meta-agent** that builds, evaluates, and improves chatbot agents from a one-paragraph brief and a folder of documents. It is NOT a chatbot itself; it is the factory that produces chatbots.

## Pipeline (LangGraph nodes)

```
Brief + Docs
     │
     ▼
┌─────────────┐
│  Node 1     │  Intake Interviewer
│  intake.py  │  - Reads brief + doc folder
│             │  - LLM proposes ≤5 clarifying questions
│             │  - CLI dialogue OR auto-answer (--non-interactive)
│             │  - Output: requirements.json
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Node 2     │  Groundability Guard
│  guard.py   │  - Hybrid retrieval on each must_answer_topic
│             │  - Deterministic floor + LLM verification
│             │  - Flags RED (unsupported) topics → must_refuse
│             │  - Output: groundability.json
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Node 3     │  Agent Generator
│  generator.py│ - LLM drafts agent.json (system prompt, retrieval,
│             │   tools, output contract)
│             │  - Deterministic tool-fit check vetoes bad tools
│             │  - Output: agent.json (iteration 0)
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Node 4     │  Eval Generator
│  evalgen.py │  - LLM generates 24+ cases from documents
│             │  - Deterministic validation: quote exists, dedup,
│             │    category balance; re-generates failing slots
│             │  - Output: evals.json
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Node 5     │  Judge                    ◄──────────────────────┐
│  judge.py   │  - Runs agent on each eval case (runner_core.py) │
│             │  - Deterministic checks first (most weight)       │
│             │  - LLM judge only for gray cases                  │
│             │  - Position bias defence (swap order, need agree) │
│             │  - Output: per-case CaseResult[]                  │
└──────┬──────┘                                                   │
       │ if score < target AND iteration < 3                      │
       ▼                                                           │
┌─────────────┐                                                   │
│  Node 6     │  Critic / Optimizer                               │
│  critic.py  │  - Classify failures: retrieval_miss|prompt_defect│
│             │    |hallucination|wrong_refusal                    │
│             │  - Apply typed Patch objects (never free-form)    │
│             │  - Re-run only previously-failing cases           │
│             │  - Log IterationLog (diff, before/after, regress) │
│             │  - Max 3 iterations, early-stop on small delta    │
└──────┬──────┘  ──────────────────────────────────────────────► │
       │ when done                                                 │
       ▼
┌─────────────┐
│  Node 7     │  Report Generator
│  report.py  │  - report.md + scorecard.json
│             │  - Per-iteration scorecard, groundability heatmap
│             │  - Judge self-test result
│             │  - "What still fails and why" section
│             │  - Never rounds up or claims 100%
└─────────────┘
       │
       ▼
  run artifacts/
  ├── requirements.json
  ├── groundability.json
  ├── agent_v0.json … agent_v3.json
  ├── evals.json
  ├── iteration_log_1.json … iteration_log_3.json
  ├── scorecard.json
  └── report.md
```

## Module Responsibilities

| File | Responsibility |
|------|----------------|
| `schemas.py` | All Pydantic models (types-as-documentation) |
| `llm.py` | Provider switch, JSON repair, retry, latency logging |
| `rag.py` | Document loaders, chunking, BM25, FAISS, RRF |
| `runner_core.py` | Run an AgentDef against a question (shared by chat + judge) |
| `tools/registry.py` | Tool registry + tool-fit check |
| `tools/implementations.py` | 4 tool implementations |
| `intake.py` | Node 1 |
| `guard.py` | Node 2 |
| `generator.py` | Node 3 |
| `evalgen.py` | Node 4 |
| `judge.py` | Node 5 + self-test |
| `critic.py` | Node 6 |
| `report.py` | Node 7 |
| `graph.py` | LangGraph wiring, budget/early-stop |
| `db.py` | SQLAlchemy ORM |
| `api/main.py` | FastAPI with bearer-token auth |
| `cli/forge.py` | Main CLI entry point |
| `cli/chat.py` | Generic chat runner |

## Key Design Principles

1. **Deterministic first** — LLM is only called where code cannot decide.
2. **Schema-validated everywhere** — every LLM output is Pydantic-validated with repair retries.
3. **Typed patches** — the critic cannot free-form edit the agent; it emits `Patch` objects.
4. **Different-family judge** — anti-self-preference bias.
5. **Honest reporting** — scores are evidence-backed; the report explicitly lists what still fails.
6. **One model at a time** — CPU-only constraint respected via `keep_alive` and sequential calls.
