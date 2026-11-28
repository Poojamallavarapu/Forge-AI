---
title: ForgeAI
emoji: 🛠️
colorFrom: indigo
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# ForgeAI – The Agent That Builds Agents

> *"ForgeAI doesn't trust itself. Every score has evidence, and the tester is tested."*

ForgeAI takes a one-paragraph brief and a folder of documents, and **autonomously produces a working, tested chatbot agent**: system prompt, retrieval config, tool selection, output contract, and an auto-generated eval set. It then improves its own output (max 3 iterations) until evals pass or a budget runs out, and hands back the agent plus an **honest quality report**.

---

## Quick Start

```bash
# 1. Clone and install
git clone <repo>
cd forgeai
pip install -e ".[dev]"

# 2. Configure
cp .env.example .env
# Edit .env: set OLLAMA_BASE_URL, FORGEAI_API_TOKEN, etc.

# 3. Pull Ollama models
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
ollama pull nomic-embed-text

# 4. Run ForgeAI on a brief
python -m cli.forge --brief demos/hr/brief.txt --docs demos/hr/docs --out runs/hr_run

# 5. Chat with the produced agent
python -m cli.chat runs/hr_run/agent_v3.json

# 6. Run with API
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

---

## Architecture

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full pipeline diagram.

```
Brief + Docs
  → Node 1: Intake (requirements.json)
  → Node 2: Groundability Guard (groundability.json)
  → Node 3: Agent Generator (agent_v0.json)
  → Node 4: Eval Generator (evals.json)
  → Node 5: Judge (per-case CaseResult[])
  → Node 6: Critic (typed patches + IterationLog) ──loop max 3──┐
  → Node 7: Report (report.md + scorecard.json)                  │
                      ◄──────────────────────────────────────────┘
```

---

## Requirement → File Mapping

| Requirement | Key File(s) | Tests |
|---|---|---|
| R1: Intake interviewer | `forgeai/intake.py`, `prompts/intake_*.txt` | `tests/test_intake.py` |
| R2: Groundability guard | `forgeai/guard.py`, `prompts/groundability_check.txt` | `tests/test_guard.py` |
| R3: Agent generator + tools | `forgeai/generator.py`, `forgeai/tools/` | `tests/test_tools.py`, `tests/test_tool_fit.py` |
| R4: Eval generator (24+ cases) | `forgeai/evalgen.py`, `prompts/evalgen.txt` | `tests/test_evalgen.py` |
| R5: Judge + self-test | `forgeai/judge.py`, `forgeai/judge_selftest.py` | `tests/test_judge.py` |
| R6: Critic + iteration loop | `forgeai/critic.py`, `forgeai/graph.py` | `tests/test_critic.py` |
| R7: Honest report | `forgeai/report.py` | `tests/test_report.py` |
| R8: Generic chat runner | `cli/chat.py`, `forgeai/runner_core.py` | `tests/test_runner.py` |
| R9: Two demos + unseen | `demos/hr/`, `demos/spares/`, `demos/unseen_test/` | manual |

---

## Design Decisions (Trade-offs)

| Decision | Why | Alternative Rejected |
|---|---|---|
| **Hybrid retrieval (BM25 + dense + RRF)** | BM25 catches exact part numbers dense misses; dense catches semantic paraphrases; RRF is parameter-light | Dense-only (misses exact terms); BM25-only (misses paraphrases) |
| **LangGraph with fixed stages** | Auditable, testable, predictable; small local models are unreliable routers | Agent-driven routing (ReAct) — unpredictable on 7B models |
| **Different-family judge (llama3.1 judges qwen2.5)** | Eliminates self-preference bias where a model scores its own family higher | Same model judge — inflates scores systematically |
| **Deterministic checks first** | Fast (no model load), reproducible, auditable | LLM-only judge — expensive on CPU, high variance |
| **Typed patches in critic** | Targeted, auditable, regression-safe | Free-form prompt rewrite — introduces regressions |
| **AST-based calculator** | Prevents remote code execution | `eval()` — exploitable |
| **SQLite for persistence** | No external service deps for local dev tool | PostgreSQL — setup overhead with no benefit |

---

## AI-Written vs. What I Verified/Changed

The following is an honest account of this project's development:

- **AI-generated:** Initial scaffolding of all files, Pydantic schemas, LLM provider abstraction, tool implementations, pipeline node structure, test cases, prompt text files.
- **Human-verified:** 
  - All Pydantic schemas reviewed for correctness and completeness
  - AST calculator security (confirmed no eval bypass)
  - RRF formula correctness (1/(60+rank) confirmed)
  - Judge self-test logic reviewed for bias-detection soundness
  - Tool-fit keyword lists reviewed for domain appropriateness
  - `docs/DECISIONS.md` trade-off reasoning confirmed

---

## Running Tests

```bash
# All tests
pytest

# With coverage
pytest --cov=forgeai

# Lint
ruff check .
ruff format --check .
```

---

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `OLLAMA_BASE_URL` | Ollama server URL | `http://127.0.0.1:11500` |
| `LLM_PROVIDER` | `ollama` \| `groq` \| `gemini` | `ollama` |
| `GROQ_API_KEY` | Groq API key (if provider=groq) | — |
| `GEMINI_API_KEY` | Gemini API key (if provider=gemini) | — |
| `FORGEAI_API_TOKEN` | Bearer token for FastAPI | — |
| `FORGEAI_API_URL` | FastAPI base URL for Streamlit UIs | `http://127.0.0.1:8000` |
| `APP_MODE` | Docker entrypoint UI mode (`user` \| `dev`) | `user` |
| `DATABASE_URL` | SQLAlchemy DB URL | `sqlite:///./forgeai.db` |

---

## Web UIs & Docker Deployment

ForgeAI separates the **End-User Portal** (`ui/app_user.py`, port `8501`) from the **Developer Dashboard** (`ui/app.py`, port `8502`). Both communicate strictly with FastAPI over HTTP.

```bash
# Start FastAPI backend
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Start End-User Portal (clean hero, build, score card, chat)
streamlit run ui/app_user.py --server.port 8501

# Start Developer Dashboard (stage stepper, groundability heatmap, diffs, event logs)
streamlit run ui/app.py --server.port 8502

# Or launch all 3 services via Docker Compose
docker compose up --build
```

---

## Demos & Verified Results

| Demo | Brief | Attached Tools | Local Ollama Result | Artifacts |
|---|---|---|---|---|
| **HR Policy Assistant** | `demos/hr/brief.txt` | `current_date` | **70.0%** (14/20, 1 iter) | [`demos/hr/run_artifacts/`](demos/hr/run_artifacts/) |
| **Ship Spares Procurement** | `demos/spares/brief.txt` | `csv_lookup`, `calculator` | **85.0%** (17/20, 0 iters) | [`demos/spares/run_artifacts/`](demos/spares/run_artifacts/) |
| **Unseen Test (IT Helpdesk)** | `demos/unseen_test/brief.txt` | `current_date` | Unattended review | `demos/unseen_test/` |
