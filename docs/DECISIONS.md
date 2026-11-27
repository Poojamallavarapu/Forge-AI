# ForgeAI – Design Decisions

This file records every non-obvious decision made during development, the trade-off considered, and the alternative rejected. It is updated after each phase.

---

## D-001 · LangGraph with fixed stage order

**Decision:** Use LangGraph with a fully fixed node order (`intake → guard → generator → evalgen → judge → critic → report`). The LLM decides only at specific points (clarifying questions, patch proposals); all routing is deterministic.

**Why:** Fixed stages make the pipeline auditable, testable, and debuggable. Free-form LLM routing is unpredictable on small local models. Each node can be unit-tested in isolation.

**Alternative rejected:** Agent-driven routing (e.g. ReAct loop deciding what to do next). Rejected because small 7B models are unreliable routers and the stage sequence is logically determined by the problem.

---

## D-002 · Hybrid retrieval (BM25 + dense + RRF)

**Decision:** Use Reciprocal Rank Fusion of BM25 (`rank_bm25`) and dense FAISS embeddings (`nomic-embed-text`).

**Why:** BM25 catches exact keyword matches (e.g. part numbers like "A-7832-BRG") that dense embeddings miss. Dense search catches semantic similarity. RRF is parameter-light and works well without tuning.

**Formula:** `score(d) = Σ 1 / (60 + rank(d))` summed over both ranked lists.

**Alternative rejected:** Dense-only retrieval (misses exact part numbers). BM25-only (misses paraphrased questions).

---

## D-003 · Different model family for the judge

**Decision:** Agent uses `qwen2.5:7b`; judge uses `llama3.1:8b` (different family).

**Why:** Self-preference bias — a model tends to score outputs from the same model family higher regardless of quality. Using a different family reduces this systematic bias.

**Alternative rejected:** Same model for both. Rejected because the bias would inflate scores and undermine eval reliability.

---

## D-004 · Deterministic checks first, LLM judge only for gray cases

**Decision:** Most judge verdicts are resolved by deterministic code (string match, citation verification, refusal detection). LLM judge is invoked only for cases the code cannot settle.

**Why:** Deterministic checks are fast (no model load), reproducible, and auditable. LLM judgment is expensive on CPU-only hardware and introduces variance.

**Trade-off:** Some edge cases that require semantic judgment may be wrongly marked uncertain. This is surfaced in the report.

---

## D-005 · AST-based calculator (no eval)

**Decision:** The calculator tool uses Python's `ast.parse` and a whitelist of allowed AST node types instead of `eval()`.

**Why:** `eval()` is a remote code execution risk. The AST approach limits execution to arithmetic operations only.

**Alternative rejected:** `eval()` with a restricted namespace — still exploitable via attribute access.

---

## D-006 · Typed patches, never free-form regeneration

**Decision:** The critic produces `Patch` objects (Pydantic models) that are applied by code. No free-form text edits to the system prompt are allowed.

**Why:** Free-form LLM edits to the agent definition can introduce regressions or completely rewrite the prompt. Typed patches are targeted, auditable, and reversible.

**Trade-off:** Patch vocabulary is limited to 4 types. Some complex failures may need a human to intervene.

---

## D-007 · Single model loaded at a time (Ollama keep_alive)

**Decision:** Use `keep_alive: 10m` in Ollama calls to avoid repeated model loads. Load agent model, unload when judge is needed, etc.

**Why:** CPU-only machine with 16 GB RAM cannot hold two 7B/8B models in memory simultaneously.

**Trade-off:** Sequential model switching adds latency between pipeline stages.

---

## D-008 · SQLite for persistence

**Decision:** Use SQLite (via SQLAlchemy + Alembic) rather than PostgreSQL or a document store.

**Why:** No external service dependencies. ForgeAI is a local dev tool; SQLite is sufficient for tracking runs, iterations, and scores.

**Alternative rejected:** PostgreSQL — adds setup complexity for no benefit in a local tool.

---

## D-009 · Source quote verbatim verification

**Decision:** Eval cases are dropped during generation if `source_quote` does not literally appear in the source document. No fuzzy matching for this check.

**Why:** Fuzzy quote verification defeats the purpose — if the quote is paraphrased, the judge's grounding check is undermined. Strict literal matching ensures eval integrity.

**Trade-off:** Some valid cases may be dropped if the LLM paraphrases. The generator is prompted to use verbatim text.

---

## D-010 · Max 5 clarifying questions enforced in code

**Decision:** Even if the LLM proposes more than 5 questions, the code truncates to 5 before displaying to the user.

**Why:** More questions slow down the pipeline and annoy users. 5 questions cover the most critical ambiguities.

**Implementation:** `questions = questions[:5]` applied after parsing the LLM response.

---

## D-011 · Position-bias defence in judge

**Decision:** For LLM-judged cases, the judge evaluates the answer twice with the reference order swapped. If the two verdicts disagree, the case is marked `uncertain` rather than taking the worse verdict.

**Why:** LLM judges are known to favour the first presented option. Swapping and requiring agreement neutralises this bias.

**Trade-off:** Doubles the LLM calls for gray cases. Acceptable because gray cases are a minority.

---

## D-012 · Passage-ID eval generation (verbatim by construction)

**Decision:** Instead of asking the LLM to copy `source_quote` verbatim, Python extracts numbered candidate passages from the documents and passes them to the LLM. The LLM selects a `passage_id` and writes only `question` + `expected_facts`; Python fills `source_quote` verbatim from the chosen passage, then validates `out_of_scope` cases deterministically for low similarity to all passages.

**Why:** Small 7B models frequently paraphrase quotes slightly, causing 0% valid answerable cases in live runs. Verbatim-by-construction guarantees grounding integrity while regenerating only failed slots.

---

## D-013 · Two separate Streamlit UIs over HTTP-only FastAPI

**Decision:** Keep `ui/app_user.py` (clean end-user product portal) and `ui/app.py` (full developer/reviewer dashboard) as separate entry points, both talking strictly to FastAPI via `ui/api_client.py` with zero imports from `forgeai/`.

**Why:** End users want a clean brief-to-agent experience without internal JSON, chunk dumps, or stage debug logs, while engineers/reviewers need full auditability. Strict HTTP separation allows swapping the frontend without touching pipeline code.

---

## D-014 · Provider-aware model mapping & local embedding fallback

**Decision:** `get_model_for_role(role, provider)` maps roles to provider-appropriate models (`ollama`: `qwen2.5:7b` / `llama3.1:8b`; `groq`: `llama-3.1-8b-instant` / `llama-3.3-70b-versatile`; `gemini`: `gemini-2.0-flash`). When `provider != "ollama"`, `embed_texts()` uses local `sentence-transformers` (`all-MiniLM-L6-v2`).

**Why:** Allows ForgeAI to run both 100% offline on local Ollama and fast (~3–5 min) on free-tier cloud hosting (Hugging Face Spaces) without requiring a GPU or Ollama daemon.

---

*Last updated: Phase 2 (UI, Docker, Multi-Provider & Demos)*
