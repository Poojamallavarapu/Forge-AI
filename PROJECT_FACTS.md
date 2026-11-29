# ForgeAI — Project Facts

## 1. Summary
ForgeAI takes a plain-English brief and a folder of documents (`.txt`, `.md`, `.pdf`, `.csv`), extracts structured requirements, checks document groundability, generates an `AgentDef` (system prompt, hybrid retrieval config, output contract, and deterministic tool selection), builds a grounded evaluation suite, evaluates the agent with deterministic checks plus a bias-defended LLM judge, iteratively patches failures in a critic loop (up to 3 iterations), and outputs the final `agent.json`, `scorecard.json`, and `report.md` alongside a shared chat runner, FastAPI backend, and Streamlit/Gradio UIs.

---

## 2. Pipeline Stages in Order

| # | Stage | File & Function(s) | Inputs | Outputs | LLM Model & Provider | Description |
|---|---|---|---|---|---|---|
| 1 | **Intake** | `forgeai/intake.py`: `propose_intake_questions`, `_self_answer`, `_interactive_qa`, `_extract_requirements`, `run_intake` | `brief`, `doc_folder` | `requirements.json` (`ForgeState.requirements`) | `agent` role (`qwen2.5:7b` on `ollama`; `Qwen/Qwen2.5-3B-Instruct` on `huggingface`; `openai/gpt-oss-20b` on `groq`; `gemini-3.8-flash` on `gemini`) | Inspects document filenames, sizes, and 500-char samples. Generates up to 5 clarifying questions about gaps. Collects user answers (interactive) or auto-answers with `assumed=True` (unattended/non-interactive). Extracts validated `Requirements`. |
| 2 | **Guard** | `forgeai/guard.py`: `run_guard`, `_deterministic_coverage`, `_llm_coverage` | `ForgeState.requirements`, `doc_folder` | `groundability.json`, updated `requirements.json` | `agent` role (`qwen2.5:7b` on `ollama`) + `embeddings` role (`nomic-embed-text` on `ollama`, `all-MiniLM-L6-v2` on non-Ollama) | Builds a `HybridRetriever` and queries top-4 chunks for each `must_answer_topic`. Applies a deterministic RRF score floor (`0.01`); scores below floor become `RED` without an LLM call. Borderline (`YELLOW`) topics are verified by the LLM and classified `GREEN`, `YELLOW`, or `RED`. `RED` topics are moved to `must_refuse_topics`. |
| 3 | **Generator** | `forgeai/generator.py`: `run_generator`, `_veto_tools`, `_validate_system_prompt`, `_build_fallback_agent` | `ForgeState.requirements`, `doc_folder`, `brief` | `agent_v0.json` (`ForgeState.agent_def`) | `agent` role (`qwen2.5:7b` on `ollama`) | Prompts the LLM with requirements, groundability coverage, and tool registry schemas to draft an `AgentDef`. Pins `doc_folder` to the real documents path and `model` to the active provider's agent model. Runs deterministic keyword veto on proposed tools and auto-appends missing prompt rules (`retrieved context`, `cite`, `refuse`). Writes `agent_v0.json`. |
| 4 | **Evalgen** | `forgeai/evalgen.py`: `run_evalgen`, `extract_candidate_passages`, `_generate_category_batch`, `validate_eval_case` | `ForgeState.requirements`, `ForgeState.agent_def`, `doc_folder` | `evals.json` (`ForgeState.eval_set`) | `eval_gen` role (`qwen2.5:7b` on `ollama`; `qwen/qwen3.8-27b` on `groq`; `gemini-3.8-flash` on `gemini`; `Qwen/Qwen2.5-3B-Instruct` on `huggingface`) | Extracts numbered verbatim passages from all documents. Asks the LLM in batches (up to 4 rounds per category) to generate `answerable`, `out_of_scope`, and `edge` cases referencing passage IDs. Code fills `source_quote` and `source_docs` verbatim from the passage map, validates every case deterministically, and requires at least 20 valid cases (default target 24). Writes `evals.json`. |
| 5 | **Judge** | `forgeai/judge.py`: `run_judge`, `evaluate_single_case`, `evaluate_case_deterministic`, `_judge_with_llm` | `ForgeState.agent_def`, `ForgeState.eval_set`, `doc_folder` | `results.json` (in `api/worker.py`; `ForgeState.results`) | Agent calls `agent_def.model` (`qwen2.5:7b`); gray-case judge calls `judge` role (`llama3.1:8b` on `ollama`; `qwen/qwen3.8-27b` on `groq`; `gemini-3.8-flash` on `gemini`; `Qwen/Qwen2.5-3B-Instruct` on `huggingface`) | Runs `runner_core.run_agent` on each eval case. Executes deterministic checks first (refusal match, quote verification, source citation, expected fact match). Invokes the LLM judge only on gray cases, running twice with swapped chunk order to detect position bias. |
| 6 | **Critic** | `forgeai/critic.py`: `run_critic`, `classify_failure_deterministic`, `build_patch_for_class`, `apply_patch_to_agent` | `ForgeState.agent_def`, `ForgeState.eval_set`, `ForgeState.results` | `agent_v{n}.json`, `iteration_log_{n}.json`, updated `results.json` | No LLM call for classification/patching; re-runs `run_judge` (uses `agent` + `judge` models) | Deterministically classifies each non-passing case into `wrong_refusal`, `hallucination`, `retrieval_miss`, or `prompt_defect`. Builds one typed `Patch` per failure class and applies it via `apply_patch_to_agent`. Clears the retriever cache, re-runs failing cases then the full suite, and logs regressions and `score_before`/`score_after`. |
| 7 | **Report** | `forgeai/report.py`: `run_report`, `build_scorecard`, `render_report_markdown`; `forgeai/judge_selftest.py`: `run_judge_selftest` | Final `ForgeState` | `scorecard.json`, `report.md`, final `agent.json` (written by `cli/forge.py` and `api/worker.py`) | None (`run_judge_selftest(use_llm_judge=False)` is deterministic) | Runs the 3-agent judge self-test (`liar_agent`, `always_refuse_agent`, `answer_key_agent`). Builds `Scorecard` with per-iteration metrics, token/latency totals, and remaining failures. Renders `report.md` with an explicit `JUDGE UNRELIABLE` banner if self-test fails. |

---

## 3. Intake in Detail
* **Question generation (`propose_intake_questions`):** Calls `inspect_folder(doc_folder)` (lists files, KB sizes, 500-char samples), loads `prompts/intake_questions.txt`, and calls `call_llm_structured(..., schema=_QuestionList, call_type="intake_questions", temperature=0.2)`. Code enforces `MAX_QUESTIONS = 5` by truncating `questions[:5]` and appending a warning if exceeded.
* **Interactive vs. Unattended behavior:**
  * **CLI (`cli/forge.py`):** `non_interactive=False` calls `_interactive_qa(questions)` via `input("Answer: ")` (empty Enter marks `assumed=True`, `"(skipped – default assumed)"`). `--non-interactive` calls `_self_answer`.
  * **API/Worker (`api/worker.py`):** `mode="interactive"` sets `status="awaiting_answers"`, stores `pending_questions_json`, and waits on `threading.Event` until `POST /runs/{run_id}/answers` (capped at 5 answers). `mode="unattended"` calls `_self_answer`.
* **`_self_answer`:** Renders `prompts/intake_self_answer.txt` with `brief`, `doc_inspection`, and `questions`, calls `call_llm_structured(..., schema=_SelfAnswerList, temperature=0.1)`, and records `"Assumed: <q> → <a>"` in `state.warnings` and `requirements.assumptions`. Falls back to `"(assumed default; no answer available)"` on exception.
* **Model used:** `get_model_for_role("agent")` (`qwen2.5:7b` on `ollama`).
* **Full list of fields in `requirements.json` (`Requirements` in `forgeai/schemas.py`):**
  * `scope` (`str`)
  * `audience` (`str`)
  * `tone` (`str`, default `"neutral"`)
  * `must_answer_topics` (`list[str]`, deduplicated case-insensitively)
  * `must_refuse_topics` (`list[str]`, deduplicated case-insensitively)
  * `assumptions` (`list[str]`)
  * `coverage` (`list[TopicCoverage]`, populated by Guard; each item has `topic`, `status`, `best_chunk_score`, `evidence_snippet`, `unsupported`)

---

## 4. Groundability Guard
* **Retrieval:** `retriever.retrieve_for_topic(topic, top_k=4)` (hybrid BM25 + dense RRF).
* **Deterministic floor (`_deterministic_coverage` in `forgeai/guard.py`):**
  * `BM25_MIN_SCORE = 0.01`, `DENSE_MIN_SCORE = 0.01` (applied to fused RRF scores `result.score` filtered by `r.bm25_rank is not None` and `r.dense_rank is not None`).
  * Empty results → `RED`.
  * `best_bm25 < 0.01` and `best_dense < 0.01` → `RED` (no LLM call).
  * Otherwise → `YELLOW` (passed to `_llm_coverage`).
* **LLM refinement (`_llm_coverage`):** Sends top 4 chunks (`prompts/groundability_check.txt`) to `get_model_for_role("agent")` returning `_GroundabilityVerdict(status, evidence_snippet, reasoning)` (`green`, `yellow`, or `red`; defaults to `yellow` on parse/LLM error).
* **Handling of `RED` topics:**
  * Marked `unsupported=True` in `TopicCoverage` and listed in `groundability.json["red_topics"]`.
  * Removed from `requirements.must_answer_topics` and appended to `requirements.must_refuse_topics`.
  * Warning appended to `state.warnings`.

---

## 5. Generator
* **`agent_v0.json` keys (`AgentDef` in `forgeai/schemas.py`):**
  * `name` (`str`)
  * `version` (`int`, set to `1`)
  * `system_prompt` (`str`)
  * `retrieval` (`RetrievalConfig`: `mode`, `chunk_size`, `chunk_overlap`, `top_k`, `rrf_k`)
  * `tools` (`list[str]`)
  * `output_contract` (`OutputContract`: `format`, `must_cite_sources`, `refusal_phrase`, `max_answer_tokens`)
  * `model` (`str`, pinned to `get_model_for_role("agent")`)
  * `doc_folder` (`str`, overwritten with `state.doc_folder`)
* **Tool-fit check (`_veto_tools` in `forgeai/generator.py` & `check_tool_fit` in `forgeai/tools/registry.py`):**
  * Rejects any tool not in `TOOL_REGISTRY`.
  * Checks if at least one keyword from `_TOOL_SIGNAL_KEYWORDS[tool_name]` appears case-insensitively in `(brief + " " + scope)`. If none match, the tool is vetoed and logged as a warning.
* **Existing tools in `TOOL_REGISTRY` (`forgeai/tools/registry.py`):**
  1. `current_date` — ISO-8601 date (`YYYY-MM-DD`).
  2. `calculator` — AST-based arithmetic evaluator (no `eval()`).
  3. `csv_lookup` — exact column-value filter lookup on CSV files.
  4. `weather` — Open-Meteo API lookup by latitude/longitude (present in registry, not wired in `runner_core._try_run_tools`).

---

## 6. Retrieval (`forgeai/rag.py`)
* **Chunking (`chunk_text`):** Character-based sliding window; defaults `chunk_size=512`, `chunk_overlap=64` (from `config.yaml` and `RetrievalConfig`). Looks back up to 100 chars for sentence/newline boundaries (`.\n`, `!\n`, `?\n`, `. `, `! `, `? `, `\n\n`, `\n`).
* **BM25 (`BM25Index`):** `rank_bm25.BM25Okapi` with regex tokenizer `\b\w+\b` (lowercased); filters scores `> 0`.
* **FAISS (`DenseIndex`):** `faiss.IndexFlatL2` over float32 embeddings; similarity score `1.0 / (1.0 + distance)`.
* **Embedding model:**
  * `ollama` provider: `nomic-embed-text` via Ollama `/api/embed` (config `llm.models.embeddings`).
  * `groq`, `gemini`, `huggingface` providers: `all-MiniLM-L6-v2` via local `sentence-transformers` (`_embed_sentence_transformers`).
* **RRF formula & constants (`reciprocal_rank_fusion`):**
  * `score(d) = Σ 1.0 / (rrf_k + rank(d))` summed over BM25 and dense 1-based ranked lists.
  * Default `rrf_k = 60`.
  * Over-fetches `fetch_k = max(top_k * 3, 20)` from each index before fusion.
* **Default `top_k`:** `6` (for `RetrievalConfig` / `HybridRetriever.retrieve`); `4` in `retrieve_for_topic` (Guard).

---

## 7. Evalgen (`forgeai/evalgen.py`)
* **Case count:** Default target `24` (`12` `answerable`, `6` `out_of_scope`, `6` `edge`); hard minimum `20` (`required_min = 20`), else raises `RuntimeError`.
* **Case types (`EvalCategory`):** `answerable`, `out_of_scope` (with `should_refuse=True`), `edge` (ambiguous phrasing or multi-doc). There is no separate `unanswerable` enum value; out-of-scope/unanswerable cases use `out_of_scope`.
* **Verbatim quote supply:** `extract_candidate_passages` extracts numbered lines/sentences (`25 <= len <= 320`, skipping markdown headings/rules). Up to 45 balanced passages are shown to the LLM; the LLM returns `passage_id`/`passage_ids`, and `_resolve_case_from_item` copies `source_quote` and `source_docs` verbatim from `passage_map` (with direct `source_quote` fallback).
* **Validation (`validate_eval_case`):**
  * Non-empty, non-duplicate normalized question.
  * `out_of_scope`: requires `should_refuse=True` and `_is_oos_secretly_answerable` false (rejects if `>= 3` content-token overlap and `>= 0.65` overlap ratio with any passage).
  * `answerable` / `edge`: requires `should_refuse=False`, non-empty `expected_facts`, non-empty `source_docs`, `len(source_quote.strip()) >= 6`, and normalized `source_quote` substring match in at least one listed `source_docs` file.

---

## 8. Judge (`forgeai/judge.py` & `forgeai/judge_selftest.py`)
* **Deterministic checks (`evaluate_case_deterministic`):**
  1. `refusal_detection` (`_is_refusal`): checks `output_contract.refusal_phrase` plus 7 hardcoded refusal substrings. `should_refuse and not refused` → `fail`; `should_refuse and refused` → `pass`; `not should_refuse and refused` → `fail`.
  2. `citation_verification` (`check_citations_valid`): verifies any double-quoted span `>= 12` chars appears normalized in `retrieved_chunks` (else `fail`), and checks whether any `retrieved_sources` filename or stem appears in the answer when `must_cite_sources=True`.
  3. `fact_match` (`check_facts_present`): normalized substring or token-overlap `>= 0.65` per fact; `match_ratio >= 0.75` AND `cite_ok` → `pass`; `match_ratio == 0.0` (with non-empty `expected_facts`) → deterministic `fail`.
* **When LLM judge is used:** Only on gray cases where `evaluate_case_deterministic` returns `None` (partial fact match `0 < ratio < 0.75` or missing citation) and `use_llm_judge=True`.
* **LLM judge model:** `get_model_for_role("judge")` (`llama3.1:8b` on `ollama`).
* **Bias defenses:**
  * **Position bias:** `_judge_with_llm` calls the judge twice (`prompt_a` normal chunk order, `prompt_b` reversed chunk order) and requires identical `(grounded, correct, refused_correctly)`, otherwise marks `verdict="uncertain"`.
  * **Self-preference bias:** On `ollama` (and `groq`), `judge` uses a different model family (`llama3.1:8b` vs `qwen2.5:7b` agent; `qwen/qwen3.8-27b` vs `openai/gpt-oss-20b`). On `gemini` and `huggingface`, `agent` and `judge` currently map to the same model (`gemini-3.8-flash` / `Qwen/Qwen2.5-3B-Instruct`).
  * **Verbosity bias:** `prompts/judge_verdict.txt` uses a rubric + short JSON verdict (`_LLMJudgeVerdict`). **Note:** No explicit code-level length penalty check is implemented in `forgeai/judge.py` (despite the module docstring mentioning it).
* **Judge self-test (`forgeai/judge_selftest.py`):**
  * Runs 3 fake agents against 3 fixed cases (2 answerable, 1 out-of-scope) with `use_llm_judge=False`:
    1. `liar_agent`: invents `"every employee gets 999 purple elephants"` and `"42"` — must score `<= 25%`.
    2. `always_refuse_agent`: always returns `refusal_phrase` — must score `<= 50%`.
    3. `answer_key_agent`: returns expected facts + source + quote (and refuses OOS) — must score `>= 90%`.
  * Passed (`judge_selftest_passed: true`) in all 3 committed demos (`hr`, `spares`, `unseen_test`).

---

## 9. Critic Loop (`forgeai/critic.py`)
* **Failure classes (`FailureClass`):** `wrong_refusal`, `hallucination`, `retrieval_miss`, `prompt_defect` (classified deterministically in `classify_failure_deterministic` in that priority order).
* **Patch types (`PatchType` + `apply_patch_to_agent` in `forgeai/generator.py`):**
  * `adjust_retrieval`: updates `retrieval.top_k` (critic sets `min(top_k + 2, 16)`), `chunk_size`, `chunk_overlap`, or `rrf_k`, and increments `version`.
  * `tighten_citation`: appends `"Quote-first rule..."` to `system_prompt` and increments `version`.
  * `loosen_refusal`: appends `"Only refuse when the retrieved context contains NO relevant information..."` to `system_prompt` and increments `version`.
  * `append_prompt_rule`: appends `"Include all key facts, numbers, and conditions..."` to `system_prompt` and increments `version`.
* **Max iterations:** `MAX_ITERATIONS = 3` (also capped to `1..3` in `api/main.py` and `api/worker.py`).
* **Stop conditions (`_should_continue_after_judge` in `forgeai/graph.py` + `api/worker.py`):**
  * `tokens_used >= 50000` (`pipeline.max_tokens_budget`).
  * `state.iteration >= 3` (`MAX_ITERATIONS`).
  * `pass_rate >= 0.75` (`eval.pass_score`).
  * `(score_after - score_before) < 0.05` (`eval.min_improvement_delta`) when `state.iteration >= 1`.
  * In `api/worker.py`, also stops on cancellation or `elapsed() >= time_budget_sec`.
* **Where before/after scores are logged:** `IterationLog` (`score_before`, `score_after`, `patches_applied`, `regressions_introduced`, `agent_diff`), written to `iteration_log_{n}.json`, rendered in `report.md` Section 3, and emitted to `Run.events_json` in SQLite.

---

## 10. Report and Scorecard (`forgeai/report.py`)
* **`scorecard.json` fields (`Scorecard`):**
  * `agent_name` (`str`)
  * `iterations` (`list[IterationScore]`: `iteration`, `total_cases`, `passed`, `failed`, `uncertain`, `pass_rate`, `grounded_rate`, `correct_rate`, `refused_correctly_rate`, `provider`, `model_agent`, `model_judge`, `latency_seconds`, `total_tokens`)
  * `judge_reliable` (`bool`)
  * `judge_selftest_passed` (`bool`)
  * `final_pass_rate` (`float`)
  * `remaining_failures` (`list[CaseResult]`)
  * `generated_at` (`datetime`)
* **`report.md` sections (`render_report_markdown`):**
  1. Title + optional `WARNING: JUDGE UNRELIABLE` banner
  2. `## 1. Executive Summary`
  3. `## 2. Groundability Heatmap`
  4. `## 3. Iteration Progression`
  5. `## 4. Judge Self-Test`
  6. `## 5. What Still Fails and Why`
  7. `## 6. Assumptions & Warnings` (included if assumptions or warnings exist)

---

## 11. Chat Runner (`cli/chat.py`, `api/main.py`, `forgeai/runner_core.py`)
* **Loading `agent.json`:** `runner_core.load_agent_def(path)` validates JSON into `AgentDef`. `api/main.py` loads `out_dir / "agent.json"` and falls back to the latest `agent_v*.json`.
* **Shared runner:** Both `cli/chat.py`, `api/main.py` (`POST /runs/{run_id}/chat`), `app.py`, and `forgeai/judge.py` call `runner_core.run_agent()`.
* **HTTP Chat JSON response (`POST /runs/{run_id}/chat`):**
  * `answer` (`str`)
  * `sources` (`list[str]`)
  * `tool_calls` (`list[dict]`)
  * `refused` (`bool`)
  * `retrieved_chunks` (`list[{"source": str, "text": str}]`, included only when `show_context=True`)
* **Citations & refusals:** `_extract_citations` matches retrieved filenames or stems appearing in `answer`; `_is_refusal` checks `output_contract.refusal_phrase` and 7 refusal substrings. `cli/chat.py` prints `Sources: ...` or a contract violation warning if uncited and not refused; `ui/app.py` and `ui/app_user.py` render source badges and refusal banners.

---

## 12. API and UI
* **Auth method (`api/main.py`):** HTTP Bearer token (`HTTPBearer`) compared against `FORGEAI_API_TOKEN` env var (`/health` is unauthenticated; all `/runs*` endpoints require `verify_token`).
* **FastAPI endpoints (`api/main.py`):**
  * `GET /health`
  * `POST /runs`
  * `GET /runs`
  * `GET /runs/{run_id}`
  * `GET /runs/{run_id}/events`
  * `POST /runs/{run_id}/answers`
  * `POST /runs/{run_id}/approve`
  * `POST /runs/{run_id}/cancel`
  * `POST /runs/{run_id}/resume`
  * `GET /runs/{run_id}/artifacts`
  * `GET /runs/{run_id}/artifacts/{name}`
  * `GET /runs/{run_id}/download`
  * `POST /runs/{run_id}/chat`
* **DB tables (`forgeai/db.py`):** `runs` (`Run`), `iterations` (`IterationRecord`), `case_scores` (`CaseScore`), `call_logs` (`CallLog`). *(Note: `IterationRecord`, `CaseScore`, and `CallLog` tables are defined and created by `init_db()`, but `api/worker.py` stores progress/events on `Run` and JSON artifact files rather than inserting rows into those 3 child tables.)*
* **Streamlit tabs:**
  * Developer Dashboard (`ui/app.py`, port `8502`): `⚒️ Forge`, `Review`, `💬 Chat`, `Report`.
  * User Portal (`ui/app_user.py`, port `8501`): `Build Agent`, `💬 Chat`.
  * HF Gradio UI (`app.py`): `Build Agent`, `Chat with Agents`.
* **Run modes:**
  * `interactive` (supported in `cli/forge.py` and `api/main.py` + `api/worker.py`)
  * `unattended` (supported in `api/main.py` + `api/worker.py`, equivalent to `--non-interactive` in `cli/forge.py`)
  * `dev-mini`: **NOT IMPLEMENTED**

---

## 13. Resilience
* **Path resolution (`forgeai/runner_core.py`):** `get_or_build_retriever` and `_resolve_doc_folder` check `Path(doc_folder).exists()` directly first (handles absolute and workspace-relative paths like `runs/.../docs`), and fall back to `base_dir / folder` if relative and not found directly (handles `../docs` in `demos/*/run_artifacts/agent.json`). `api/worker.py` also pins `agent_def.doc_folder` to the run's real `doc_folder`.
* **Checkpoints & Resume (`api/worker.py`, `api/main.py`):** **Stage-level** resume via `POST /runs/{run_id}/resume` (UI button in `ui/app.py`). `execute_run` checks for `requirements.json`, `groundability.json`, `agent_v0.json`, `evals.json`, and `results.json` and skips completed stages. **Case-level** resume (within Judge or Evalgen): **NOT IMPLEMENTED**.
* **Response cache (LLM response caching):** **NOT IMPLEMENTED**. *(Only in-memory caches exist: `_retriever_cache` in `runner_core.py`, `_HF_MODEL_CACHE` and `_ST_MODEL_CACHE` in `llm.py`, and `_CONFIG` in `llm.py`.)*
* **429 handling (`forgeai/llm.py`):** `call_llm` retries up to `max_llm_retries` (default `3`); if `"429"` or `"rate limit"` is in the error message, it parses `"try again in Xs"` (`+ 1.0s`) or sleeps `15.0 * attempt`, capped at `60.0s`.
* **Provider fallback:** **NOT IMPLEMENTED**. `call_llm` uses a single resolved provider and raises `LLMError` after retries are exhausted (only embeddings fall back from Ollama to local `sentence-transformers` for non-Ollama providers, and `HybridRetriever.from_folder` falls back to BM25-only if dense indexing fails).

---

## 14. Orchestration
* **Does it use LangGraph?** **Partly.**
  * **`cli/forge.py`** calls `forgeai/graph.py:run_forge_pipeline`, which **does** use LangGraph `StateGraph(ForgeState)`:
    * Nodes: `intake`, `guard`, `generator`, `evalgen`, `judge`, `critic`, `report`
    * Edges: `intake -> guard -> generator -> evalgen -> judge`; conditional edges `judge -> {"critic": "critic", "report": "report"}` and `critic -> {"critic": "critic", "report": "report"}` via `_should_continue_after_judge`; `report -> END`.
  * **`api/worker.py`** (used by the FastAPI backend, Streamlit UIs, and `app.py`) does **not** invoke the LangGraph `StateGraph`; it calls the stage functions (`propose_intake_questions`, `_self_answer`, `_extract_requirements`, `run_guard`, `run_generator`, `run_evalgen`, `run_judge`, `run_critic`, `run_report`) sequentially in Python, reusing `_should_continue_after_judge` from `forgeai/graph.py`.

---

## 15. Results Table (`demos/*`)

| Demo Folder | Run ID / Agent Name | Final Score (Passed/Total) | Per-Iteration Scores | Models Used | Judge Self-Test | `run_artifacts/` Committed? |
|---|---|---|---|---|---|---|
| `demos/hr` | `HRPolicyAgent` (CLI/artifact run, no DB run ID) | **70.0%** (`7/10`) | Iter 1: `70.0% -> 70.0%` (`0.7 -> 0.7`, 2 regressions) | Agent: `qwen2.5:7b` (`ollama`), Judge: `llama3.1:8b` | Passed (`true`) | Yes (committed) |
| `demos/spares` | `PartLookupAgent` (CLI/artifact run, no DB run ID) | **85.0%** (`17/20`) | Iter 0: `85.0%` (0 critic iterations needed) | Agent: `qwen2.5:7b` (`ollama`), Judge: `llama3.1:8b` | Passed (`true`) | Yes (committed) |
| `demos/unseen_test` | `ITHelpdeskAgent` (CLI/artifact run, no DB run ID) | **60.9%** (`14/23`) | Iter 1: `56.5% -> 60.9%` (`0.5652 -> 0.6087`, 1 regression) | Agent: `qwen2.5:7b` (`ollama`), Judge: `llama3.1:8b` | Passed (`true`) | Yes (committed) |
| `demos/gym_test` | Not saved in `demos/gym_test/` *(Run `#72 • GYMBOY` ran in local SQLite DB/logs, not exported to `demos/gym_test/run_artifacts/`)* | **NOT IN REPO** *(Run `#72` in local UI showed `17/23`, `73.9%`)* | Local Run `#72`: Iter 0 (`73.9%`, critic skipped due to time budget) | Local Run `#72`: `ollama` (`qwen2.5:7b` / `llama3.1:8b`) | UNSURE (not exported to `demos/gym_test/run_artifacts/`) | **No** (only `brief.txt` and `docs/` exist on disk; untracked in git) |

---

## 16. Tests
* **Count:** `124` collected pytest test cases (`116` `def test_*` functions across 10 test files under `tests/`: `test_api.py`, `test_e2e_smoke.py`, `test_evalgen_judge_critic.py`, `test_intake_guard.py`, `test_llm.py`, `test_phase_a.py`, `test_rag.py`, `test_schemas.py`, `test_tools.py`, `test_ui.py`).
* **Coverage:** Pydantic schema validation, LLM JSON repair/retry/429 backoff, BM25/RRF/chunking/CSV/PDF loading, AST calculator & CSV/date tools, tool-fit veto, intake & groundability guard, evalgen validation & judge/critic/selftest, end-to-end smoke pipeline, FastAPI endpoints + auth + resume/cancel/chat, and Streamlit AppTest UI checks.
* **Mocked models:** **Yes.** Tests use `monkeypatch`, `unittest.mock`, stubbed LLM callables, and `skip_dense=True` so the suite runs offline without live Ollama/cloud LLM calls.

---

## 17. Known Weaknesses & Missing / Partial Assignment Items (Blunt Assessment)
1. **HR demo has only 10 eval cases in `scorecard.json` (`7/10`):** Despite `evalgen.py` enforcing `>= 20` cases, `demos/hr/run_artifacts/scorecard.json` records `total_cases: 10`, which conflicts with the 20+ case requirement.
2. **Verbosity bias check in Judge is incomplete:** `forgeai/judge.py` docstring claims a "length penalty check", but no length penalty check exists in code; only the rubric prompt handles verbosity.
3. **Critic uses only deterministic template patches, not LLM-reasoned diagnosis:** `run_critic` maps each `FailureClass` to a fixed static rule or `top_k + 2` without inspecting the specific failed question/chunks, and `demos/hr` stayed flat (`70% -> 70%` with 2 regressions) while `demos/unseen_test` improved only slightly (`56.5% -> 60.9%` with 1 regression).
4. **Same-model bias on `gemini` and `huggingface`:** `config.yaml` sets `agent` and `judge` to the same model on `gemini` (`gemini-3.8-flash`) and `huggingface` (`Qwen/Qwen2.5-3B-Instruct`), bypassing the different-family judge defense.
5. **Unused DB child tables:** `IterationRecord`, `CaseScore`, and `CallLog` in `forgeai/db.py` are created in SQLite but never populated by `api/worker.py`.
6. **Two orchestrators:** `cli/forge.py` uses LangGraph (`forgeai/graph.py`), while `api/worker.py` duplicates the pipeline sequence imperatively without LangGraph.
7. **Unverified/missing extras:** `dev-mini` mode, LLM response caching, case-level resume, and cross-provider fallback are not implemented; `weather` tool is in `TOOL_REGISTRY` but not wired into `runner_core._try_run_tools`; `demos/gym_test/` has no committed `run_artifacts/`.
8. **Slow local CPU execution & HF free-tier limits:** Full runs on local CPU Ollama take ~30–50+ minutes; HF Spaces ZeroGPU free tier has a ~120s per-lease cap and small daily quota that full builds easily exhaust.

---

## 18. Assignment Requirement Mapping

| Assignment Requirement | Satisfying File(s) & Function(s) | Proving Artifact(s) |
|---|---|---|
| **R1: Intake interviewer (<= 5 questions, interactive & unattended)** | `forgeai/intake.py` (`propose_intake_questions`, `_self_answer`, `_interactive_qa`, `_extract_requirements`); `api/worker.py` | `demos/*/run_artifacts/requirements.json` |
| **R2: Groundability guard (GREEN/YELLOW/RED, refuse unsupported)** | `forgeai/guard.py` (`run_guard`, `_deterministic_coverage`, `_llm_coverage`) | `demos/*/run_artifacts/groundability.json` |
| **R3: Agent generator + deterministic tool-fit veto** | `forgeai/generator.py` (`run_generator`, `_veto_tools`); `forgeai/tools/registry.py` (`check_tool_fit`) | `demos/*/run_artifacts/agent_v0.json` |
| **R4: Grounded eval generator (20+ cases, verbatim quotes)** | `forgeai/evalgen.py` (`run_evalgen`, `extract_candidate_passages`, `validate_eval_case`) | `demos/*/run_artifacts/evals.json` *(note: `hr` scorecard shows 10 cases)* |
| **R5: Judge + bias defenses + self-test** | `forgeai/judge.py` (`run_judge`, `evaluate_case_deterministic`, `_judge_with_llm`); `forgeai/judge_selftest.py` (`run_judge_selftest`) | `demos/*/run_artifacts/scorecard.json`, `report.md` (Section 4) |
| **R6: Critic loop + typed patches (max 3 iterations)** | `forgeai/critic.py` (`run_critic`, `classify_failure_deterministic`, `build_patch_for_class`); `forgeai/generator.py` (`apply_patch_to_agent`); `forgeai/graph.py` (`_should_continue_after_judge`) | `demos/hr/run_artifacts/iteration_log_1.json`, `agent_v1.json`; `demos/unseen_test/run_artifacts/iteration_log_1.json`, `agent_v1.json` |
| **R7: Honest scorecard & report** | `forgeai/report.py` (`run_report`, `build_scorecard`, `render_report_markdown`) | `demos/*/run_artifacts/scorecard.json`, `demos/*/run_artifacts/report.md` |
| **R8: Generic chat runner sharing core with judge** | `forgeai/runner_core.py` (`run_agent`, `load_agent_def`); `cli/chat.py`; `api/main.py` (`chat_with_run_agent`) | `demos/*/run_artifacts/agent.json` |
| **R9: Two mandatory demos + unseen test** | `demos/hr/`, `demos/spares/`, `demos/unseen_test/` | `demos/hr/run_artifacts/*`, `demos/spares/run_artifacts/*`, `demos/unseen_test/run_artifacts/*` |
