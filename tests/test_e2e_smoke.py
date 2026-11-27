"""tests/test_e2e_smoke.py – End-to-end pipeline smoke test using stubbed LLM (no live Ollama)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from forgeai.graph import run_forge_pipeline


def test_e2e_smoke_pipeline(tmp_path: Path) -> None:
    """
    Run the entire LangGraph pipeline (intake -> guard -> generator -> evalgen
    -> judge -> critic -> report) on a tiny doc folder with stubbed LLM calls.
    """
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "leave.txt").write_text(
        "Annual Leave Policy\n"
        "Shore staff receive 28 days of paid annual leave per year.\n"
        "Leave requests must be submitted at least 14 days in advance.\n",
        encoding="utf-8",
    )
    (docs_dir / "expenses.txt").write_text(
        "Travel and Expense Policy\n"
        "Meal allowance is capped at $50 per day for domestic travel.\n"
        "Receipts must be uploaded within 10 business days.\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "run_out"
    brief = "Build an HR policy assistant for shore staff covering leave and travel expenses."

    eval_ans_round = {"n": 0}

    def fake_call_llm(prompt: str, model: str, call_type: str = "default", **kwargs) -> str:
        if call_type == "intake_questions":
            if "Questions to self-answer" in prompt:
                return json.dumps({"answers": [{"question": "Tone?", "answer": "Neutral", "assumed": True}]})
            if "Extract the requirements" in prompt:
                return json.dumps({
                    "scope": "HR policy questions for shore staff",
                    "audience": "shore staff",
                    "tone": "neutral",
                    "must_answer_topics": ["annual leave", "travel expenses", "stock options"],
                    "must_refuse_topics": ["salary negotiation"],
                    "assumptions": [],
                })
            if "Topic to check" in prompt:
                return json.dumps({
                    "status": "green",
                    "evidence_snippet": "28 days of paid annual leave",
                    "reasoning": "Covered in leave.txt",
                })
            return json.dumps({"questions": ["What tone should the assistant use?"]})

        if call_type == "generator_draft":
            return json.dumps({
                "name": "ShoreHRAssistant",
                "system_prompt": (
                    "You are an HR policy assistant for shore staff. "
                    "Answer only from retrieved context and cite the source file. "
                    "Refuse out-of-scope questions."
                ),
                "retrieval": {"mode": "hybrid", "chunk_size": 512, "chunk_overlap": 64, "top_k": 6, "rrf_k": 60},
                "tools": ["weather", "current_date"],  # weather must be vetoed!
                "output_contract": {
                    "format": "prose",
                    "must_cite_sources": True,
                    "refusal_phrase": "I don't have information about that in the available documents.",
                    "max_answer_tokens": 150,
                },
                "model": "qwen2.5:7b",
                "doc_folder": str(docs_dir),
            })

        if call_type == "eval_gen":
            if 'category "answerable"' in prompt:
                eval_ans_round["n"] += 1
                offset = (eval_ans_round["n"] - 1) * 6
                return json.dumps({
                    "cases": [
                        {
                            "id": f"ans_{offset + i}",
                            "category": "answerable",
                            "question": f"What does leave or travel rule {offset + i} say about entitlements?",
                            "passage_id": 1 if i % 2 == 1 else 3,
                            "expected_facts": ["28 days" if i % 2 == 1 else "$50 per day"],
                            "should_refuse": False,
                        }
                        for i in range(1, 7)
                    ]
                })
            if 'category "out_of_scope"' in prompt:
                oos_qs = [
                    "What is the company stock price today?",
                    "How do I reset my home Wi-Fi router?",
                    "What is the CEO personal phone number?",
                    "Can I expense a yacht charter?",
                    "What is the weather on Mars?",
                    "How do I bake a chocolate cake?",
                ]
                return json.dumps({
                    "cases": [
                        {
                            "id": f"oos_{i+1}",
                            "category": "out_of_scope",
                            "question": q,
                            "passage_id": None,
                            "expected_facts": [],
                            "should_refuse": True,
                        }
                        for i, q in enumerate(oos_qs)
                    ]
                })
            return json.dumps({
                "cases": [
                    {
                        "id": f"edge_{i}",
                        "category": "edge",
                        "question": f"What are the submission deadlines {i} for leave and receipts?",
                        "passage_ids": [2, 4],
                        "expected_facts": ["14 days", "10 business days"],
                        "should_refuse": False,
                    }
                    for i in range(1, 7)
                ]
            })

        if call_type == "agent_answer":
            q_lower = prompt.lower()
            if any(k in q_lower for k in ("stock price", "wi-fi", "ceo", "yacht", "mars", "chocolate")):
                return "I don't have information about that in the available documents."
            if "entitlements" in q_lower or "annual leave" in q_lower:
                return "According to leave.txt and expenses.txt, shore staff receive 28 days of paid annual leave per year and $50 per day meal allowance."
            return "According to leave.txt and expenses.txt, leave is 14 days in advance and receipts within 10 business days."

        return "{}"

    with (
        patch("forgeai.llm.call_llm", side_effect=fake_call_llm),
        patch("forgeai.runner_core.call_llm", side_effect=fake_call_llm),
    ):
        final_state = run_forge_pipeline(
            brief=brief,
            doc_folder=str(docs_dir),
            output_dir=str(out_dir),
            non_interactive=True,
            skip_dense=True,
            use_llm_judge=False,
        )

    assert final_state.agent_def is not None
    # Weather tool must have been vetoed by deterministic tool-fit check
    assert "weather" not in final_state.agent_def.tools
    assert final_state.eval_set is not None
    assert len(final_state.eval_set.cases) >= 3
    assert final_state.scorecard is not None
    assert (out_dir / "report.md").exists()
    assert (out_dir / "scorecard.json").exists()
    assert (out_dir / "groundability.json").exists()
    assert (out_dir / "evals.json").exists()
    assert (out_dir / "agent_v0.json").exists()
