"""tests/test_phase_a.py – Phase A regression tests (evalgen verbatim, JSON schema, csv_lookup)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from forgeai.evalgen import _normalize_text, run_evalgen, validate_eval_case
from forgeai.llm import LLMJSONError, call_llm_structured, parse_structured
from forgeai.runner_core import _try_run_tools, run_agent
from forgeai.schemas import (
    AgentDef,
    EvalCase,
    EvalCategory,
    ForgeState,
    OutputContract,
    Provider,
    Requirements,
)


def _sample_docs(tmp_path: Path) -> Path:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "leave_policy.md").write_text(
        "# Leave Policy\n"
        "Full-time staff receive 28 days of paid annual leave per calendar year.\n"
        "Up to 5 unused annual leave days may be carried over until March 31.\n"
        "Sick leave allowance is 10 paid days per year with medical certificate after 3 days.\n"
        "Parental leave provides 16 weeks of paid leave for primary caregivers.\n"
        "Bereavement leave grants up to 5 paid days for immediate family members.\n",
        encoding="utf-8",
    )
    (docs_dir / "travel_policy.md").write_text(
        "# Travel Policy\n"
        "Domestic flights under 4 hours must be booked in Economy Class.\n"
        "International flights over 6 hours may use Premium Economy with VP approval.\n"
        "Hotel stays are capped at $220 USD per night in Tier-1 cities.\n"
        "Daily meal reimbursement is capped at $65 USD per day during travel.\n"
        "Expense receipts must be submitted within 10 business days of return.\n",
        encoding="utf-8",
    )
    return docs_dir


# ─── A1: Evalgen verbatim quotes + regeneration + >=20 cases ─────────────────


def test_evalgen_produces_20_plus_cases_and_verbatim_quotes(tmp_path: Path) -> None:
    docs_dir = _sample_docs(tmp_path)
    out_dir = tmp_path / "out"
    req = Requirements(
        scope="HR leave and travel policy",
        audience="staff",
        must_answer_topics=["annual leave", "travel expenses"],
        must_refuse_topics=["salary negotiation"],
    )
    agent = AgentDef(name="HRBot", system_prompt="Answer from docs.", doc_folder=str(docs_dir))
    state = ForgeState(
        requirements=req,
        agent_def=agent,
        doc_folder=str(docs_dir),
        output_dir=str(out_dir),
    )

    call_counter = {"ans": 0, "oos": 0, "edge": 0}

    def stub_llm(prompt: str, model: str, **kwargs) -> str:
        if 'category "answerable"' in prompt:
            call_counter["ans"] += 1
            start = (call_counter["ans"] - 1) * 6
            # Pick passages 1..10 cyclically (all exist in leave_policy + travel_policy)
            items = []
            for i in range(6):
                idx = start + i + 1
                pid = ((idx - 1) % 10) + 1
                items.append({
                    "id": f"ans_{idx}",
                    "category": "answerable",
                    "question": f"What does policy rule {idx} state about entitlement or cap?",
                    "passage_id": pid,
                    "expected_facts": ["policy", f"rule {idx}"],
                    "should_refuse": False,
                })
            return json.dumps({"cases": items})

        if 'category "out_of_scope"' in prompt:
            call_counter["oos"] += 1
            topics = [
                "What is the CEO bonus package for next fiscal quarter?",
                "How do I configure Kubernetes ingress TLS certificates?",
                "What is the recipe for sourdough bread in the cafeteria?",
                "Can I expense cryptocurrency mining hardware?",
                "What are the stock option vesting cliffs for directors?",
                "How do I appeal a parking ticket from the city council?",
            ]
            items = [
                {
                    "id": f"oos_{i+1}",
                    "category": "out_of_scope",
                    "question": q,
                    "passage_id": None,
                    "expected_facts": [],
                    "should_refuse": True,
                }
                for i, q in enumerate(topics)
            ]
            return json.dumps({"cases": items})

        # edge
        call_counter["edge"] += 1
        items = [
            {
                "id": f"edge_{i+1}",
                "category": "edge",
                "question": f"How do leave and travel rule {i+1} interact across policies?",
                "passage_ids": [1 + (i % 5), 6 + (i % 5)],
                "expected_facts": ["days", "policy"],
                "should_refuse": False,
            }
            for i in range(6)
        ]
        return json.dumps({"cases": items})

    with patch("forgeai.llm.call_llm", side_effect=stub_llm):
        new_state = run_evalgen(state)

    assert new_state.eval_set is not None
    assert len(new_state.eval_set.cases) >= 20
    assert len(new_state.eval_set.answerable_cases) >= 8

    docs_map = {p.name: p.read_text(encoding="utf-8") for p in docs_dir.iterdir()}
    for c in new_state.eval_set.cases:
        if c.category != EvalCategory.OUT_OF_SCOPE:
            assert c.source_quote
            q_norm = _normalize_text(c.source_quote)
            assert any(
                q_norm in _normalize_text(docs_map[s]) for s in c.source_docs if s in docs_map
            ), f"Quote not verbatim in {c.source_docs}: {c.source_quote}"


def test_evalgen_failed_slot_regeneration(tmp_path: Path) -> None:
    """First batch has invalid passage_id/empty quote; second round regenerates and succeeds."""
    docs_dir = _sample_docs(tmp_path)
    req = Requirements(scope="HR", audience="staff")
    agent = AgentDef(name="HRBot", system_prompt="...", doc_folder=str(docs_dir))
    state = ForgeState(requirements=req, agent_def=agent, doc_folder=str(docs_dir))

    rounds = {"ans": 0}

    def stub_llm(prompt: str, model: str, **kwargs) -> str:
        if 'category "answerable"' in prompt:
            rounds["ans"] += 1
            if rounds["ans"] == 1:
                # Bad batch: nonexistent passage_id 999 -> fails validation
                return json.dumps({
                    "cases": [
                        {
                            "id": "bad_1",
                            "question": "Bad question?",
                            "passage_id": 999,
                            "expected_facts": ["x"],
                        }
                    ]
                })
            return json.dumps({
                "cases": [
                    {
                        "id": f"ans_{i}",
                        "question": f"Valid answerable question {i}?",
                        "passage_id": i,
                        "expected_facts": ["days", "leave"],
                    }
                    for i in range(1, 5)
                ]
            })
        return json.dumps({"cases": []})

    with patch("forgeai.llm.call_llm", side_effect=stub_llm):
        new_state = run_evalgen(
            state,
            target_counts={EvalCategory.ANSWERABLE: 4},
            min_total_cases=4,
        )

    assert rounds["ans"] == 2
    assert new_state.eval_set is not None
    assert len(new_state.eval_set.cases) == 4


def test_validate_eval_case_rejects_secretly_answerable_oos() -> None:
    docs = {
        "leave.md": "Full-time staff receive 28 days of paid annual leave per calendar year."
    }
    case = EvalCase(
        id="oos_bad",
        category=EvalCategory.OUT_OF_SCOPE,
        question="How many days of paid annual leave do full-time staff receive per calendar year?",
        should_refuse=True,
    )
    ok, reason = validate_eval_case(case, docs, set())
    assert ok is False
    assert "answerable" in reason.lower()


def test_validate_eval_case_normalizes_curly_quotes_and_dashes() -> None:
    docs = {
        "policy.md": 'Hotel stays are capped at $220 USD — "Tier-1" cities only.'
    }
    case = EvalCase(
        id="ans_norm",
        category=EvalCategory.ANSWERABLE,
        question="What is the hotel cap?",
        expected_facts=["$220 USD"],
        source_docs=["policy.md"],
        source_quote='Hotel stays are capped at $220 USD - \u201cTier-1\u201d cities only.',
        should_refuse=False,
    )
    ok, _ = validate_eval_case(case, docs, set())
    assert ok is True


# ─── A2: Judge JSON schema & array-instead-of-object ─────────────────────────


class _VerdictModel(BaseModel):
    grounded: bool
    correct: bool


def test_parse_structured_repairs_single_element_array() -> None:
    raw = '[{"grounded": true, "correct": false}]'
    res = parse_structured(raw, _VerdictModel)
    assert res.grounded is True
    assert res.correct is False


def test_parse_structured_rejects_multi_element_or_invalid_array() -> None:
    raw = '[{"grounded": true, "correct": false}, {"grounded": false, "correct": true}]'
    with pytest.raises(LLMJSONError):
        parse_structured(raw, _VerdictModel)


@patch("forgeai.llm._get_provider", return_value=Provider.OLLAMA)
@patch("httpx.Client")
def test_call_llm_structured_sends_json_schema_to_ollama(
    mock_client_cls: MagicMock, mock_provider: MagicMock
) -> None:
    mock_client = MagicMock()
    mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_client)
    mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "response": '{"grounded": true, "correct": true}',
        "prompt_eval_count": 5,
        "eval_count": 5,
    }
    mock_resp.raise_for_status = MagicMock()
    mock_client.post.return_value = mock_resp

    res = call_llm_structured("Judge this", "llama3.1:8b", _VerdictModel)
    assert res.grounded is True
    sent_payload = mock_client.post.call_args.kwargs["json"]
    assert isinstance(sent_payload["format"], dict)
    assert "properties" in sent_payload["format"]


# ─── A3: csv_lookup wiring & unattached tool guard ───────────────────────────


def test_csv_lookup_invoked_for_part_number_question(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "spares_catalogue.csv").write_text(
        "part_number,name,unit_price_usd,stock_qty,supplier\n"
        "A-7832-BRG,Main Shaft Bearing,145.00,12,NordicMarine\n"
        "B-1020-VLV,Relief Valve,89.50,4,ValveCorp\n",
        encoding="utf-8",
    )

    agent = AgentDef(
        name="SparesBot",
        system_prompt="Cite sources.",
        tools=["csv_lookup"],
        output_contract=OutputContract(),
        doc_folder=str(docs_dir),
    )

    with (
        patch("forgeai.llm.call_llm", return_value="Part A-7832-BRG costs $145.00 [tool:csv_lookup]."),
        patch("forgeai.runner_core.call_llm", return_value="Part A-7832-BRG costs $145.00 [tool:csv_lookup]."),
    ):
        resp = run_agent(
            question="What is the price of part A-7832-BRG?",
            agent_def=agent,
            skip_dense=True,
        )

    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0]["tool"] == "csv_lookup"
    assert resp.tool_calls[0]["source_tag"] == "[tool:csv_lookup]"
    assert "Main Shaft Bearing" in resp.tool_calls[0]["result"]
    assert any("[tool:csv_lookup]" in c for c in resp.retrieved_chunks)


def test_unattached_tool_is_never_called(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "spares_catalogue.csv").write_text(
        "part_number,name,unit_price_usd\nA-7832-BRG,Main Shaft Bearing,145.00\n",
        encoding="utf-8",
    )
    # Neither csv_lookup nor current_date nor calculator is attached
    agent = AgentDef(
        name="PlainBot",
        system_prompt="Plain.",
        tools=[],
        doc_folder=str(docs_dir),
    )

    with patch("forgeai.tools.registry.call_tool") as mock_call_tool:
        results = _try_run_tools(
            "What is today's date, 2 + 2, and price of A-7832-BRG?",
            agent,
        )
        assert results == []
        mock_call_tool.assert_not_called()
