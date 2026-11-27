"""tests/test_llm.py – unit tests for llm.py (no live model required)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from forgeai.llm import (
    LLMJSONError,
    _extract_json_block,
    _repair_json,
    call_llm,
    call_llm_structured,
    parse_json,
    parse_structured,
)
from forgeai.schemas import LLMCallLog, Provider

# ─── _extract_json_block ──────────────────────────────────────────────────────


def test_extract_plain_json_object() -> None:
    text = '{"key": "value", "num": 42}'
    assert _extract_json_block(text) == text


def test_extract_json_from_prose() -> None:
    text = 'Here is the answer: {"answer": true} and some more text.'
    result = _extract_json_block(text)
    assert result == '{"answer": true}'


def test_extract_json_from_markdown_fence() -> None:
    text = "```json\n{\"foo\": 1}\n```"
    result = _extract_json_block(text)
    assert json.loads(result) == {"foo": 1}


def test_extract_json_array() -> None:
    text = "Result: [1, 2, 3]"
    result = _extract_json_block(text)
    assert json.loads(result) == [1, 2, 3]


def test_extract_nested_json() -> None:
    text = '{"a": {"b": [1, 2]}, "c": "end"}'
    result = _extract_json_block(text)
    assert json.loads(result)["a"]["b"] == [1, 2]


# ─── _repair_json ─────────────────────────────────────────────────────────────


def test_repair_trailing_comma_object() -> None:
    broken = '{"a": 1, "b": 2,}'
    fixed = _repair_json(broken)
    assert json.loads(fixed) == {"a": 1, "b": 2}


def test_repair_trailing_comma_array() -> None:
    broken = "[1, 2, 3,]"
    fixed = _repair_json(broken)
    assert json.loads(fixed) == [1, 2, 3]


def test_repair_python_booleans() -> None:
    broken = '{"ok": True, "fail": False, "val": None}'
    fixed = _repair_json(broken)
    parsed = json.loads(fixed)
    assert parsed["ok"] is True
    assert parsed["fail"] is False
    assert parsed["val"] is None


# ─── parse_json ───────────────────────────────────────────────────────────────


def test_parse_json_valid() -> None:
    result = parse_json('{"x": 1}')
    assert result == {"x": 1}


def test_parse_json_with_prose() -> None:
    result = parse_json('The answer is {"score": 0.9} based on evidence.')
    assert result["score"] == pytest.approx(0.9)


def test_parse_json_with_trailing_comma() -> None:
    result = parse_json('{"items": [1, 2,]}')
    assert result["items"] == [1, 2]


def test_parse_json_logs_repair() -> None:
    logs: list[LLMCallLog] = [
        LLMCallLog(provider="ollama", model="qwen2.5:7b", call_type="test")
    ]
    parse_json('{"a": 1,}', call_logs=logs)
    # Repair happened; the last log should record it
    assert logs[-1].repair_attempts >= 1


def test_parse_json_unrecoverable() -> None:
    with pytest.raises(LLMJSONError):
        parse_json("This is totally not JSON at all, nothing to parse here!")


# ─── parse_structured ─────────────────────────────────────────────────────────


class _TestModel(BaseModel):
    name: str
    value: int


def test_parse_structured_valid() -> None:
    result = parse_structured('{"name": "test", "value": 42}', _TestModel)
    assert result.name == "test"
    assert result.value == 42


def test_parse_structured_validation_error() -> None:
    with pytest.raises(LLMJSONError):
        parse_structured('{"name": "test", "value": "not_an_int"}', _TestModel)


# ─── call_llm (mocked) ────────────────────────────────────────────────────────


def _make_mock_ollama_response(text: str) -> MagicMock:
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "response": text,
        "prompt_eval_count": 10,
        "eval_count": 5,
    }
    mock_resp.raise_for_status = MagicMock()
    return mock_resp


@patch("forgeai.llm._get_provider", return_value=Provider.OLLAMA)
@patch("httpx.Client")
def test_call_llm_success(mock_client_cls: MagicMock, mock_provider: MagicMock) -> None:
    mock_client = MagicMock()
    mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_client)
    mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
    mock_client.post.return_value = _make_mock_ollama_response("Hello world")

    logs: list[LLMCallLog] = []
    result = call_llm("Say hello", "qwen2.5:7b", call_logs=logs)
    assert result == "Hello world"
    assert len(logs) == 1
    assert logs[0].success is True


@patch("forgeai.llm._get_provider", return_value=Provider.OLLAMA)
@patch("httpx.Client")
def test_call_llm_structured_valid(
    mock_client_cls: MagicMock, mock_provider: MagicMock
) -> None:
    mock_client = MagicMock()
    mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_client)
    mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
    mock_client.post.return_value = _make_mock_ollama_response('{"name": "bot", "value": 7}')

    result = call_llm_structured("prompt", "qwen2.5:7b", _TestModel)
    assert result.name == "bot"
    assert result.value == 7


@patch("forgeai.llm._get_provider", return_value=Provider.OLLAMA)
@patch("httpx.Client")
def test_call_llm_structured_repairs_json(
    mock_client_cls: MagicMock, mock_provider: MagicMock
) -> None:
    """First response broken, second (repair) response valid."""
    mock_client = MagicMock()
    mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_client)
    mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
    mock_client.post.side_effect = [
        _make_mock_ollama_response('{"name": "bot", "value": 7,}'),  # trailing comma
        _make_mock_ollama_response('{"name": "bot", "value": 7}'),   # fixed
    ]

    result = call_llm_structured("prompt", "qwen2.5:7b", _TestModel, max_repair_attempts=1)
    assert result.value == 7


def test_get_model_for_role_provider_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_model_for_role resolves provider-specific model IDs for groq and gemini."""
    from forgeai.llm import get_model_for_role
    from forgeai.schemas import Provider

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert get_model_for_role("agent") == "llama-3.1-8b-instant"
    assert get_model_for_role("judge") == "llama-3.3-70b-versatile"
    assert get_model_for_role("agent", provider=Provider.GEMINI) == "gemini-2.0-flash"
    assert get_model_for_role("agent", provider=Provider.OLLAMA) == "qwen2.5:7b"


def test_embed_texts_falls_back_to_sentence_transformers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When provider != ollama, embed_texts uses local sentence-transformers."""
    from forgeai.llm import embed_texts

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    with patch("forgeai.llm._embed_sentence_transformers", return_value=[[0.1, 0.2]]) as mock_st:
        vecs = embed_texts(["hello world"])
        assert vecs == [[0.1, 0.2]]
        mock_st.assert_called_once_with(["hello world"], "all-MiniLM-L6-v2")
