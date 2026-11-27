"""tests/test_api.py – FastAPI endpoint, auth, and DB persistence tests."""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from api.main import get_run, health, verify_token
from forgeai.db import init_db


def test_health_endpoint() -> None:
    assert health() == {"status": "ok"}


def test_verify_token_rejects_missing_env(monkeypatch) -> None:
    monkeypatch.delenv("FORGEAI_API_TOKEN", raising=False)
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="anything")
    with pytest.raises(HTTPException) as exc_info:
        verify_token(creds)
    assert exc_info.value.status_code == 401


def test_verify_token_rejects_wrong_token(monkeypatch) -> None:
    monkeypatch.setenv("FORGEAI_API_TOKEN", "secret-token")
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="wrong")
    with pytest.raises(HTTPException) as exc_info:
        verify_token(creds)
    assert exc_info.value.status_code == 401


def test_verify_token_accepts_valid_token(monkeypatch) -> None:
    monkeypatch.setenv("FORGEAI_API_TOKEN", "secret-token")
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="secret-token")
    assert verify_token(creds) == "secret-token"


def test_runs_get_not_found() -> None:
    init_db()
    with pytest.raises(HTTPException) as exc_info:
        get_run(99999, "secret-token")
    assert exc_info.value.status_code == 404
