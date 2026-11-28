"""
ui/api_client.py
────────────────
Pure HTTP client for the ForgeAI FastAPI backend.
Never imports `forgeai` internals.
"""

from __future__ import annotations

from typing import Any

import httpx


class APIError(Exception):
    """Raised when the FastAPI backend returns an error status."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"HTTP {status_code}: {detail}")


class ForgeAPIClient:
    """Thin synchronous HTTP client wrapping ForgeAI FastAPI endpoints."""

    def __init__(self, base_url: str, token: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _handle(self, resp: httpx.Response) -> Any:
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise APIError(resp.status_code, str(detail))
        return resp.json()

    def health(self) -> dict[str, Any]:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{self.base_url}/health")
            return self._handle(resp)

    def create_run(
        self,
        brief: str,
        files: list[tuple[str, bytes, str]],
        run_name: str = "",
        provider: str = "ollama",
        mode: str = "unattended",
        human_checkpoint: bool = False,
        max_iterations: int = 3,
        time_budget_minutes: int = 30,
    ) -> dict[str, Any]:
        data = {
            "brief": brief,
            "run_name": run_name,
            "provider": provider,
            "mode": mode,
            "human_checkpoint": str(human_checkpoint).lower(),
            "max_iterations": str(max_iterations),
            "time_budget_minutes": str(time_budget_minutes),
        }
        multipart = [("files", (name, content, mime)) for name, content, mime in files]
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{self.base_url}/runs",
                headers=self._headers(),
                data=data,
                files=multipart,
            )
            return self._handle(resp)

    def list_runs(self) -> list[dict[str, Any]]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(f"{self.base_url}/runs", headers=self._headers())
            return self._handle(resp)

    def get_run(self, run_id: int) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(f"{self.base_url}/runs/{run_id}", headers=self._headers())
            return self._handle(resp)

    def get_events(self, run_id: int, since: int = 0) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(
                f"{self.base_url}/runs/{run_id}/events",
                params={"since": since},
                headers=self._headers(),
            )
            return self._handle(resp)

    def submit_answers(self, run_id: int, answers: list[str]) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/runs/{run_id}/answers",
                headers=self._headers(),
                json={"answers": answers},
            )
            return self._handle(resp)

    def approve(
        self,
        run_id: int,
        approved: bool = True,
        requirements: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/runs/{run_id}/approve",
                headers=self._headers(),
                json={"approved": approved, "requirements": requirements},
            )
            return self._handle(resp)

    def cancel_run(self, run_id: int) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/runs/{run_id}/cancel", headers=self._headers())
            return self._handle(resp)

    def resume_run(self, run_id: int) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/runs/{run_id}/resume", headers=self._headers())
            return self._handle(resp)

    def list_artifacts(self, run_id: int) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(f"{self.base_url}/runs/{run_id}/artifacts", headers=self._headers())
            return self._handle(resp)

    def get_artifact(self, run_id: int, name: str) -> Any:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(
                f"{self.base_url}/runs/{run_id}/artifacts/{name}",
                headers=self._headers(),
            )
            return self._handle(resp)

    def download_zip(self, run_id: int) -> bytes:
        with httpx.Client(timeout=60.0) as client:
            resp = client.get(f"{self.base_url}/runs/{run_id}/download", headers=self._headers())
            if resp.status_code >= 400:
                raise APIError(resp.status_code, resp.text)
            return resp.content

    def chat(
        self,
        run_id: int,
        message: str,
        history: list[dict[str, str]] | None = None,
        show_context: bool = False,
    ) -> dict[str, Any]:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{self.base_url}/runs/{run_id}/chat",
                headers=self._headers(),
                json={
                    "message": message,
                    "history": history or [],
                    "show_context": show_context,
                },
            )
            return self._handle(resp)
