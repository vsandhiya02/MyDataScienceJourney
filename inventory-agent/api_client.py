"""HTTP client for the existing Inventory Agent FastAPI service."""

from typing import Any

import requests


class APIError(Exception):
    """Raised when the inventory API cannot return a usable response."""


class InventoryAPI:
    def __init__(self, base_url: str, timeout: float = 45.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health(self, timeout: float = 2.0) -> dict[str, Any]:
        return self._request("GET", "/", timeout=timeout)

    def chat(self, query: str, thread_id: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/chat",
            json={"query": query, "thread_id": thread_id},
        )

    def approve(self, thread_id: str, approved: bool) -> dict[str, Any]:
        return self._request(
            "POST",
            "/approve",
            json={"thread_id": thread_id, "approved": approved},
        )

    def state(self, thread_id: str) -> dict[str, Any]:
        return self._request("GET", f"/state/{thread_id}")

    def _request(
        self,
        method: str,
        path: str,
        *,
        timeout: float | None = None,
        json: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            response = requests.request(
                method,
                f"{self.base_url}{path}",
                json=json,
                timeout=timeout or self.timeout,
            )
        except requests.Timeout as exc:
            raise APIError(
                "The inventory service took too long to respond. Please try again."
            ) from exc
        except requests.ConnectionError as exc:
            raise APIError(
                "The inventory service is unavailable. Check that the FastAPI server is running."
            ) from exc
        except requests.RequestException as exc:
            raise APIError(
                f"Could not complete the request to the inventory service: {exc}"
            ) from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise APIError(
                f"The inventory service returned an invalid response (HTTP {response.status_code})."
            ) from exc

        if not response.ok:
            detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
            raise APIError(f"Inventory service error (HTTP {response.status_code}): {detail}")

        if not isinstance(payload, dict):
            raise APIError("The inventory service returned an unexpected response format.")

        return payload
