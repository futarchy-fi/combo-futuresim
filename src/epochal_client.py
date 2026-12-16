"""Stdlib HTTP client for Epochal Time Portal and Live Search APIs."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from typing import Any

EPOCHAL_BASE_URL = "https://api.epochal.com"
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def load_secret(env_var: str, secret_name: str) -> str:
    """Load an API key from environment or the local `secret` CLI."""
    val = os.environ.get(env_var, "").strip()
    if val:
        return val
    try:
        out = subprocess.check_output(
            ["secret", "get", secret_name],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            return out
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    raise RuntimeError(
        f"Missing API key: set {env_var} or configure `secret get {secret_name}`."
    )


def normalize_accept_datetime(as_of: str) -> str:
    """Normalize a YYYY-MM-DD date or ISO-8601 UTC timestamp for Accept-Datetime."""
    as_of = as_of.strip()
    if DATE_RE.match(as_of):
        return f"{as_of}T23:59:59Z"
    if re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", as_of):
        return as_of
    raise ValueError(
        f"Invalid as_of datetime {as_of!r}; expected YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ"
    )


@dataclass
class EpochalSearchResponse:
    query: str
    as_of: str | None
    request_id: str | None
    results: list[dict[str, Any]]


class EpochalClient:
    """Minimal stdlib urllib client for Epochal Time Portal and Live Search."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = EPOCHAL_BASE_URL,
        timeout: int = 30,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key or load_secret("EPOCHAL_API_KEY", "epochal-api-key")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.time_portal_calls = 0
        self.live_search_calls = 0

    def _post(
        self,
        path: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
        }
        if extra_headers:
            headers.update(extra_headers)
        data = json.dumps(payload).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:400]
                last_err = RuntimeError(f"Epochal HTTP {exc.code} on {path}: {body}")
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise last_err from exc
            except urllib.error.URLError as exc:
                last_err = RuntimeError(f"Epochal network error on {path}: {exc}")
                if attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise last_err from exc
        assert last_err is not None
        raise last_err

    def time_portal_search(
        self,
        query: str,
        as_of: str,
        max_results: int = 6,
    ) -> EpochalSearchResponse:
        """Search Epochal Time Portal strictly gated at Accept-Datetime."""
        accept_dt = normalize_accept_datetime(as_of)
        raw = self._post(
            "/v1/time-portal/search",
            {"query": query},
            extra_headers={"Accept-Datetime": accept_dt},
        )
        self.time_portal_calls += 1
        instant = datetime.fromisoformat(accept_dt)
        if not raw.get("as_of") or datetime.fromisoformat(raw["as_of"]) != instant:
            raise ValueError("Archive did not confirm the requested time")
        results = self._clean_results(raw.get("results", []), max_results=max_results)
        for item in results:
            if item["published_at"]:
                stamp = datetime.fromisoformat(item["published_at"])
                if stamp.tzinfo is None or stamp > instant:
                    raise ValueError("Invalid publication time for archived source")
        return EpochalSearchResponse(
            query=query,
            as_of=raw["as_of"],
            request_id=raw.get("request_id"),
            results=results,
        )

    def live_search(
        self,
        query: str,
        max_results: int = 8,
    ) -> EpochalSearchResponse:
        """Search Epochal Live Search (post-hoc resolution only)."""
        raw = self._post("/v1/search", {"query": query})
        self.live_search_calls += 1
        results = self._clean_results(raw.get("results", []), max_results=max_results)
        return EpochalSearchResponse(
            query=query,
            as_of=None,
            request_id=raw.get("request_id"),
            results=results,
        )

    @staticmethod
    def _clean_results(
        items: list[dict[str, Any]],
        max_results: int,
    ) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        for item in items[:max_results]:
            snippet = (item.get("snippet") or "").strip()
            cleaned.append(
                {
                    "title": (item.get("title") or "").strip(),
                    "url": (item.get("url") or "").strip(),
                    "published_at": item.get("published_at"),
                    "domain": item.get("domain"),
                    "snippet": snippet[:1200],
                }
            )
        return cleaned
