"""Stdlib HTTP client for Epochal Time Portal and Live Search APIs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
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
        cache_dir: str | Path | None = None,
        offline: bool = False,
    ) -> None:
        self._api_key = api_key
        if cache_dir is None:
            default = "~/.cache/combo-futuresim/epochal" if os.name == "posix" else ""
            cache_dir = os.getenv("EPOCHAL_CACHE_DIR", default)
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        self.offline = offline
        self.cache_hits = 0
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.time_portal_calls = 0
        self.live_search_calls = 0

    @property
    def api_key(self) -> str:
        if not self._api_key:
            self._api_key = load_secret("EPOCHAL_API_KEY", "epochal-api-key")
        return self._api_key

    def _post(
        self,
        path: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        if self.offline:
            raise FileNotFoundError("Offline mode forbids network requests")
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

    def _portal(self, operation: str, payload: dict, stamp: str, limit: int = 0) -> dict:
        path = f"/v1/time-portal/{operation}"
        instant = datetime.fromisoformat(stamp)

        def validate(raw, count=limit):
            if not raw.get("as_of") or datetime.fromisoformat(raw["as_of"]) != instant:
                raise ValueError("Archive did not confirm the requested time")
            if operation == "search":
                if not isinstance(raw.get("results"), list) or raw.get("error") or raw.get("status") == "error":
                    raise ValueError("Invalid archived search")
                rows = raw["results"][:count]
            else:
                if raw.get("url") != payload["url"] or raw.get("status") != "success":
                    raise ValueError("Archive did not return the requested page")
                if not raw.get("published_at") or not (raw.get("content") or "").strip():
                    raise ValueError("Missing archived page text or date")
                rows = [raw]
            for row in rows:
                if row.get("published_at"):
                    when = datetime.fromisoformat(row["published_at"])
                    if when.tzinfo is None or when > instant:
                        raise ValueError("Invalid publication time for archived source")
            return raw

        def request():
            if self.offline:
                raise FileNotFoundError(f"No cached {operation} at {stamp}")
            raw = self._post(path, payload, extra_headers={"Accept-Datetime": stamp})
            self.time_portal_calls += 1
            return validate(raw)

        if self.cache_dir is None:
            return request()

        # Keep one lock per request, outside the atomically replaced record.
        import fcntl
        key = [self.base_url + path, stamp, payload]
        name = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        folder = self.cache_dir / name[:2]
        self.cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        folder.mkdir(mode=0o700, exist_ok=True)
        entry = folder / (name + ".json")
        with entry.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if entry.exists():
                record = json.loads(entry.read_bytes())
                if record["key"] != key:
                    raise ValueError("Mismatched cache key")
                raw = validate(record["response"])
                self.cache_hits += 1
                return raw
            raw = request()
            if operation == "search" and len(raw["results"]) > limit:
                # A valid prefix is usable now, but never freeze an invalid tail.
                try:
                    validate(raw, None)
                except ValueError:
                    return raw
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
                tmp.write(json.dumps(dict(key=key, response=raw), ensure_ascii=False).encode())
            os.replace(tmp.name, entry)
            return raw

    def time_portal_fetch(self, url: str, as_of: str, max_characters: int = 100000) -> dict:
        """Retrieve the dated page, preserving Epochal's truncation flag."""
        return self._portal("fetch", {"url": url, "max_characters": max_characters},
                            normalize_accept_datetime(as_of))

    def time_portal_search(
        self,
        query: str,
        as_of: str,
        max_results: int = 6,
    ) -> EpochalSearchResponse:
        """Search Epochal Time Portal strictly gated at Accept-Datetime."""
        accept_dt = normalize_accept_datetime(as_of)
        raw = self._portal("search", {"query": query}, accept_dt, max_results)
        results = self._clean_results(raw["results"], max_results=max_results)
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
