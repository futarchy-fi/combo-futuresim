import io
import json
import subprocess
import urllib.error

import pytest

from src import epochal_client
from src.epochal_client import EpochalClient, load_secret, normalize_accept_datetime


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2025-12-31", "2025-12-31T23:59:59Z"),
        ("2025-12-31T12:34:56Z", "2025-12-31T12:34:56Z"),
        (" 2025-12-31 \n", "2025-12-31T23:59:59Z"),
        ("\t2025-12-31T12:34:56Z ", "2025-12-31T12:34:56Z"),
    ],
)
def test_normalize_accept_datetime(value, expected):
    assert normalize_accept_datetime(value) == expected


@pytest.mark.parametrize("value", ["12/31/2025", "2025-12-31T12:34:56", "2025-12-31T12:34Z", "2025-12-31Z"])
def test_normalize_accept_datetime_rejects_invalid_formats(value):
    with pytest.raises(ValueError, match="Invalid as_of datetime"):
        normalize_accept_datetime(value)


def test_load_secret_prefers_environment(monkeypatch):
    monkeypatch.setenv("EPOCHAL_TEST_KEY", "  env-key  ")
    monkeypatch.setattr(epochal_client.subprocess, "check_output", lambda *args, **kwargs: pytest.fail("secret CLI called"))
    assert load_secret("EPOCHAL_TEST_KEY", "epochal-test") == "env-key"


def test_load_secret_falls_back_to_cli(monkeypatch):
    monkeypatch.setenv("EPOCHAL_TEST_KEY", "  ")

    def secret_get(command, **kwargs):
        assert command == ["secret", "get", "epochal-test"]
        assert kwargs == {"text": True, "stderr": subprocess.DEVNULL}
        return "  cli-key\n"

    monkeypatch.setattr(epochal_client.subprocess, "check_output", secret_get)
    assert load_secret("EPOCHAL_TEST_KEY", "epochal-test") == "cli-key"


@pytest.mark.parametrize("unavailable", ["", FileNotFoundError(), subprocess.CalledProcessError(1, "secret")])
def test_load_secret_raises_when_both_sources_unavailable(monkeypatch, unavailable):
    monkeypatch.delenv("EPOCHAL_TEST_KEY", raising=False)

    def secret_get(*args, **kwargs):
        if isinstance(unavailable, Exception):
            raise unavailable
        return unavailable

    monkeypatch.setattr(epochal_client.subprocess, "check_output", secret_get)
    with pytest.raises(RuntimeError, match="Missing API key"):
        load_secret("EPOCHAL_TEST_KEY", "epochal-test")


def _transient_error(kind):
    if kind == "network":
        return urllib.error.URLError("offline")
    return urllib.error.HTTPError("https://example.test/search", kind, "retry", None, io.BytesIO(b"retry later"))


@pytest.mark.parametrize("kind", [429, 503, "network"])
def test_post_retries_transient_errors_and_sends_headers(monkeypatch, kind):
    client = EpochalClient("test-key", base_url="https://example.test/", timeout=7, max_retries=3)
    requests = []
    sleeps = []

    def urlopen(request, timeout):
        requests.append(request)
        assert timeout == 7
        if len(requests) < 3:
            raise _transient_error(kind)
        return io.BytesIO(b'{"results": []}')

    monkeypatch.setattr(epochal_client.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(epochal_client.time, "sleep", sleeps.append)
    assert client._post("/search", {"query": "test"}, {"Accept-Datetime": "2025-12-31T23:59:59Z"}) == {"results": []}
    assert len(requests) == 3
    assert sleeps == [1.5, 3.0]
    for request in requests:
        assert request.full_url == "https://example.test/search"
        assert request.get_method() == "POST"
        assert json.loads(request.data) == {"query": "test"}
        headers = dict((key.lower(), value) for key, value in request.header_items())
        assert headers["x-api-key"] == "test-key"
        assert headers["accept-datetime"] == "2025-12-31T23:59:59Z"


@pytest.mark.parametrize("kind", [429, 503, "network"])
def test_post_stops_after_max_retries(monkeypatch, kind):
    client = EpochalClient("test-key", max_retries=3)
    attempts = []
    sleeps = []

    def urlopen(request, timeout):
        attempts.append(request)
        raise _transient_error(kind)

    monkeypatch.setattr(epochal_client.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(epochal_client.time, "sleep", sleeps.append)
    with pytest.raises(RuntimeError, match="network error" if kind == "network" else f"HTTP {kind}"):
        client._post("/search", {"query": "test"})
    assert len(attempts) == 3
    assert sleeps == [1.5, 3.0]


def test_post_does_not_retry_http_400(monkeypatch):
    client = EpochalClient("test-key", max_retries=3)
    attempts = []
    sleeps = []

    def urlopen(request, timeout):
        attempts.append(request)
        raise urllib.error.HTTPError(request.full_url, 400, "bad request", None, io.BytesIO(b"invalid query"))

    monkeypatch.setattr(epochal_client.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(epochal_client.time, "sleep", sleeps.append)
    with pytest.raises(RuntimeError, match="HTTP 400.*invalid query"):
        client._post("/search", {"query": "test"})
    assert len(attempts) == 1
    assert sleeps == []


def test_time_portal_search_confirms_as_of_and_limits_results(monkeypatch):
    client = EpochalClient("test-key")
    raw = {
        "as_of": "2025-12-31T18:59:59-05:00",
        "request_id": "archive-1",
        "results": [
            {"title": " First ", "url": " https://example.test/1 ", "published_at": "2025-12-30T00:00:00Z", "snippet": "  " + "x" * 1201 + "  "},
            {"title": "Second", "url": "https://example.test/2", "published_at": "2025-12-31T23:59:59Z", "snippet": "second"},
            {"title": "Third", "published_at": "2026-01-02T00:00:00Z"},
        ],
    }

    def post(path, payload, extra_headers):
        assert path == "/v1/time-portal/search"
        assert payload == {"query": "history"}
        assert extra_headers == {"Accept-Datetime": "2025-12-31T23:59:59Z"}
        return raw

    monkeypatch.setattr(client, "_post", post)
    response = client.time_portal_search("history", " 2025-12-31 ", max_results=2)
    assert response.query == "history"
    assert response.as_of == raw["as_of"]
    assert response.request_id == "archive-1"
    assert client.time_portal_calls == 1
    assert len(response.results) == 2
    assert response.results[0]["title"] == "First"
    assert response.results[0]["url"] == "https://example.test/1"
    assert response.results[0]["snippet"] == "x" * 1200


@pytest.mark.parametrize("reported", [None, "", "2026-01-01T00:00:00Z"])
def test_time_portal_search_rejects_missing_or_mismatched_as_of(monkeypatch, reported):
    client = EpochalClient("test-key")
    monkeypatch.setattr(client, "_post", lambda *args, **kwargs: {"as_of": reported, "results": []})
    with pytest.raises(ValueError, match="Archive did not confirm"):
        client.time_portal_search("history", "2025-12-31")
    assert client.time_portal_calls == 1


@pytest.mark.parametrize("published_at", ["2025-12-30T12:00:00", "2026-01-01T00:00:00Z"])
def test_time_portal_search_rejects_naive_or_future_publication(monkeypatch, published_at):
    client = EpochalClient("test-key")
    monkeypatch.setattr(client, "_post", lambda *args, **kwargs: {
        "as_of": "2025-12-31T23:59:59Z",
        "results": [{"published_at": published_at}],
    })
    with pytest.raises(ValueError, match="Invalid publication time"):
        client.time_portal_search("history", "2025-12-31")
    assert client.time_portal_calls == 1


def test_live_search_has_no_as_of_and_counts_calls(monkeypatch):
    client = EpochalClient("test-key")

    def post(path, payload):
        assert path == "/v1/search"
        assert payload == {"query": "current"}
        return {"as_of": "2025-12-31T23:59:59Z", "request_id": "live-1", "results": [{"snippet": "  live  "}]}

    monkeypatch.setattr(client, "_post", post)
    for expected_calls in (1, 2):
        response = client.live_search("current")
        assert client.live_search_calls == expected_calls
        assert response.query == "current"
        assert response.as_of is None
        assert response.request_id == "live-1"
        assert response.results[0]["snippet"] == "live"
    assert client.time_portal_calls == 0
