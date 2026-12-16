import json
from datetime import date

import pytest

from src.daily_sources import daily_sources
from src.epochal_client import EpochalClient

DAY = date(2026, 1, 1)


def test_dated_evidence_replays_offline_without_market_outcomes(tmp_path, monkeypatch):
    client = EpochalClient("test")

    def search(path, payload, extra_headers):
        assert path == "/v1/time-portal/search"
        assert extra_headers == {"Accept-Datetime": "2026-01-01T23:59:59Z"}
        when = extra_headers["Accept-Datetime"]

        def item(url, stamp=when):
            return dict(title="Which candidate?", url=url, published_at=stamp, snippet="Final answer")

        return dict(request_id="a", as_of=when, results=[
            item("https://example.org/missing", None),
            item("https://example.org/old", "2025-09-01T00:00:00Z"),
            item("https://www.metaculus.com/questions/1/"),
            item("https://polymarket.com/event/1"),
            item("https://unrelated.com/event/1"),
        ])

    monkeypatch.setattr(client, "_post", search)
    rows = list(daily_sources(DAY, tmp_path, client))
    assert client.time_portal_calls == 5
    assert rows == list(daily_sources(DAY, tmp_path))
    assert {r["kind"] for r in rows if r["url"].endswith("/old")} == {"calendar"}
    assert all("missing" not in r["url"] for r in rows)
    markets = [r for r in rows if r["kind"] in ("metaculus", "polymarket")]
    assert all(r in markets for r in rows if "metaculus.com" in r["url"] or "polymarket.com" in r["url"])
    assert [r["text"] for r in markets] == ["Which candidate?"] * 2
    path = tmp_path / "2026-01-01-news.json"
    original = json.loads(path.read_bytes())
    for key in ("as_of", "query"):
        path.write_text(json.dumps({**original, key: "2026-01-02T00:00:00Z"}))
        with pytest.raises(ValueError, match="archive"):
            list(daily_sources(DAY, tmp_path))
    original["results"][0]["published_at"] = "2026-01-01T20:00:00-05:00"
    path.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="publication"):
        list(daily_sources(DAY, tmp_path))
