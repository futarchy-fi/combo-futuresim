import hashlib
import json
import pytest

from src import generate_dataset as gen, resolve_dataset as judge
from src.epochal_client import EpochalClient
from src.env import ComboFutureSimEnv


@pytest.mark.parametrize("text", ["February 29, 2026", "2026-02-29", "April 31st 2026"])
def test_reject_impossible_deadline_in_prose(text):
    with pytest.raises(ValueError):
        gen._check_calendar(text)
    gen._check_calendar("February 29, 2024")


def test_complete_writer_inputs_and_open_end(tmp_path, monkeypatch):
    monkeypatch.setenv("EPOCHAL_CACHE_DIR", "")  # This test changes the upstream response between requests.
    day = "2025-12-31"
    instant = day + "T23:59:59Z"
    raw = {"as_of": instant, "request_id": "sample",
           "results": [{"url": f"https://example.org/{i}", "title": str(i),
                        "published_at": instant, "snippet": f"story {i}"} for i in range(6)]}
    client = EpochalClient("test")
    monkeypatch.setattr(client, "_post", lambda *a, **kw: raw)
    monkeypatch.setattr(gen, "EpochalClient", lambda: client)
    monkeypatch.setattr(gen, "CHECKPOINTS", [("t0", day)])
    monkeypatch.setattr(gen, "CLUSTER_SPECS", gen.CLUSTER_SPECS[:1])
    monkeypatch.setenv("FUTURESIM_ARCHIVE", str(tmp_path / "private"))
    item = {"question": "Will the rate change by May 1, 2026?",
            "resolution_criteria": "According to the Fed after December 31, 2025.",
            "resolution_date": "2026-05-01"}
    monkeypatch.setattr(gen, "call_chat_llm", lambda **kw: json.dumps({"questions": [item]}))
    gen.generate_dataset(output_dir=tmp_path)
    path = tmp_path / "questions_ex_ante.jsonl"
    q = json.loads(path.read_text())
    assert len(q["source_urls"]) == 6
    bundle = next((tmp_path / "private").glob("*.json")).read_bytes()
    assert hashlib.sha256(bundle).hexdigest() == q["writer_bundle_sha256"]
    assert "story 5" in json.loads(bundle)["prompt"]
    monkeypatch.setattr(judge, "EpochalClient", lambda: client)
    monkeypatch.setattr(client, "live_search", lambda *a, **kw: pytest.fail("looked ahead"))
    judge.resolve_dataset(path, tmp_path / "resolutions.jsonl")
    env = ComboFutureSimEnv(tmp_path)
    while not env.done:
        env.next_day()
    assert env.observe()["current_date"] == "2026-03-31"
    assert env.observe()["open_questions"][0]["resolution_date"] == "2026-05-01"
    assert env.observe()["resolved_questions"] == []

    item["resolution_date"] = day
    with pytest.raises(ValueError, match="Invalid resolution_date"):
        gen.generate_dataset(output_dir=tmp_path)
    assert json.loads(path.read_text()) == q
    raw["as_of"] = None
    with pytest.raises(ValueError, match="Archive"):
        gen.generate_dataset(output_dir=tmp_path)
    raw["as_of"] = instant
    raw["results"][0]["published_at"] = "2026-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="publication time"):
        gen.generate_dataset(output_dir=tmp_path)


def test_ruling_requires_real_citation_and_quote(monkeypatch):
    q = dict(question_id="a", created_at="2025-12-31", resolution_date="2026-01-31",
             question="Will A happen?", resolution_criteria="A must happen in January.")
    source = dict(title="Record", url="https://example.org", snippet="A happened on January 5.")
    proposal = dict(resolution="YES", evidence_urls=["https://other.org"], evidence_quotes=["A happened"])
    monkeypatch.setattr(judge, "call_chat_llm", lambda **kw: json.dumps(proposal))
    def ruling():
        return judge._judge_question(q, [source], "test", "test")["resolution"]
    assert ruling() == "AMBIGUOUS"
    proposal["evidence_urls"] = [source["url"]]
    assert ruling() == "YES"
    proposal["evidence_quotes"] = ["A happened on January 7."]
    assert ruling() == "AMBIGUOUS"
