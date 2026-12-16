from datetime import date, datetime, timedelta
from io import StringIO
import json

import pytest

from src.catalogue import DEVELOPMENT_END, START, END, HISTORICAL, historical_rows, proposals, write_table
from src.historical import MODEL, build, evidence, generate, queries, screen, valid, verify_terms
from src.selection import digest


def search(query, day, limit=8):
    item = dict(title=f"Dispatch {query}", published_at=f"{day}T12:00:00Z",
                url=f"https://gazette.example/item/{digest(query)}", snippet="DO NOT DISPLAY")
    return dict(query=query, as_of=f"{day}T23:59:59Z", request_id="private", results=[item])


def draft(**overrides):
    return dict(dict(topic=1, question="Will the toll rise by 2026-01-15?", domain="transport",
                     target_date="2026-01-15", kind="binary", outcomes=["No", "Yes"],
                     resolution_criteria="Check gazette.example on 2026-01-15 UTC. Missing data void."), **overrides)


def response(obj):
    return dict(model=MODEL, content=json.dumps(obj), finish="stop")


def test_frozen_sequence_no_future_memory_or_replacement(tmp_path):
    prompts = []
    answers = iter([dict(choices=[dict(lead=1, query="proposed toll")]),
                    dict(markets=[draft(), draft(topic=42)]),
                    dict(reviews=[dict(item=1, decision="accept", support=1, reason="Toll proposed")]),
                    dict(choices=[])])

    def complete(req):
        assert req["model"] == MODEL and [m["role"] for m in req["messages"]] == ["system", "user"]
        prompts.append(req["messages"][1]["content"])
        return response(next(answers))

    end = START + timedelta(days=1)
    rows = list(build(tmp_path, end, complete, search))
    (accepted, first), (empty, second) = rows
    assert len(accepted) == 1 and first["reviewed"] == [1]
    assert not empty and second["previous_sha256"] == digest(first)
    assert draft()["question"] not in prompts[0] and draft()["question"] in prompts[3]
    assert all("DO NOT DISPLAY" not in p and "private" not in p and "https://" not in p for p in prompts)
    assert list(build(tmp_path, end)) == rows
    path = tmp_path / str(START) / "writer.json"
    record = json.loads(path.read_text())
    record["response"] = response(dict(markets=[]))
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Frozen day"):
        list(build(tmp_path, end))
    path.unlink()
    with pytest.raises(FileNotFoundError):
        list(build(tmp_path, end, complete, search))


def test_no_model_substitution_or_external_history():
    feeds = {k: search(q, START) for k, q in queries(START).items()}
    for who in ("unknown", "gpt-5.2-2099"):
        with pytest.raises(ValueError, match="predate"):
            generate(START, who, feeds, [], None, None)
    with pytest.raises(ValueError, match="Different model"):
        generate(START, MODEL, feeds, [], lambda *_: dict(model="different"), None)
    for old in [dict(id="curated", created_at="2025-12-30"), dict(id="agent-a", created_at="2026-01-02")]:
        with pytest.raises(ValueError, match="earlier"):
            generate(START, MODEL, feeds, [old], None, None)


def test_citation_and_review_order_are_enforced():
    feeds = {k: search(q, START) for k, q in queries(START).items()}

    def attempt(i, support):
        replies = iter([dict(choices=[dict(lead=1, query="toll")]), dict(markets=[draft()]),
                        dict(reviews=[dict(item=i, decision="accept", support=support, reason="ok")])])
        return generate(START, MODEL, feeds, [], lambda *_: response(next(replies)), lambda q: search(q, START))

    assert not attempt(1, 0)[0] and not attempt(1, 42)[0]
    with pytest.raises(ValueError, match="misordered"):
        attempt(2, 1)


def test_archive_cutoff_terms_and_challenge():
    result = search("toll", START)
    for invalid in [dict(result, query="different"), dict(result, as_of="2026-01-01T00:00:00Z"),
                    dict(result, results=[dict(result["results"][0], published_at="2025-12-31T23:00:00-05:00")])]:
        with pytest.raises(ValueError):
            list(evidence(START, "check", "toll", invalid))
    for invalid in [draft(target_date="2026-01-16"), draft(outcomes=["No", "no "]), draft(topic=True),
                    draft(resolution_criteria="Avoid ambiguity."), draft(answer="Yes")]:
        assert not valid(invalid, START, {1})
    assert valid(draft(), START, {1})
    q = dict(draft(), id="agent-day-1", model=MODEL, created_at=str(START), research_query="toll")
    assert verify_terms(q, search)[1]["url"].startswith("https://gazette.example/")
    assert verify_terms(dict(q, resolution_criteria="Use 2025-12-31"), None)[0]
    assert verify_terms(dict(q, resolution_criteria="Use some report on 2026-01-15."), None)[0]
    assert verify_terms(dict(q, resolution_criteria="Void if no such post on 2026-01-15."), None)[0]
    assert verify_terms(dict(q, resolution_criteria="On or before 2026-01-15."), None)[0]
    assert verify_terms(dict(q, question="Will the winner referenced in the evidence resign?"), None)[0]
    assert verify_terms(dict(q, resolution_criteria="See unrelated.example on 2026-01-15."), search)[0]
    with pytest.raises(ValueError, match="screen context"):
        screen(q, [q], None, None)
    with pytest.raises(ValueError, match="search"):
        screen(q, [], result, None)


def test_historical_release_and_public_projection():
    rows = list(historical_rows())
    summaries = list(map(json.loads, (HISTORICAL / "days.jsonl").read_text().splitlines()))
    assert len(summaries) == (END - START).days + 1
    assert len({q["id"] for q, _, _ in rows}) == len(rows)
    assert [q["id"] for q, _, _ in rows] == [k for s in summaries for k in s["accepted"]]
    assert any(not s["accepted"] for s in summaries)
    last = None
    for i, s in enumerate(summaries):
        day = START + timedelta(days=i)
        assert s["day"] == str(day) and s["model"] == MODEL and s["previous_sha256"] == last
        last = digest(s)
        today = [(q, status) for q, status, _ in rows if q["created_at"] == str(day)]
        assert digest([q for q, _ in today]) == s["questions_sha256"]
        view = list(proposals(day, historical=True))
        assert [q["id"] for q in view] == [q["id"] for q, status in today if status == "pass"]
        assert not view or day > DEVELOPMENT_END
        assert all(set(q) == {"id", "domain", "created_at", "target_date", "question", "kind",
                              "outcomes", "resolution_criteria"} for q in view)
        for q, status in today:
            assert q["id"].startswith(f"agent-{day}-") and q["model"] == MODEL
            assert 10 <= (date.fromisoformat(q["target_date"]) - day).days <= 30
            assert 0 < q["support"] < len(q["sources"])
            for source in q["sources"]:
                assert datetime.fromisoformat(source["published_at"]) <= datetime.fromisoformat(
                    source["retrieved_as_of"]) == datetime.fromisoformat(f"{day}T23:59:59Z")
    assert len(rows) == 161 and sum(status == "pass" for _, status, _ in rows) == 28
    assert sum(status == "development" for _, status, _ in rows) == 3
    assert any(status == "review" and "Nikkei" in q["question"] for q, status, _ in rows)
    table = StringIO()
    write_table(table, historical=True)
    assert table.getvalue() == (HISTORICAL / "browse.csv").read_text(encoding="utf-8")


def test_mismatched_or_late_audit_cannot_release_a_draft(tmp_path):
    q = dict(id="agent-2026-01-09-1", created_at="2026-01-09")
    audit = dict(id=q["id"], question_sha256=digest(q), verdict="pass", reason="ok")
    (tmp_path / "questions.jsonl").write_text(json.dumps(q))
    for change in [dict(question_sha256="stale"), dict(verdict="unexpected"), {},
                   dict(publisher=dict(published_at="2026-01-09T23:01:00-05:00"))]:
        (tmp_path / "audit.jsonl").write_text(json.dumps(audit | change))
        with pytest.raises(ValueError):
            list(historical_rows(tmp_path))
