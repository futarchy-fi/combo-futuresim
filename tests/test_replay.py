import json
from datetime import timedelta

import pytest

from src.catalogue import CATALOGUE, END, START
from src.replay import Replay
from src.selection import digest


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def sample(tmp_path):
    q = json.loads(CATALOGUE.read_text(encoding="utf-8").splitlines()[0])
    questions = [dict(q, id=k, created_at="2026-01-01" if k == "later" else START.isoformat())
                 for k in ("a", "b", "c", "review", "exclude", "later")]
    write(tmp_path / "questions.jsonl", questions)
    write(tmp_path / "audit.jsonl",
          [dict(id=r["id"], question_sha256=digest(r),
                verdict=r["id"] if r["id"] in ("review", "exclude") else "pass") for r in questions])
    write(tmp_path / "resolutions.jsonl",
          [dict(id=r["id"], closed_on="2026-01-02",
                known_on=None if r["id"] == "b" else "2026-01-03",
                evidence="future evidence", status={"b": "unresolved", "c": "void"}.get(r["id"], "resolved"),
                outcome=None if r["id"] in ("b", "c") else "2") for r in questions])
    write(tmp_path / "news.jsonl", [dict(day="2026-01-01", published_at="2026-01-01T12:00:00Z",
                                         headline="New information", publisher="Example", url="mutable")])
    return tmp_path


def test_cutoff_revision_and_joint_condition(sample):
    r = Replay(sample)
    v = r.view()
    assert v["open"] == ["a", "b", "c"]
    assert Replay(sample, include_review=True).view()["open"] == ["a", "b", "c", "review"]
    assert all(s not in json.dumps(v) for s in ("future evidence", "later", "known_on", "sources"))
    v["new"][0]["outcomes"].clear()
    given = {"b": "2", "c": "1"}
    r.forecast("a", [0.25] * 4, given=given)
    given.clear()
    for key in ("missing", "later", "exclude"):
        with pytest.raises(ValueError, match="Market is not open"):
            r.forecast(key, [0.25] * 4)
    assert r.advance()["news"] == [dict(headline="New information", publisher="Example",
                                       published_at="2026-01-01T12:00:00Z")]
    r.forecast("a", [0.4, 0.2, 0.3, 0.1], given={"c": "1", "b": "2"})
    r.history[0]["probabilities"].clear()
    a, b = r.history
    assert a["given"] == b["given"] == {"b": "2", "c": "1"}
    assert a["day"] != b["day"] and a["probabilities"] == [0.25] * 4
    v = r.advance()
    assert not v["rulings"] and not v["open"] and len(v["pending"]) == 4
    with pytest.raises(ValueError):
        r.forecast("a", [0.25] * 4)
    v = r.advance()
    assert v["pending"] == ["b"]
    assert [(a["id"], a["outcome"]) for a in v["rulings"]] == [("a", "2"), ("c", None), ("later", "2")]
    assert not r.advance()["rulings"]


def test_bad_forecasts(sample):
    r = Replay(sample)
    for p in ([1], [1, 0, -1, 1], [float("nan")] * 4, [True, 0, 0, 0], [0.2] * 4):
        with pytest.raises(ValueError):
            r.forecast("a", p)
    for given in ({"a": "0"}, {"b": "wrong"}, {"later": "1"}, [("c", "2"), ("c", "1")]):
        with pytest.raises(ValueError):
            r.forecast("a", [0.25] * 4, given=given)
    assert not r.history


@pytest.mark.parametrize("file,field,value", [
    ("audit", "question_sha256", "bad"), ("resolutions", "id", "b"),
    ("resolutions", "known_on", "2026-01-01"), ("resolutions", "outcome", "impossible"),
    ("resolutions", "retrospective_only", True),
    ("resolutions", "first_public_at", "2026-01-03T23:30:00-05:00"),
    ("news", "published_at", "2026-01-01T23:00:00-05:00"),
])
def test_reject_corruption(sample, file, field, value):
    path = sample / (file + ".jsonl")
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    rows[0][field] = value
    write(path, rows)
    with pytest.raises(ValueError):
        Replay(sample)


def test_every_published_ruling_and_forecast_cutoff():
    def read(name):
        return [json.loads(s) for s in CATALOGUE.with_name(name + ".jsonl").read_text().splitlines()]

    audits = {r["id"]: r["verdict"] for r in read("audit")}
    questions = {r["id"]: r for r in read("questions")}
    results = {r["id"]: r for r in read("resolutions")}
    assert len(results) == len(questions) == len(audits) == 306
    for r in results.values():
        assert r["evidence"] and r["timing"] and r["sources"]
        assert len(r["sources"]) == len(set(r["sources"]))
        assert all(url.startswith(("https://", "http://")) for url in r["sources"])
        if r["first_public_at"]:
            assert r["first_public_at"].endswith("Z")
            assert r["closed_on"] <= r["first_public_at"][:10] <= r["known_on"]
    for include in (True, False):
        eligible = {k for k, v in audits.items() if v == "pass" or (include and v == "review")}
        replay = Replay(include_review=include)
        v = replay.view()
        for day in range(88):
            today = (START + timedelta(days=day)).isoformat()
            assert v["day"] == today and v["news"]
            assert {r["id"] for r in v["new"]} == {k for k in eligible if questions[k]["created_at"] == today}
            assert set(v["open"]) == {k for k in eligible if questions[k]["created_at"] <= today
                                      < results[k]["closed_on"]}
            assert {r["id"] for r in v["rulings"]} == {k for k in eligible if results[k]["known_on"] == today}
            assert {r["id"] for r in v["reports"]} == {k for k in eligible
                                                       if results[k].get("reported_on") == today}
            assert set(v["pending"]) == {k for k in eligible if results[k]["closed_on"] <= today
                                         and today < results[k]["known_on"]}
            assert all("url" not in r for r in v["news"])
            if replay.day < END:
                v = replay.advance()
        with pytest.raises(StopIteration):
            replay.advance()


def test_first_report_revisions_and_future_targets():
    replay = Replay(include_review=True)
    views = [replay.view()] + [replay.advance() for _ in range(87)]
    by_day = {v["day"]: v for v in views}
    key = "claims-2026-01-09"
    observed = [(v["day"], item["report"]) for v in views for item in v["reports"] if item["id"] == key]
    settled = [(v["day"], item["evidence"]) for v in views for item in v["rulings"] if item["id"] == key]
    assert len(observed) == len(settled) == 1
    assert observed[0][0] == "2026-02-05" and "231000" in observed[0][1] and "232000" not in observed[0][1]
    assert settled[0][0] == "2026-02-20" and "232000" in settled[0][1]
    assert key in by_day["2026-02-05"]["pending"]
    assert "payrolls-02-06" in by_day["2026-02-10"]["open"]
    assert "payrolls-02-06" in {x["id"] for x in by_day["2026-02-11"]["rulings"]}
    assert "cpi-02-11" in by_day["2026-02-12"]["open"]
    assert "cpi-02-11" in {x["id"] for x in by_day["2026-02-13"]["rulings"]}
    future = {q["id"] for v in views for q in v["new"] if q["target_date"] > END.isoformat()}
    answered = {r["id"] for v in views for r in v["rulings"]}
    assert len(future) == 41 and not future.intersection(answered)
    assert future <= set(views[-1]["open"] + views[-1]["pending"])
    assert "plurality-co" not in answered
    assert not any(q["id"] == "plurality-co" for v in views for q in v["new"])


def test_observable_threshold_and_retrospective_void():
    replay = Replay(include_review=True)
    views = [replay.view()] + [replay.advance() for _ in range(87)]
    by_day = {v["day"]: v for v in views}
    key = "earthquakes-3"
    assert key in by_day["2026-03-21"]["open"]
    assert all(key in by_day[f"2026-03-{day}"]["pending"] for day in range(22, 29))
    reports = [item["report"] for v in views for item in v["reports"] if item["id"] == key]
    assert len(reports) == 1 and "12 events" in reports[0] and "16 unique" not in reports[0]
    void = next(r for r in by_day["2026-01-28"]["rulings"] if r["id"] == "sp-2025-12-31")
    assert void["status"] == "void" and void["outcome"] is None
    assert void["evidence"] == "No verifiable settlement for this window."
    assert "later_observations" not in void


def test_conditional_forecast_with_two_real_markets():
    replay = Replay()
    while replay.day.isoformat() < "2026-01-07":
        replay.advance()
    given = {"payrolls-01-09": "150,000 or more", "core-01-13": "0.5% or higher"}
    replay.forecast("policy-us-01-28", [0.9, 0.1], given=given)
    replay.advance()
    replay.forecast("policy-us-01-28", [0.85, 0.15], given=given)
    assert len(replay.history) == 2
    replay.advance()
    with pytest.raises(ValueError, match="not open"):
        replay.forecast("policy-us-01-28", [0.85, 0.15], given=given)
    replay.forecast("policy-us-01-28", [0.85, 0.15], given={"core-01-13": "0.5% or higher"})


def test_future_changes_cannot_change_past_view(sample):
    path = sample / "resolutions.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    original = Replay(sample)
    rows[0].update(outcome="1", evidence="a different future", known_on="2026-01-06",
                   reported_on="2026-01-04", report="provisional number")
    write(path, rows)
    altered = Replay(sample)
    assert original.view() == altered.view()
    assert original.advance() == altered.advance()
    assert original.advance() == altered.advance()
    assert original.advance() != altered.advance()
    assert altered.advance()["reports"] == [{"id": "a", "report": "provisional number"}]
    rows[0]["reported_on"] = "2025-12-31"
    write(path, rows)
    with pytest.raises(ValueError, match="interim"):
        Replay(sample)


def test_supported_questions_preserve_original_review_and_hide_evidence():
    r = Replay(include_supported=True)
    views = [r.view()] + [r.advance() for _ in range(87)]
    questions = [q for v in views for q in v["new"]]
    assert len(questions) == 287
    ids = {q["id"] for q in questions}
    assert {"plurality-uganda", "ether-2026-02-04", "kilauea-3"} <= ids
    assert not {"plurality-co", "plurality-fr", "dissent-01-28"} & ids
    assert all(not {"sources", "reason", "verdict"} & q.keys() for q in questions)
    assert "plurality-uganda" not in Replay().view()["open"]


@pytest.mark.parametrize("change", ["future", "identity", "exclude", "uncertainty", "duplicate", "unknown"])
def test_supplement_cannot_override_ineligible_flags(sample, change):
    audits = list(map(json.loads, (sample / "audit.jsonl").read_text().splitlines()))
    audit = audits[4 if change == "exclude" else 3]
    audit.update(premises=dict(verdict="review"),
                 uncertainty=dict(verdict="review" if change == "uncertainty" else "pass"))
    write(sample / "audit.jsonl", audits)
    item = dict(id="absent" if change == "unknown" else audit["id"],
                question_sha256="bad" if change == "identity" else audit["question_sha256"],
                reason="Direct listing", sources=[dict(available_on="2026-01-01" if change == "future" else str(START),
                                                       url="https://example.org/list", input_sha256="a"*64)])
    write(sample / "supplement.jsonl", [item] * (2 if change == "duplicate" else 1))
    with pytest.raises(ValueError, match="[Ss]upplement"):
        Replay(sample, include_supported=True)
