import json
import re
from datetime import date, datetime, time, timedelta, timezone
from statistics import mean
from urllib.parse import urlsplit

import pytest

from src.catalogue import CATALOGUE, END, START, proposals
from src.selection import MODEL, choose


def test_public_questions_are_ordered_and_dated():
    rows = [json.loads(line) for line in CATALOGUE.read_text(encoding="utf-8").splitlines()]
    assert len({q["id"] for q in rows}) == len({q["question"] for q in rows}) == len(rows)
    assert [(q["created_at"], q["id"]) for q in rows] == sorted((q["created_at"], q["id"]) for q in rows)
    assert {q["kind"] for q in rows} == {"binary", "ordered", "categorical"}
    assert {q["discovery"] for q in rows} == {"daily", "event"}
    horizons = []
    for q in rows:
        created = date.fromisoformat(q["created_at"])
        cutoff = datetime.combine(created, time(23, 59, 59), timezone.utc)
        horizons.append((date.fromisoformat(q["target_date"]) - created).days)
        assert START <= created <= END and horizons[-1] > 0
        assert q["question"].endswith("?") and "void" in q["resolution_criteria"].lower()
        assert len(set(q["outcomes"])) == len(q["outcomes"]) >= 2
        assert (q["kind"] == "binary") == (q["outcomes"] == ["No", "Yes"])
        assert not {"answer", "resolved_at", "resolution", "winner"} & q.keys()
        assert re.fullmatch("[0-9a-f]{64}", q["proposal_sha256"])
        assert q["sources"]
        for s in q["sources"]:
            url = urlsplit(s["url"])
            assert url.scheme in ("http", "https") and url.hostname and url.path.strip("/")
            assert re.fullmatch("[0-9a-f]{64}", s["input_sha256"])
            assert datetime.fromisoformat(s["published_at"]) <= datetime.fromisoformat(s["retrieved_as_of"]) <= cutoff
    assert 10 <= mean(horizons) <= 30


def test_replay_exposes_only_that_days_new_questions():
    replay = []
    for i in range((END - START).days + 1):
        day = START + timedelta(days=i)
        batch = list(proposals(day))
        assert batch and all(q["created_at"] == day.isoformat() for q in batch)
        assert all("sources" not in q and "proposal_sha256" not in q for q in batch)
        replay.extend(batch)
    assert [q["id"] for q in replay] == [json.loads(line)["id"] for line in CATALOGUE.read_text().splitlines()]
    assert any(date.fromisoformat(q["target_date"]) > END for q in batch)
    with pytest.raises(ValueError):
        list(proposals(END + timedelta(days=1)))


def test_ranker_checks_all_evidence_before_scoring():
    class Axis(str):
        def __matmul__(self, other):
            return int(self == other)

    stamp = "2026-01-02T23:59:59Z"
    lead = dict(text="x", stamp=stamp, as_of=stamp)
    packet = dict(day="2026-01-02", who=MODEL, source=[lead, dict(lead, text="y")], context=[],
                  menu=[dict(question="x", matches=[1]), dict(question="y", matches=[1])])
    assert choose(packet, Axis) == (1, 1)
    packet["context"] = [dict(lead, as_of="2026-01-03T00:00:00Z")]
    with pytest.raises(ValueError, match="window"):
        choose(packet, lambda _: pytest.fail("read future context"))
    packet["context"] = [dict(lead, stamp="2026-01-02T20:00:00-05:00")]
    with pytest.raises(ValueError, match="window"):
        choose(packet, Axis)
    packet.update(context=[], who="unpinned")
    with pytest.raises(ValueError, match="selector"):
        choose(packet, Axis)


def test_browse_table_matches_release():
    from io import StringIO
    from src.catalogue import write_table

    output = StringIO()
    write_table(output)
    assert output.getvalue() == CATALOGUE.with_name("browse.csv").read_text(encoding="utf-8")


def test_packet_binds_target_rule_and_lead():
    from src.selection import digest, verify

    stamp = "2026-02-01T23:59:59Z"
    lead = dict(kind="calendar", text="schedule", url="https://example.org/event", stamp=stamp, as_of=stamp)
    item = dict(question="Will it happen?", target_date="2026-02-16", resolution_criteria="Use the first release.")
    packet = dict(day="2026-02-01", who=MODEL, source=[lead], context=[lead], menu=[item], chosen=0, lead=0)
    row = dict(item, created_at=packet["day"], discovery="event", proposal_sha256=digest(packet),
               sources=[dict(source="calendar", url=lead["url"], published_at=stamp,
                             retrieved_as_of=stamp, input_sha256=digest(lead))])

    class Unit:
        def __matmul__(self, other):
            return 1

    def vector(_):
        return Unit()

    verify(row, packet, vector)
    for change in (dict(target_date="2026-02-17"), dict(resolution_criteria="Use revised figures."),
                   dict(sources=[]), dict(proposal_sha256="0" * 64)):
        with pytest.raises(ValueError):
            verify({**row, **change}, packet, vector)
