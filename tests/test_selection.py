from hashlib import sha256

import pytest

from src.selection import MODEL, choose, digest, verify


class UnitVector(tuple):
    def __matmul__(self, other):
        return sum(left * right for left, right in zip(self, other, strict=True))


VECTORS = {
    "s0": UnitVector((1.0, 0.0)),
    "s1": UnitVector((0.0, 1.0)),
    "b0": UnitVector((0.0, 1.0)),
    "east": UnitVector((1.0, 0.0)),
    "north": UnitVector((0.0, 1.0)),
    "blend": UnitVector((0.8, 0.6)),
}


def vector(text):
    return VECTORS[text]


def source(text):
    return dict(text=text, kind="news", url=f"https://example.org/{text}",
                stamp="2026-01-05T12:00:00+00:00", as_of="2026-01-05T13:00:00+00:00")


def packet(*, menu=None, context=None):
    return dict(day="2026-01-05", who=MODEL, source=[source("s0"), source("s1")],
                context=[] if context is None else context,
                menu=[dict(id="east", question="blend", outcomes=["yes", "no"]),
                      dict(id="north", question="north", outcomes=["yes", "no"])]
                if menu is None else menu,
                chosen=1, lead=1)


def row_for(packet_data):
    chosen = packet_data["menu"][packet_data["chosen"]]
    row = {key: value for key, value in chosen.items() if key != "matches"}
    leads = packet_data["source"] if packet_data["context"] else [packet_data["source"][packet_data["lead"]]]
    row.update(created_at=packet_data["day"],
               discovery="event" if packet_data["context"] else "daily",
               proposal_sha256=digest(packet_data),
               sources=[dict(source=lead["kind"], url=lead["url"],
                             published_at=lead["stamp"], retrieved_as_of=lead["as_of"],
                             input_sha256=digest(lead)) for lead in leads])
    return row


def test_digest_canonical_order_and_unicode():
    first = {"items": ["mañana", "🌍"], "café": "雪"}
    reordered = {"café": "雪", "items": ["mañana", "🌍"]}
    assert digest(first) == digest(reordered)
    assert digest(first) == sha256('{"café":"雪","items":["mañana","🌍"]}'.encode()).hexdigest()
    assert digest(first) != digest({"café": "雨", "items": ["mañana", "🌍"]})


def test_choose_selects_highest_scoring_option_and_lead():
    assert all(sum(component ** 2 for component in coordinates) == pytest.approx(1)
               for coordinates in VECTORS.values())
    assert choose(packet(), vector) == (1, 1)
    assert choose(packet(menu=[dict(question="blend")]), vector) == (0, 0)


def test_choose_rejects_wrong_selector_model():
    candidate = packet()
    candidate["who"] = "different selector"
    with pytest.raises(ValueError, match="Wrong selector version"):
        choose(candidate, vector)


@pytest.mark.parametrize("location", ["source", "context"])
@pytest.mark.parametrize("stamp,as_of", [
    ("2026-01-05T14:00:00+00:00", "2026-01-05T13:00:00+00:00"),
    ("2026-01-05T12:00:00+00:00", "2026-01-06T00:00:00+00:00"),
])
def test_choose_rejects_evidence_outside_replay_window(location, stamp, as_of):
    candidate = packet(context=[source("b0")])
    candidate[location][0].update(stamp=stamp, as_of=as_of)
    with pytest.raises(ValueError, match="Evidence outside the replay window"):
        choose(candidate, vector)


@pytest.mark.parametrize("reversed_order,expected", [(False, (1, 0)), (True, (0, 0))])
def test_choose_honors_per_option_matches(reversed_order, expected):
    options = [dict(question="east", matches=[1]), dict(question="blend", matches=[0])]
    if reversed_order:
        options.reverse()
    assert choose(packet(menu=options), vector) == expected


def test_choose_averages_primary_and_background_similarity():
    options = [dict(question="east"), dict(question="north"), dict(question="blend")]
    candidate = packet(menu=options)
    candidate["source"] = [source("s0")]
    assert choose(candidate, vector) == (0, 0)
    candidate["context"] = [source("b0")]
    assert choose(candidate, vector) == (2, 0)


def test_verify_accepts_daily_packet_with_only_winning_lead():
    candidate = packet()
    row = row_for(candidate)
    assert row["discovery"] == "daily"
    assert len(row["sources"]) == 1
    assert row["sources"][0]["url"] == candidate["source"][1]["url"]
    assert verify(row, candidate, vector) is None


def test_verify_accepts_event_packet_with_all_source_leads():
    candidate = packet(context=[source("b0")])
    row = row_for(candidate)
    assert row["discovery"] == "event"
    assert len(row["sources"]) == len(candidate["source"]) == 2
    assert [item["url"] for item in row["sources"]] == [item["url"] for item in candidate["source"]]
    assert verify(row, candidate, vector) is None


def test_verify_rejects_proposal_digest_mismatch():
    candidate = packet()
    row = row_for(candidate)
    row["proposal_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Wrong proposal packet"):
        verify(row, candidate, vector)


def test_verify_rejects_created_at_day_mismatch():
    candidate = packet()
    row = row_for(candidate)
    row["created_at"] = "2026-01-06"
    with pytest.raises(ValueError, match="Wrong proposal packet"):
        verify(row, candidate, vector)


def test_verify_rejects_selection_replay_mismatch():
    candidate = packet()
    candidate["lead"] = 0
    row = row_for(candidate)
    with pytest.raises(ValueError, match="Selection changed on replay"):
        verify(row, candidate, vector)


@pytest.mark.parametrize("field,value", [("question", "altered question"), ("outcomes", ["other"])])
def test_verify_rejects_altered_question_terms(field, value):
    candidate = packet()
    row = row_for(candidate)
    row[field] = value
    with pytest.raises(ValueError, match="Question terms differ"):
        verify(row, candidate, vector)


@pytest.mark.parametrize("field", ["source", "url", "published_at", "retrieved_as_of", "input_sha256"])
def test_verify_rejects_altered_source_metadata(field):
    candidate = packet(context=[source("b0")])
    row = row_for(candidate)
    row["sources"][0][field] = "tampered"
    with pytest.raises(ValueError, match="Wrong source"):
        verify(row, candidate, vector)
