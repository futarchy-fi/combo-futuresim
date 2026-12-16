import json

from src.catalogue import CATALOGUE
from src.selection import digest


def test_both_blind_reviews_cover_exact_catalogue_and_stricter_verdict_wins():
    questions = CATALOGUE.read_text(encoding="utf-8").splitlines()
    audit = CATALOGUE.with_name("audit.jsonl").read_text(encoding="utf-8").splitlines()
    order = ("pass", "review", "exclude")
    assert len(audit) == len(questions) == 306
    for q, a in zip(map(json.loads, questions), map(json.loads, audit), strict=True):
        assert q["id"] == a["id"] and digest(q) == a["question_sha256"]
        pair = [a["premises"], a["uncertainty"]]
        assert all(r["reason"].strip() for r in pair)
        assert a["verdict"] == max((r["verdict"] for r in pair), key=order.index)
