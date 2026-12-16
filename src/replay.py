"""Offline Q1 replay. Run this on the host and give the forecaster only the daily view."""
import argparse
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
import json
from math import fsum, isclose, isfinite
from pathlib import Path

from src.catalogue import CATALOGUE, END, FIELDS, START
from src.selection import digest


def _rows(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def _date(value):
    day = date.fromisoformat(value)
    if value != day.isoformat():
        raise ValueError("Expected YYYY-MM-DD")
    return day


class Replay:
    """One forecaster, daily UTC decisions and append-only revisions."""

    def __init__(self, directory: Path = CATALOGUE.parent, *, include_review=False, include_supported=False):
        self._questions = {}
        self._results = {}
        self._news = {}
        self._history = []
        self._day = START
        supplements = {}
        if include_supported:
            for row in _rows(directory / "supplement.jsonl"):
                if row["id"] in supplements:
                    raise ValueError("Duplicate supplement")
                supplements[row["id"]] = row
        files = (_rows(directory / f"{name}.jsonl") for name in ("questions", "audit", "resolutions"))
        seen = set()
        for q, audit, result in zip(*files, strict=True):
            key = q["id"]
            if (key in seen or key != audit["id"] or key != result["id"]
                    or digest(q) != audit["question_sha256"]):
                raise ValueError("Mismatched catalogue, audit or results")
            seen.add(key)
            created = _date(q["created_at"])
            stop = _date(result["closed_on"])
            known = result["known_on"]
            status = result["status"]
            outcome = result["outcome"]
            if (not START <= created <= END or stop <= created
                    or status not in ("resolved", "void", "unresolved")
                    or (result.get("retrospective_only") and status != "void")
                    or (known is None) != (status == "unresolved")
                    or (known is not None and _date(known) < stop)
                    or (status == "resolved" and outcome not in q["outcomes"])
                    or (status != "resolved" and outcome is not None)):
                raise ValueError("Invalid ruling or time order")
            if "reported_on" in result or "report" in result:
                if (not result.get("report") or not result.get("reported_on") or known is None
                        or not stop <= _date(result["reported_on"]) < _date(known)):
                    raise ValueError("Invalid interim report")
            if result.get("first_public_at"):
                stamp = datetime.fromisoformat(result["first_public_at"])
                if (known is None or stamp.tzinfo is None
                        or not stop <= stamp.astimezone(timezone.utc).date() <= _date(known)):
                    raise ValueError("Invalid public timestamp")
            verdict = audit["verdict"]
            if verdict not in ("pass", "review", "exclude"):
                raise ValueError("Unknown review status")
            extra = supplements.pop(key, None)
            if extra is not None:
                if (verdict != "review" or audit["premises"]["verdict"] != "review"
                        or audit["uncertainty"]["verdict"] != "pass"
                        or extra["question_sha256"] != audit["question_sha256"]
                        or not extra["sources"] or not extra["reason"]
                        or any(_date(s["available_on"]) > created or not s["url"] or not s["input_sha256"]
                               for s in extra["sources"])):
                    raise ValueError("Invalid supplemental evidence")
            if verdict == "exclude" or (verdict == "review" and not include_review and extra is None):
                continue
            self._questions[key] = {field: q[field] for field in FIELDS}
            if result.get("retrospective_only"):
                # Archive availability today was unknowable on the historical deadline.
                result["evidence"] = "No verifiable settlement for this window."
            self._results[key] = result
        if supplements:
            raise ValueError("Supplement for unknown question")
        if not seen:
            raise ValueError("Empty replay")
        for item in _rows(directory / "news.jsonl"):
            day = _date(item["day"])
            published = datetime.fromisoformat(item["published_at"])
            if (not START <= day <= END or published.tzinfo is None
                    or published.astimezone(timezone.utc).date() != day):
                raise ValueError("Wrong day for news item")
            self._news.setdefault(day, []).append(
                {k: item[k] for k in ("published_at", "publisher", "headline")})

    @property
    def day(self):
        return self._day

    @property
    def history(self):
        return deepcopy(self._history)

    def _open(self, key):
        return (key in self._questions and self._questions[key]["created_at"] <= self.day.isoformat()
                < self._results[key]["closed_on"])

    def view(self):
        """End-of-day arrivals and market state. Never expose future IDs or timing metadata."""
        today = self.day.isoformat()
        return deepcopy(dict(
            day=today, news=self._news.get(self.day, []),
            new=[q for q in self._questions.values() if q["created_at"] == today],
            open=[key for key in self._questions if self._open(key)],
            pending=[k for k, r in self._results.items() if r["closed_on"] <= today
                     and (r["known_on"] is None or today < r["known_on"])],
            reports=[{"id": k, "report": r["report"]} for k, r in self._results.items()
                     if r.get("reported_on") == today],
            rulings=[{k: r[k] for k in ("id", "status", "outcome", "evidence")}
                     for r in self._results.values() if r["known_on"] == today],
        ))

    def advance(self):
        if self.day == END:
            raise StopIteration
        self._day += timedelta(days=1)
        return self.view()

    def forecast(self, key, probabilities, *, given=None):
        """Probabilities follow the printed outcome order. Conditions are joint, all must hold."""
        conditions = {} if given is None else given
        if not isinstance(conditions, dict) or key in conditions:
            raise ValueError("Use a map of distinct other markets")
        if not self._open(key) or any(not self._open(k) for k in conditions):
            raise ValueError("Market is not open")
        if any(label not in self._questions[k]["outcomes"] for k, label in conditions.items()):
            raise ValueError("Unknown condition label")
        p = list(probabilities)
        if (len(p) != len(self._questions[key]["outcomes"])
                or any(type(v) not in (float, int) or not 0 <= v <= 1 or not isfinite(v) for v in p)
                or not isclose(fsum(p), 1, rel_tol=0, abs_tol=1e-9)):
            raise ValueError("Provide one probability per outcome, summing to one")
        self._history.append(dict(day=self.day.isoformat(), id=key, probabilities=p,
                                  given=dict(sorted(conditions.items()))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", nargs="?", type=date.fromisoformat, help="Omit for the full JSONL stream")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--include-review", action="store_true")
    options.add_argument("--include-supported", action="store_true", help="Add only flags with supplemental evidence")
    args = parser.parse_args()
    if args.day and not START <= args.day <= END:
        parser.error(f"Choose a day from {START} through {END}")
    replay = Replay(include_review=args.include_review, include_supported=args.include_supported)
    frame = replay.view()
    while True:
        if args.day is None or replay.day == args.day:
            print(json.dumps(frame, ensure_ascii=False))
        if replay.day == END or replay.day == args.day:
            break
        frame = replay.advance()
