"""Replay a private 2026Q1 proposal packet using its original normalized vectors."""
from datetime import date, datetime, time, timezone
from hashlib import sha256
import json

from src.models import BY_NAME

MODEL = "BAAI/bge-small-en-v1.5@5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def choose(packet, vector):
    """Return (question index, source index). The caller supplies unit CLS vectors."""
    day = date.fromisoformat(packet["day"])
    cutoff = datetime.combine(day, time(23, 59, 59), timezone.utc)
    if packet["who"] != MODEL or not BY_NAME[MODEL].predates(packet["day"]):
        raise ValueError("Wrong selector version")
    sources, context = packet["source"], packet["context"]
    for item in sources + context:
        if not datetime.fromisoformat(item["stamp"]) <= datetime.fromisoformat(item["as_of"]) <= cutoff:
            raise ValueError("Evidence outside the replay window")
    primary = [vector(s["text"]) for s in sources]
    background = [vector(s["text"]) for s in context]
    scores = []
    for i, option in enumerate(packet["menu"]):
        q = vector(option["question"])
        # News candidates require a matching entity or topic in the lead.
        eligible = option.get("matches", range(len(primary)))
        j = max(eligible, key=lambda k: q @ primary[k])
        score = float(q @ primary[j])
        if background:
            score = (score + max(float(q @ v) for v in background)) / 2
        scores.append((score, i, j))
    return max(scores, key=lambda item: item[0])[1:]


def verify(row, packet, vector):
    """Link a published question to its archived lead, menu and winning option."""
    if digest(packet) != row["proposal_sha256"] or packet["day"] != row["created_at"]:
        raise ValueError("Wrong proposal packet")
    i, j = choose(packet, vector)
    if (i, j) != (packet["chosen"], packet["lead"]):
        raise ValueError("Selection changed on replay")
    item = packet["menu"][i]
    terms = {k: v for k, v in item.items() if k != "matches"}
    expected = dict(terms, created_at=packet["day"], discovery="event" if packet["context"] else "daily")
    if expected != {k: v for k, v in row.items() if k not in ("sources", "proposal_sha256")}:
        raise ValueError("Question terms differ from the proposal")
    leads = packet["source"] if packet["context"] else [packet["source"][j]]
    sources = [dict(source=s["kind"], url=s["url"], published_at=s["stamp"],
                    retrieved_as_of=s["as_of"], input_sha256=digest(s)) for s in leads]
    if sources != row["sources"]:
        raise ValueError("Wrong source for the selected question")
