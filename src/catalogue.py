"""Read new questions on a replay day. No scheduler, network or answer key."""
import csv
import json
from datetime import date, datetime, timezone
from pathlib import Path

from src.selection import digest

CATALOGUE = Path(__file__).resolve().parents[1] / "data" / "2026Q1" / "questions.jsonl"
HISTORICAL = CATALOGUE.parent / "historical"
START, END = date(2025, 12, 31), date(2026, 3, 28)
DEVELOPMENT_END = date(2026, 1, 2)
GPT4O = "gpt-4o-2024-08-06"
GPT4O_START, GPT4O_END = date(2024, 8, 7), date(2024, 9, 30)
GPT4O_DIR = CATALOGUE.parents[1] / GPT4O
FIELDS = ("id", "created_at", "target_date", "domain", "cluster", "kind", "question",
          "outcomes", "resolution_criteria")


def historical_rows(directory=HISTORICAL):
    """Pair frozen proposals with the separate creation-day challenge."""
    with (directory / "questions.jsonl").open(encoding="utf-8") as questions, (
            directory / "audit.jsonl").open(encoding="utf-8") as audit:
        for line, check in zip(questions, audit, strict=True):
            q, a = json.loads(line), json.loads(check)
            if (q["id"] != a["id"] or digest(q) != a["question_sha256"]
                    or a["verdict"] not in ("pass", "review")):
                raise ValueError("Mismatched historical question and review")
            status = "review" if a.get("hold") else a["verdict"]
            if status == "pass":
                publisher = a.get("publisher")
                stamp = datetime.fromisoformat(publisher["published_at"]) if publisher else None
                if (stamp is None or stamp.tzinfo is None
                        or stamp.astimezone(timezone.utc).date().isoformat() > q["created_at"]):
                    raise ValueError("Missing or late historical publisher")
            if START <= date.fromisoformat(q["created_at"]) <= DEVELOPMENT_END:
                status = "development"
            yield q, status, a.get("hold") or a["reason"]


def replay_directory(day, historical):
    if historical and GPT4O_START <= day <= GPT4O_END:
        return GPT4O_DIR
    if START <= day <= END:
        return HISTORICAL if historical else CATALOGUE.parent
    raise ValueError(f"Choose {START} to {END} or use --historical for {GPT4O_START} to {GPT4O_END}")


def proposals(day: date, *, historical=False):
    """Forecast at the end of this UTC day. Keep audit URLs outside agent prompts."""
    directory = replay_directory(day, historical)
    if historical:
        for row, status, _ in historical_rows(directory):
            created = date.fromisoformat(row["created_at"])
            if created > day:
                break
            if created == day and status == "pass":
                yield {key: row[key] for key in FIELDS if key != "cluster"}
        return
    with CATALOGUE.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            created = date.fromisoformat(row["created_at"])
            if created > day:
                break
            if created == day:
                yield {key: row[key] for key in FIELDS}


def write_table(stream, *, historical=False, directory=HISTORICAL):
    """Render either GitHub table from its own frozen proposals."""
    table = csv.writer(stream, lineterminator="\n")
    columns = ["Created", "Target", "Domain", "Question", "Kind", "Outcomes", "Resolution criteria"]
    table.writerow(columns + (["Status", "Review"] if historical else []))
    rows = historical_rows(directory) if historical else (
        (json.loads(line),) for line in CATALOGUE.read_text(encoding="utf-8").splitlines())
    for row, *extra in rows:
        table.writerow([row["created_at"], row["target_date"], row["domain"], row["question"],
                        row["kind"], " / ".join(row["outcomes"]), row["resolution_criteria"], *extra])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=date.fromisoformat)
    parser.add_argument("--historical", action="store_true", help="Screened agent questions only")
    parser.add_argument("--jsonl", action="store_true", help="One forecast input per line")
    args = parser.parse_args()
    try:
        replay_directory(args.day, args.historical)
    except ValueError as exc:
        parser.error(str(exc))
    for item in proposals(args.day, historical=args.historical):
        if args.jsonl:
            print(json.dumps(item, ensure_ascii=False))
        else:
            print(f"{item['id']}   {item['kind']}   target {item['target_date']}")
            print(item["question"])
            print(" / ".join(item["outcomes"]))
            print(item["resolution_criteria"], end="\n\n")
