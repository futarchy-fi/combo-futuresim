"""Read new 2026Q1 questions on a replay day. No scheduler, network or answer key."""
import csv
import json
from datetime import date
from pathlib import Path

CATALOGUE = Path(__file__).resolve().parents[1] / "data" / "2026Q1" / "questions.jsonl"
START, END = date(2025, 12, 31), date(2026, 3, 28)
FIELDS = ("id", "created_at", "target_date", "domain", "cluster", "kind", "question",
          "outcomes", "resolution_criteria")


def proposals(day: date):
    """Forecast at the end of this UTC day. Keep audit URLs outside agent prompts."""
    if not START <= day <= END:
        raise ValueError(f"Choose a replay day between {START} and {END}")
    with CATALOGUE.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            created = date.fromisoformat(row["created_at"])
            if created > day:
                break
            if created == day:
                yield {key: row[key] for key in FIELDS}


def write_table(stream):
    """Render the GitHub table from the single JSONL catalogue."""
    table = csv.writer(stream, lineterminator="\n")
    table.writerow(["Created", "Target", "Domain", "Question", "Kind", "Outcomes", "Resolution criteria"])
    for line in CATALOGUE.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        table.writerow([row["created_at"], row["target_date"], row["domain"], row["question"],
                        row["kind"], " / ".join(row["outcomes"]), row["resolution_criteria"]])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", type=date.fromisoformat)
    parser.add_argument("--jsonl", action="store_true", help="One forecast input per line")
    args = parser.parse_args()
    if not START <= args.day <= END:
        parser.error(f"Choose a replay day between {START} and {END}")
    for item in proposals(args.day):
        if args.jsonl:
            print(json.dumps(item, ensure_ascii=False))
        else:
            print(f"{item['id']}   {item['kind']}   target {item['target_date']}")
            print(item["question"])
            print(" / ".join(item["outcomes"]))
            print(item["resolution_criteria"], end="\n\n")
