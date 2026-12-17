"""Daily research models. Print the planned calendar with python -m src.discovery 2026."""
import argparse
import csv
import sys
from datetime import date, datetime, timedelta, timezone

from .models import BY_NAME, CHECKS

# Explicit rosters keep a re-run independent of later benchmark scores.
GPT = ("gpt-5.2-pro-2025-12-11", "gpt-5.4-pro-2026-03-05", "gpt-5.5-pro-2026-04-23")
CLAUDE = ("claude-opus-4-5-20251101", "claude-opus-4-6", "claude-opus-4-7",
          "claude-opus-4-8", "claude-fable-5", "claude-opus-5", "claude-fable-5-1",
          "claude-opus-5-5", "claude-fable-5-2")
CONTROL = (GPT[0], CLAUDE[0])


def check_version(day, name):
    model = BY_NAME[name]
    if not model.cutoff or not model.predates(day.isoformat()) or CHECKS[name]["Access"] != "verified":
        raise ValueError(f"Unverified or too recent for {day}: {name}")
    return name


def pair(day, *, control=False):
    """Plan from the first complete UTC day after release. Never demote on access failure."""
    def choose(roster):
        selected = roster[0]
        if not control:
            for name in roster[1:]:
                release = BY_NAME[name].snapshot
                if not release:
                    raise ValueError(f"Missing fixed release date for {name}")
                if release < day.isoformat():
                    selected = name
        return check_version(day, selected)
    return choose(GPT), choose(CLAUDE)


def to_run(day):
    """Run a shared version once, even when it belongs to both series."""
    if day >= datetime.now(timezone.utc).date():
        raise ValueError("Research requires a completed UTC day")
    return tuple(dict.fromkeys(pair(day, control=True) + pair(day)))


def schedule(year):
    day = date(year, 1, 1) - timedelta(days=1)
    while day < date(year + 1, 1, 1):
        yield day, "warmup" if day.year < year else "benchmark", *pair(day, control=True), *pair(day)
        day += timedelta(days=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int)
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["day", "role", "control_gpt", "control_claude", "rolling_gpt", "rolling_claude"])
    out.writerows(schedule(args.year))
