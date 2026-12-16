"""Dated model evidence for historical question writers. Run python -m src.models [YYYY-MM-DD]."""
import argparse
import calendar
import csv
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import NamedTuple


def cutoff_bound(cutoff):
    """Use the end of a reported month or year, preserving the original label."""
    if not cutoff or len(cutoff) == 10:
        return cutoff
    if len(cutoff) == 4:
        return cutoff + "-12-31"
    year, month = map(int, cutoff.split("-"))
    return date(year, month, calendar.monthrange(year, month)[1]).isoformat()


class Model(NamedTuple):
    name: str
    cutoff: str | None  # Preserve the publisher's precision.
    basis: str
    snapshot: str | None  # A fixed version that already existed on this date.
    source: str
    note: str = ""

    def cutoff_bound(self):
        return cutoff_bound(self.cutoff)

    def predates(self, day: str) -> bool:
        # Even post-training must predate the replay. Historical corpus dates alone
        # cannot establish that. Hosted aliases without a fixed version stay out.
        day = date.fromisoformat(day).isoformat()
        if self.snapshot is None or self.snapshot >= day:
            return False
        return self.cutoff is None or day[:len(self.cutoff)] > self.cutoff


DATA = Path(__file__).resolve().parents[1] / "data"
with (DATA / "models.csv").open(encoding="utf-8", newline="") as fp:
    rows = csv.reader(fp)
    if next(rows) != ["Model", "Cutoff", "Meaning", "Fixed version by", "Source", "Notes"]:
        raise ValueError("Unexpected model catalogue header")
    MODELS = tuple(Model(name, cutoff or None, basis, snapshot or None, source, note)
                   for name, cutoff, basis, snapshot, source, note in rows)

BY_NAME = {m.name: m for m in MODELS}


def results(name):
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as fp:
        yield from csv.DictReader(fp)


CHECKS = {r["Model"]: r for r in results("checks")}


def writing_counts(rows):
    """One opportunity per topic. Preserve abstentions and reviewer disagreements."""
    counts = defaultdict(lambda: [0, 0, 0, 0])  # offered, drafted, both passed, split
    offered = defaultdict(set)
    prompts = {}
    for row in rows:
        writer = row["Writer"]
        key = row["Day"], row["Topic"]
        if (key in offered[writer] or not BY_NAME[writer].predates(row["Day"]) or not row["Input SHA256"]
                or prompts.setdefault(key, row["Input SHA256"]) != row["Input SHA256"]):
            raise ValueError("Duplicate, ineligible or unmatched writing trial")
        offered[writer].add(key)
        pair = row["Opus"], row["GPT"]
        counts[writer][0] += 1
        if pair == ("skip", "skip"):
            continue
        if any(not v or (v != "pass" and not set(v.split()) <= {"grounded", "open", "clear"})
               for v in pair):
            raise ValueError("Incomplete writing review")
        counts[writer][1] += 1
        counts[writer][2] += pair == ("pass", "pass")
        counts[writer][3] += pair.count("pass") == 1
    if any(keys != prompts.keys() for keys in offered.values()):
        raise ValueError("Different opportunities across writers")
    return dict(counts)


def ranked(day, benchmark):
    """Retrospective comparison only. Score tables never enter generation."""
    day = date.fromisoformat(day).isoformat()
    if benchmark == "writing":
        # The diagnostic dates were selected because of known failures in the baseline.
        sample = (r for r in results("writing") if r["Sample"] == "calendar")
        for name, (n, tried, passed, split) in writing_counts(sample).items():
            if BY_NAME[name].predates(day):
                yield passed / n, name, f"{passed}/{n} passed both, {tried} drafted, {split} split"
        return
    score, unit, label = {"eci": ("ECI", "Benchmarks", "Model"),
                          "forecastbench": ("Brier index", "Predictions", "Forecaster")}[benchmark]
    for row in results(benchmark):
        name = row["Catalogue ID"]
        if name and BY_NAME[name].predates(day) and row["Released"] < day:
            interval = f" [{row['Low']}, {row['High']}]" if row["Low"] else ""
            yield float(row[score]), name, f"{row[label]}{interval} ({row[unit]} {unit.lower()})"


def frontier(day):
    """First release to set each new high, including models without a fixed API version."""
    day = date.fromisoformat(day).isoformat()
    best = float("-inf")
    for row in sorted(results("eci"), key=lambda r: (r["Released"], -float(r["ECI"]))):
        if row["Released"] < day and float(row["ECI"]) > best:
            best = float(row["ECI"])
            yield row


def pareto(day, benchmark, *, by_version=False, include_unavailable=False):
    """Compare runnable versions by default. Keep ties and never infer a missing cutoff."""
    points = []
    for score, name, evidence in ranked(day, benchmark):
        if not include_unavailable and CHECKS[name]["Access"] != "verified":
            continue
        model = BY_NAME[name]
        when = model.snapshot if by_version else model.cutoff_bound()
        if when:
            points.append((when, score, name, evidence))
    yield from nondominated(points)


def nondominated(points):
    """Earlier dates and higher scores are preferable. Keep exact ties."""
    best = float("-inf")
    last = None
    for when, score, name, evidence in sorted(points, key=lambda p: (p[0], -p[1], p[2])):
        if score > best or (when, score) == last:
            best = score
            last = when, score
            yield when, score, name, evidence


def reasoning_scores():
    """Pair two tests from one report. Some checkpoints have no second test."""
    models = {r["Identifier"]: r for r in results("cutoff-map")}
    for row in results("reasoning"):
        name = row["Identifier"]
        model = models[name]
        when = cutoff_bound(model["Cutoff"])
        mean = (float(row["HellaSwag (%)"]) + float(row["ARC-Challenge (%)"])) / 2
        yield when, round(mean, 2), name, {**model, **row, "Score from": "table", "Score source": row["Source"]}


def weights_frontier(metric="paired"):
    """Readable files with identifiable variants. No inference or replay claim."""
    if metric == "paired":
        points = reasoning_scores()
    elif metric == "hellaswag":
        points = ((cutoff_bound(r["Cutoff"]), float(r["HellaSwag (%)"]), r["Identifier"], r)
                  for r in results("cutoff-map") if r["HellaSwag (%)"])
    else:
        raise ValueError(metric)
    ambiguous = {r["Identifier"] for r in results("reasoning") if r["Variant"] != "identified"}
    return nondominated(p for p in points if p[3]["Access"] == "weights" and p[2] not in ambiguous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day", nargs="?", type=date.fromisoformat)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rank", choices=("eci", "forecastbench", "writing"),
                       help="compare fixed versions released before the specified day")
    group.add_argument("--frontier", action="store_true", help="general capability records by release")
    group.add_argument("--weights", nargs="?", const="paired", choices=("paired", "hellaswag"),
                       help="historical weight files by cutoff and mean HellaSwag/ARC-Challenge accuracy or HellaSwag alone")
    group.add_argument("--pareto", choices=("eci", "forecastbench", "writing"),
                       help="best score by cutoff among eligible versions verified to run")
    parser.add_argument("--by-version", action="store_true", help="use fixed version dates for --pareto")
    parser.add_argument("--include-unavailable", action="store_true",
                        help="include retired and unverified versions in --pareto")
    args = parser.parse_args()
    day = args.day.isoformat() if args.day else None
    if (args.by_version or args.include_unavailable) and not args.pareto:
        parser.error("--by-version and --include-unavailable require --pareto")
    if args.weights:
        if day:
            parser.error("--weights compares reconstructed corpora and takes no replay date")
        print("cutoff", "basis", args.weights + "_pct", "model", "identifier", sep="\t")
        for _, score, identifier, model in weights_frontier(args.weights):
            print(model["Cutoff"], model["Basis"], score, model["Model"], identifier, sep="\t")
        return
    fields = ("Access", "Checked", "Test scope", "Published result")
    benchmark = args.pareto or args.rank
    if benchmark:
        if not day:
            parser.error("--rank and --pareto require a replay date")
        if args.pareto:
            points = pareto(day, benchmark, by_version=args.by_version,
                            include_unavailable=args.include_unavailable)
            rows = ((s, m, e) for _, s, m, e in points)
        else:
            rows = sorted(ranked(day, benchmark), reverse=True)
        print("model", "cutoff", "fixed_by", benchmark, "evidence", *fields, sep="\t")
        for score, name, evidence in rows:
            model = BY_NAME[name]
            value = f"{score:.1%}" if benchmark == "writing" else str(score)
            print(name, model.cutoff or "-", model.snapshot, value, evidence,
                  *(CHECKS[name][k] or "-" for k in fields), sep="\t")
        return
    if args.frontier:
        print("released\tmodel\tECI\tfixed_version")
        for row in frontier(day or date.max.isoformat()):
            model = BY_NAME.get(row["Catalogue ID"])
            print(row["Released"], row["Model"], row["ECI"],
                  model.name if model and model.predates(day or date.max.isoformat()) else "-", sep="\t")
        return
    columns = ("eci", "forecastbench", "writing")
    scores = defaultdict(list)
    for column in columns:
        for score, name, _ in ranked(day or date.max.isoformat(), column):
            scores[name, column].append(f"{score:.1%}" if column == "writing" else str(score))
    print("model", "cutoff", "basis", "snapshot", "predates_day", *columns, *fields,
          "test_source", "source", "note", sep="\t")
    for m in MODELS:
        print(m.name, m.cutoff or "-", m.basis, m.snapshot or "-",
              m.predates(day) if day else "-", *(", ".join(scores[m.name, k]) or "-" for k in columns),
              *(CHECKS[m.name][k] or "-" for k in fields), CHECKS[m.name]["Source"] or "-",
              m.source, m.note, sep="\t")


if __name__ == "__main__":
    main()
