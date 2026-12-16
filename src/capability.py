"""Cutoff frontiers across eras. Run python -m src.capability [--hellaswag]."""
import argparse
from hashlib import sha256
from statistics import linear_regression, median
from typing import NamedTuple

from .models import BY_NAME, CHECKS, cutoff_bound, nondominated, reasoning_scores, results


class Point(NamedTuple):
    date: str
    score: float
    name: str
    access: str
    basis: str


def calibration():
    """Relate mean accuracy to the published index. Score each omitted model once."""
    scores = {r["Model"]: float(r["ECI"]) for r in results("eci")}
    x, y = [], []
    for r in results("eci-overlap"):
        x.append((float(r["HellaSwag (%)"]) + float(r["ARC-Challenge (%)"])) / 2)
        y.append(scores[r["Model"]])
    errors = []
    for i, target in enumerate(y):
        a, b = linear_regression(x[:i] + x[i+1:], y[:i] + y[i+1:])
        errors.append(abs(a * x[i] + b - target))
    return linear_regression(x, y), (min(x), max(x)), median(errors)


def composed():
    """Published ECI wins. Only paired results can fill an unscored checkpoint."""
    extra = {"Llama 2-70B": "meta-llama/Llama-2-70b-hf",
             "Llama 3.1-405B": "meta-llama/Llama-3.1-405B",
             "Falcon-40B": "tiiuae/falcon-40b", "Falcon-180B": "tiiuae/falcon-180B"}
    historical = {r["Identifier"]: r for r in results("cutoff-map")}
    published = set()
    for r in results("eci"):
        name = r["Catalogue ID"] or extra.get(r["Model"])
        if not name:
            continue
        if name in BY_NAME and BY_NAME[name].cutoff:
            when, access = BY_NAME[name].cutoff_bound(), CHECKS[name]["Access"]
        elif name in historical:
            h = historical[name]
            when, access = cutoff_bound(h["Cutoff"]), h["Access"]
        else:
            continue
        published.add(name)
        yield Point(when, float(r["ECI"]), name, access, "Epoch")
    (a, b), (low, high), _ = calibration()
    for when, score, name, r in reasoning_scores():
        if name not in published and r["Variant"] == "identified":
            method = "estimate" if low <= score <= high else "extrapolation"
            yield Point(when, a * score + b, name, r["Access"], method)


def sample_order():
    """Zero-based validation row numbers. Reserve the first 16 for prompt checks."""
    def key(i):
        return sha256(f"mnx-hellaswag-2026-v1/{i}".encode()).digest()
    return sorted(range(10042), key=key)[16:1040]


def sample_scores(rows):
    """Score all models on the same rows. Never drop a miss or an incomplete row."""
    # An explicit abstention ("-") counts as a miss. Blanks are invalid.
    correct = {}
    for i, r in zip(sample_order(), rows, strict=True):
        if not correct:
            correct = dict.fromkeys(sorted(r.keys() - {"Row", "Key"}), 0)
            if not correct or not correct.keys() <= BY_NAME.keys():
                raise ValueError("Missing or unknown model in HellaSwag sample")
        if (r.get("Row") != str(i) or r.keys() != correct.keys() | {"Row", "Key"}
                or r["Key"] not in ("A", "B", "C", "D")
                or any(r[k] not in ("A", "B", "C", "D", "-") for k in correct)):
            raise ValueError("Invalid HellaSwag row or response")
        for name in correct:
            correct[name] += r[name] == r["Key"]
    return correct


def hellaswag():
    """Use the shared sample for retested endpoints and published scores elsewhere."""
    counts = sample_scores(results("hellaswag-sample"))
    for name, correct in counts.items():
        yield Point(BY_NAME[name].cutoff_bound(), correct * 100 / 1024, name, CHECKS[name]["Access"], "sample")
    ambiguous = {r["Identifier"] for r in results("reasoning") if r["Variant"] != "identified"}
    for r in results("cutoff-map"):
        name = r["Identifier"]
        if name not in counts and r["HellaSwag (%)"]:
            yield Point(cutoff_bound(r["Cutoff"]), float(r["HellaSwag (%)"]), name,
                        "ambiguous" if name in ambiguous else r["Access"], r["Score from"])


def records(points, live=False):
    """Live adds the unpinned endpoints that answered the entire shared sample."""
    aliases = set(sample_scores(results("hellaswag-sample"))) if live else set()
    return nondominated(p for p in points if p.access in ("weights", "verified")
                        or (p.access == "alias" and p.name in aliases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hellaswag", action="store_true", help="use HellaSwag accuracy in percent")
    parser.add_argument("--live", action="store_true", help="allow tested, unpinned aliases to set records")
    args = parser.parse_args()
    print("cutoff_bound", "score", "model", "access", "source", sep="\t")
    for p in records(hellaswag() if args.hellaswag else composed(), args.live):
        print(p.date, f"{p.score:.2f}", p.name, p.access, p.basis, sep="\t")
