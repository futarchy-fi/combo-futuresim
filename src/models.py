"""Dated model evidence for historical question writers. Run python -m src.models [YYYY-MM-DD]."""
import csv
from datetime import date
from pathlib import Path
from typing import NamedTuple


class Model(NamedTuple):
    name: str
    cutoff: str | None  # Preserve the publisher's precision.
    basis: str
    snapshot: str | None  # A fixed version that already existed on this date.
    source: str
    note: str = ""

    def predates(self, day: str) -> bool:
        # Even post-training must predate the replay. Historical corpus dates alone
        # cannot establish that. Hosted aliases without a fixed version stay out.
        day = date.fromisoformat(day).isoformat()
        if self.snapshot is None or self.snapshot >= day:
            return False
        return self.cutoff is None or day[:len(self.cutoff)] > self.cutoff


with (Path(__file__).resolve().parents[1] / "data" / "models.csv").open(encoding="utf-8", newline="") as fp:
    rows = csv.reader(fp)
    if next(rows) != ["Model", "Cutoff", "Meaning", "Fixed version by", "Source", "Notes"]:
        raise ValueError("Unexpected model catalogue header")
    MODELS = tuple(Model(name, cutoff or None, basis, snapshot or None, source, note)
                   for name, cutoff, basis, snapshot, source, note in rows)

BY_NAME = {m.name: m for m in MODELS}

if __name__ == "__main__":
    import sys
    day = date.fromisoformat(sys.argv[1]).isoformat() if len(sys.argv) > 1 else None
    print("model\tcutoff\tbasis\tsnapshot\tpredates_day\tsource\tnote")
    for m in MODELS:
        print(m.name, m.cutoff or "-", m.basis, m.snapshot or "-",
              m.predates(day) if day else "-", m.source, m.note, sep="\t")
