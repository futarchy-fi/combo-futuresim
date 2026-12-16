from datetime import date
from decimal import Decimal

import pytest

from src.models import CHECKS, main, nondominated, pareto, reasoning_scores, results, weights_frontier


def test_paired_scores_use_the_same_report_and_checkpoint():
    originals = {r["Identifier"]: r for r in results("cutoff-map")}
    points = list(reasoning_scores())
    assert len({p[2] for p in points}) == len(points) == 28
    for when, score, identifier, row in points:
        assert date.fromisoformat(when) and identifier == row["Identifier"]
        assert row["Source"].startswith("https://")
        assert row["Variant"] in {"identified", "ambiguous"}
        assert row["HellaSwag examples"] == row["Examples"]
        a, b = Decimal(row["HellaSwag (%)"]), Decimal(row["ARC-Challenge (%)"])
        assert 0 <= a <= 100 and 0 <= b <= 100
        assert Decimal(str(score)) == (a + b) / 2
        if row["Model"] == "ChronoGPT 1.55B":
            # PIT evaluated this checkpoint again. The original series gives 41.6.
            assert a == Decimal("43.9") and "2607.11889" in row["Source"]
        else:
            assert row["Source"] == originals[identifier]["Score source"]
            assert row["HellaSwag (%)"] == originals[identifier]["HellaSwag (%)"]
    assert {p[3]["Model"]: p[1] for p in points if p[3]["Model"] in ("Talkie 13B base", "GPT-2 XL")} == {
        "Talkie 13B base": 42.7, "GPT-2 XL": 38.5,
    }


def test_weights_are_a_separate_frontier():
    eligible = [p for p in reasoning_scores()
                if p[3]["Access"] == "weights" and p[2] != "Qwen/Qwen3-4B"]
    assert len(eligible) == 22
    records = list(weights_frontier())
    assert records == sorted(p for p in eligible if not any(
        q[0] <= p[0] and q[1] >= p[1] and q[:2] != p[:2] for q in eligible))
    assert records[-1][:3] == ("2024-12-31", 53.65, "Diamegs/PIT-4B-202412")
    assert ("2018-12-31", 42.85) in [p[:2] for p in records]


def test_single_test_coverage_changes_the_earliest_pit_record():
    first = {}
    for metric in ("paired", "hellaswag"):
        first[metric] = next(p for p in weights_frontier(metric) if p[3]["Model"] == "PIT 4B")
    assert first["paired"][:2] == ("2024-12-31", 53.65)
    assert first["hellaswag"][:2] == ("2013-12-31", 59.2)
    records = list(weights_frontier("hellaswag"))
    assert len(records) == 12 and records[-1][:2] == ("2019-12-31", 72.4)


def test_tied_records_survive_only_at_the_first_cutoff():
    points = [(d, s, n, None) for d, s, n in [
        (1, 4, "b"), (1, 4, "a"), (1, 3, "c"), (2, 4, "d"), (3, 5, "e")]]
    assert [p[2] for p in nondominated(points)] == ["a", "b", "e"]


def test_weights_cannot_be_filtered_as_historical_versions(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["models", "--weights"])
    main()
    out = capsys.readouterr().out
    assert "1930\ttarget\t42.7" in out and "Wikipedia estimate" in out
    monkeypatch.setattr("sys.argv", ["models", "2025-12-31", "--weights"])
    with pytest.raises(SystemExit):
        main()


def test_verified_api_records_change_with_the_replay_date():
    recent = list(pareto("2026-12-17", "eci"))
    assert len(recent) == 6
    assert all(CHECKS[name]["Access"] == "verified" for _, _, name, _ in recent)
    assert recent[-1][:3] == ("2025-12-01", 162.56, "gpt-5.5-pro-2026-04-23")
    assert list(pareto("2025-12-31", "eci"))[-1][2] == "gpt-5.2-pro-2025-12-11"
