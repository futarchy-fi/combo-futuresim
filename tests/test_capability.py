from datetime import date
from decimal import Decimal
from statistics import linear_regression, median

import pytest

from src.capability import calibration, composed, hellaswag, records, sample_scores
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
    assert len(records) == 13 and records[-2][:2] == ("2019-12-31", 72.4)
    assert records[-1][:2] == ("2023-02-28", 85.28)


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
    assert len(recent) == 9
    assert all(CHECKS[name]["Access"] == "verified" for _, _, name, _ in recent)
    assert recent[-4][:3] == ("2025-12-01", 162.56, "gpt-5.5-pro-2026-04-23")
    assert recent[-1][:3] == ("2026-06-30", 172.26, "claude-fable-5-2")
    assert list(pareto("2025-12-31", "eci"))[-1][2] == "gpt-5.2-pro-2025-12-11"


def test_published_index_takes_priority_and_estimates_have_two_tests():
    overlap = list(results("eci-overlap"))
    assert len({r["Model"] for r in overlap}) == len(overlap) == 49
    (a, b), bounds, error = calibration()
    assert bounds == (41.4, 92.25)
    assert error == pytest.approx(6.99, abs=.01)
    points = {p.name: p for p in composed()}
    assert len(points) == len(list(composed())) == 79
    assert sum(p.basis == "Epoch" for p in points.values()) == 56
    assert points["claude-3-opus-20240229"].score == 125.69
    assert points["tiiuae/falcon-40b"].score == 91.76
    assert points["openai-community/gpt2-xl"].basis == "extrapolation"
    assert points["talkie-lm/talkie-1930-13b-base"].basis == "estimate"
    assert "Qwen/Qwen3-4B" not in points
    assert "Diamegs/PIT-4B-201312" not in points
    paired = {name: score for _, score, name, _ in reasoning_scores()}
    for pt in points.values():
        if pt.basis != "Epoch":
            assert pt.score == pytest.approx(a * paired[pt.name] + b)


def test_same_questions_and_key_for_every_endpoint():
    rows = list(results("hellaswag-sample"))
    counts = sample_scores(rows)
    assert len(counts) == 12 and len(rows) == 1024
    first, second = "gpt-6-astra", "gpt-6.3-astra"
    assert counts[first] == counts[second] == 1010
    assert sum(r[first] != r[second] for r in rows) == 12
    pro = "gpt-5.2-pro-2025-12-11"
    assert sum(r[pro] == "-" for r in rows) == 2
    assert counts[pro] == 976
    assert len({p.name for p in hellaswag()}) == len(list(hellaswag())) == 100
    for bad in (rows[:-1], rows[::-1], [rows[1], *rows[1:]], [{**rows[0], first: ""}, *rows[1:]],
                [{**rows[0], "Key": "-"}, *rows[1:]]):
        with pytest.raises(ValueError):
            sample_scores(bad)


def test_error_when_extrapolating_to_the_ten_lowest_averages():
    index = {r["Model"]: float(r["ECI"]) for r in results("eci")}
    pairs = sorted(((float(r["HellaSwag (%)"]) + float(r["ARC-Challenge (%)"])) / 2,
                    index[r["Model"]]) for r in results("eci-overlap"))
    assert pairs[9][0] < pairs[10][0]
    a, b = linear_regression(*zip(*pairs[10:]))
    assert median(abs(a * x + b - y) for x, y in pairs[:10]) == pytest.approx(14.0, abs=.01)


@pytest.mark.parametrize("source", [composed, hellaswag])
def test_only_completed_aliases_extend_the_live_frontier(source):
    points = list(source())
    sampled = sample_scores(results("hellaswag-sample"))
    for live in (False, True):
        allowed = [p for p in points if p.access in ("verified", "weights")
                   or (live and p.access == "alias" and p.name in sampled)]
        expected = sorted(p for p in allowed if not any(
            q.date <= p.date and q.score >= p.score and q[:2] != p[:2] for q in allowed))
        assert list(records(points, live)) == expected
    assert list(records(points))[-1].access == "verified"
    assert list(records(points, True))[-1].date.startswith("2026-")
    extra = points[0]._replace(date="2026-07-01", score=250, access="alias", name="untested")
    assert extra not in records([*points, extra], True)
