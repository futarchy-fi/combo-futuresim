from datetime import date
from math import isfinite

import pytest

from src.models import BY_NAME, frontier, main, pareto, ranked, results, writing_counts


@pytest.mark.parametrize("metric", ["eci", "forecastbench", "writing"])
@pytest.mark.parametrize("by_version", [False, True])
def test_frontier_contains_every_nondominated_point(metric, by_version):
    day = "2025-12-31"
    points = []
    for score, name, evidence in ranked(day, metric):
        m = BY_NAME[name]
        when = m.snapshot if by_version else m.cutoff_bound()
        if when:
            points.append((when, score, name, evidence))
    expected = [p for p in points if not any(
        q[0] <= p[0] and q[1] >= p[1] and q[:2] != p[:2] for q in points)]
    assert list(pareto(day, metric, by_version=by_version)) == sorted(expected)


def test_cutoff_precision_cannot_create_a_false_record():
    assert BY_NAME["claude-opus-4-5-20251101"].cutoff_bound() == "2025-08-31"
    records = [m for _, _, m, _ in pareto("2025-12-31", "eci")]
    assert records == ["claude-3-opus-20240229", "o1-2024-12-17", "gpt-5-mini-2025-08-07",
                       "o3-pro-2025-06-10", "gpt-5-pro-2025-10-06", "gpt-5.2-pro-2025-12-11"]
    assert records[-1] not in {m for _, _, m, _ in pareto("2025-12-11", "eci")}
    assert "gpt-4-0314" in {m for _, _, m, _ in pareto("2025-12-31", "eci", by_version=True)}


def test_comparisons_respect_the_replay_clock_and_missing_scores():
    pro = "gpt-5.2-pro-2025-12-11"
    future = "gpt-5.4-pro-2026-03-05"
    assert not BY_NAME[pro].predates("2025-12-11")
    assert not BY_NAME["claude-opus-4-5-20251101"].predates("2025-11-23")
    assert BY_NAME[pro].predates("2025-12-12")
    before = list(ranked("2025-12-31", "eci"))
    assert max(before)[:2] == (157.28, pro)
    assert not {future, "gemini-3-pro-preview"} & {r[1] for r in before}
    assert max(ranked("2026-03-06", "eci"))[1] == future
    assert pro not in {name for _, name, _ in ranked("2025-12-31", "forecastbench")}
    records = list(frontier("2025-12-11"))
    assert records[-1]["Model"] == "Gemini 3 Pro"
    assert all(a["Released"] < b["Released"] and float(a["ECI"]) < float(b["ECI"])
               for a, b in zip(records, records[1:]))


@pytest.mark.parametrize("table,metric,size", [("eci", "ECI", "Benchmarks"),
                                                ("forecastbench", "Brier index", "Predictions")])
def test_score_sources_and_intervals(table, metric, size):
    for row in results(table):
        assert not row["Catalogue ID"] or row["Catalogue ID"] in BY_NAME
        assert date.fromisoformat(row["Released"]) and int(row[size]) > 0
        assert isfinite(float(row[metric]))
        if row["Low"] or row["High"]:
            assert float(row["Low"]) <= float(row[metric]) <= float(row["High"])


def test_writing_counts_include_skips_and_refuse_unmatched_trials():
    a = {"Writer": "gpt-oss-120b", "Day": "2026-01-07", "Topic": "1",
         "Input SHA256": "same", "Opus": "pass", "GPT": "pass"}
    b = dict(a, Writer="gpt-5.2-pro-2025-12-11", Opus="skip", GPT="skip")
    assert writing_counts([a, b]) == {a["Writer"]: [1, 1, 1, 0], b["Writer"]: [1, 0, 0, 0]}
    for bad in (a, dict(b, Topic="2"), {**b, "Input SHA256": "different"},
                dict(b, Writer="gpt-5.4-pro-2026-03-05"), dict(b, GPT="pass")):
        with pytest.raises(ValueError):
            writing_counts([a, bad])


def test_known_failures_are_only_diagnostics():
    rows = list(results("writing"))
    assert len(rows) == 4 * 14 * 3
    for row in rows:
        assert bool(row["Draft SHA256"]) == (row["Opus"] != "skip")
        assert len(row["Input SHA256"]) == 64
    assert all(c[0] == 42 for c in writing_counts(rows).values())
    sample = [r for r in rows if r["Sample"] != "diagnostic"]
    assert {date.fromisoformat(r["Day"]).weekday() for r in sample} == set(range(7))
    expected = {w: passed / 33 for w, (_, _, passed, _) in writing_counts(sample).items()}
    assert {w: score for score, w, _ in ranked("2025-12-31", "writing")} == expected


def test_catalogue_shows_distinct_abilities_without_imputing_a_forecast(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["models", "2025-12-31"])
    main()
    rows = {fields[0]: fields for line in capsys.readouterr().out.splitlines()
            if (fields := line.split("\t"))}
    pro = rows["gpt-5.2-pro-2025-12-11"]
    assert pro[4:7] == ["True", "157.28", "-"] and pro[7].endswith("%")
    assert rows["gpt-5.4-pro-2026-03-05"][4:8] == ["False", "-", "-", "-"]
