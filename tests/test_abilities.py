from datetime import date
from math import isfinite

import pytest

from src.models import BY_NAME, CHECKS, frontier, main, pareto, ranked, results, writing_counts


def test_cutoff_map_keeps_distinct_tests_and_dated_checkpoints():
    rows = list(results("cutoff-map"))
    assert len({r["Identifier"] for r in rows}) == len(rows)
    for r in rows:
        assert r["Cutoff source"].startswith("https://") and r["Score source"].startswith("https://")
        assert r["Access evidence"] and r["Basis"]
        if r["HellaSwag (%)"]:
            assert 0 <= float(r["HellaSwag (%)"]) <= 100
            assert r["Examples"] in {"0", "10", "unspecified"}
            assert r["Score from"] in {"figure", "table"}
        else:
            assert not r["Examples"] and not r["Score from"]
            assert 0 <= float(r["Pastcasting 1968-72 (%)"]) <= 100
    talkie = [r for r in rows if r["Model"].startswith("Talkie")]
    assert [r["Cutoff"] for r in talkie] == "1930 1935 1941 1947 1952 1957 1962 1967 1972".split()
    assert [r["HellaSwag (%)"] for r in talkie] == ["49.8"] + [""] * 8
    for family, first, last in [("ChronoGPT 1.55B", 1999, 2024), ("TiMaGPT", 2011, 2022),
                                ("PIT 4B", 2013, 2024), ("PIT 1.5B", 2013, 2024),
                                ("DatedGPT Instruct", 2013, 2024)]:
        series = [r for r in rows if r["Model"] == family]
        assert [int(r["Cutoff"][:4]) for r in series] == list(range(first, last + 1))
        assert all(r["Cutoff"].replace("-", "") in r["Identifier"] for r in series)


@pytest.mark.parametrize("metric", ["eci", "forecastbench", "writing"])
@pytest.mark.parametrize("by_version", [False, True])
@pytest.mark.parametrize("include_unavailable", [False, True])
def test_frontier_contains_every_nondominated_point(metric, by_version, include_unavailable):
    day = "2025-12-31"
    points = []
    for score, name, evidence in ranked(day, metric):
        m = BY_NAME[name]
        when = m.snapshot if by_version else m.cutoff_bound()
        if when and (include_unavailable or CHECKS[name]["Access"] == "verified"):
            points.append((when, score, name, evidence))
    expected = [p for p in points if not any(
        q[0] <= p[0] and q[1] >= p[1] and q[:2] != p[:2] for q in points)]
    assert list(pareto(day, metric, by_version=by_version,
                       include_unavailable=include_unavailable)) == sorted(expected)


def test_cutoff_precision_cannot_create_a_false_record():
    assert BY_NAME["claude-opus-4-5-20251101"].cutoff_bound() == "2025-08-31"
    records = [m for _, _, m, _ in pareto("2025-12-31", "eci")]
    assert records == ["claude-3-opus-20240229", "gpt-4o-2024-11-20", "gpt-oss-120b",
                       "gpt-5.1-2025-11-13", "gpt-5.2-pro-2025-12-11"]
    records = [m for _, _, m, _ in pareto("2025-12-31", "eci", include_unavailable=True)]
    assert records == ["claude-3-opus-20240229", "o1-2024-12-17", "gpt-5-mini-2025-08-07",
                       "o3-pro-2025-06-10", "gpt-5-pro-2025-10-06", "gpt-5.2-pro-2025-12-11"]
    assert records[-1] not in {m for _, _, m, _ in pareto("2025-12-11", "eci")}
    all_versions = pareto("2025-12-31", "eci", by_version=True, include_unavailable=True)
    assert "gpt-4-0314" in {m for _, _, m, _ in all_versions}


def test_access_and_cutoff_measurements_cover_each_catalogue_entry():
    assert len(list(results("checks"))) == len(CHECKS) == len(BY_NAME)
    for name, model in BY_NAME.items():
        check = CHECKS[name]
        assert date.fromisoformat(check["Checked"]) and check["Access evidence"]
        assert check["Reported cutoff"] == (model.cutoff or "")
        assert check["Access"] in {"verified", "unavailable", "alias", "family", "weights", "gated", "changed"}
        assert check["Test scope"] in {"version", "family", "none"}
        for column in ("Tested as", "Published result", "Source"):
            assert bool(check[column]) == (check["Test scope"] != "none")
        if check["Access"] == "verified":
            assert model.snapshot and model.snapshot <= check["Checked"]
    assert CHECKS["o1-2024-12-17"]["Access"] == "unavailable"
    assert CHECKS["gemini-2.5-flash"]["Access"] == "changed"
    assert CHECKS["gpt-4o-2024-08-06"]["Test scope"] == "version"
    assert CHECKS["gpt-4o-2024-11-20"]["Test scope"] == "family"
    assert CHECKS["gpt-5.2-pro-2025-12-11"]["Test scope"] == "none"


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
    assert len(rows) == 12 * 33 + 4 * 9
    for row in rows:
        assert bool(row["Draft SHA256"]) == (row["Opus"] != "skip")
        assert len(row["Input SHA256"]) == 64
    diagnostic = writing_counts(r for r in rows if r["Sample"] == "diagnostic")
    assert len(diagnostic) == 4 and all(c[0] == 9 for c in diagnostic.values())
    sample = [r for r in rows if r["Sample"] == "calendar"]
    assert len(sample) == 12 * 33 and len(writing_counts(sample)) == 12
    assert {date.fromisoformat(r["Day"]).weekday() for r in sample} == set(range(7))
    expected = {w: passed / 33 for w, (_, _, passed, _) in writing_counts(sample).items()}
    assert {w: score for score, w, _ in ranked("2025-12-31", "writing")} == expected
    assert all(CHECKS[w]["Access"] == "verified" for w in expected)
    routed = [dict(r, Writer=r["Requested"]) for r in results("writing-routed")]
    assert len(routed) == 2 * 33
    for r in routed:
        assert CHECKS[r["Writer"]]["Access"] == "family" and r["Writer"] not in expected
        assert r["Returned"] == "openai/" + r["Writer"][:-11]
    assert len(writing_counts(sample + routed)) == 14


def test_catalogue_shows_distinct_abilities_without_imputing_a_forecast(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["models", "2025-12-31"])
    main()
    rows = {fields[0]: fields for line in capsys.readouterr().out.splitlines()
            if (fields := line.split("\t"))}
    pro = rows["gpt-5.2-pro-2025-12-11"]
    assert pro[4:7] == ["True", "157.28", "-"] and pro[7].endswith("%")
    assert rows["gpt-5.4-pro-2026-03-05"][4:8] == ["False", "-", "-", "-"]
