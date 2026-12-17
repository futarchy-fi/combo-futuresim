from datetime import date, datetime, timedelta

import pytest

from src.discovery import CLAUDE, CONTROL, GPT, check_version, pair, schedule, to_run
from src.models import BY_NAME, CHECKS, results


def test_calendar_separates_warmup_and_never_uses_a_release_day():
    rows = list(schedule(2026))
    assert len(rows) == 366 and rows[0][:2] == (date(2025, 12, 31), "warmup")
    assert all(r[1] == "benchmark" for r in rows[1:])
    released = {r["Catalogue ID"]: r["Released"] for r in results("eci")}
    for i, (day, role, gpt, claude, g, c) in enumerate(rows):
        assert day == date(2025, 12, 31) + timedelta(days=i)
        assert (gpt, claude) == CONTROL
        for name, family in ((g, GPT), (c, CLAUDE)):
            assert name == max((n for n in family if released[n] < str(day)), key=released.get)
            assert BY_NAME[name].cutoff_bound() < str(day)
    assert rows[-1][-2:] == ("gpt-5.5-pro-2026-04-23", "claude-fable-5-2")
    assert len(list(schedule(2028))) == 367


def test_both_researchers_share_work_until_their_versions_diverge(monkeypatch):
    monkeypatch.setattr("src.discovery.datetime", type("Clock", (), {
        "now": staticmethod(lambda tz: datetime(2026, 3, 7, tzinfo=tz))}))
    assert to_run(date(2026, 2, 5)) == CONTROL
    assert to_run(date(2026, 2, 6)) == (*CONTROL, "claude-opus-4-6")
    assert to_run(date(2026, 3, 6)) == (*CONTROL, "gpt-5.4-pro-2026-03-05", "claude-opus-4-6")
    with pytest.raises(ValueError, match="completed"):
        to_run(date(2026, 3, 7))


def test_unavailable_or_unpinned_models_cannot_enter_by_fallback(monkeypatch):
    day = date(2026, 12, 16)
    with pytest.raises(ValueError):
        check_version(day, "gpt-6.3-astra")
    monkeypatch.setitem(CHECKS[GPT[-1]], "Access", "unavailable")
    with pytest.raises(ValueError, match="gpt-5.5-pro"):
        pair(day)
    monkeypatch.setitem(BY_NAME, CLAUDE[0], BY_NAME[CLAUDE[0]]._replace(cutoff=None))
    with pytest.raises(ValueError, match="claude-opus-4-5"):
        pair(day, control=True)


def test_download_matches_the_schedule():
    from src.models import results
    rows = results("2026/calendar")
    assert [tuple(row.values()) for row in rows] == [
        (str(day), *fields) for day, *fields in schedule(2026)]
