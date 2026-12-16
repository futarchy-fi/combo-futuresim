import pytest


@pytest.fixture(autouse=True)
def isolated_archive_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("EPOCHAL_CACHE_DIR", str(tmp_path / "cache"))
