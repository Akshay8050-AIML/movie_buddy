"""Phase 1 tests: validate cleaned sheets in data/processed against Data dictionary rules."""

from __future__ import annotations

import json
from pathlib import Path

from src.ingest.load_and_clean import DEFAULT_PROCESSED_DIR, load_and_clean_workbook

PROCESSED = DEFAULT_PROCESSED_DIR


def _ensure_processed() -> None:
    required = [
        "titles_clean.json",
        "where_to_watch_clean.json",
        "data_dictionary.json",
        "sources_and_credits.json",
        "titles_store.json",
    ]
    if not all((PROCESSED / name).exists() for name in required):
        load_and_clean_workbook()


def test_processed_files_and_row_counts() -> None:
    _ensure_processed()
    titles = json.loads((PROCESSED / "titles_clean.json").read_text(encoding="utf-8"))
    wtw = json.loads((PROCESSED / "where_to_watch_clean.json").read_text(encoding="utf-8"))
    dd = json.loads((PROCESSED / "data_dictionary.json").read_text(encoding="utf-8"))
    credits_data = json.loads((PROCESSED / "sources_and_credits.json").read_text(encoding="utf-8"))
    store = json.loads((PROCESSED / "titles_store.json").read_text(encoding="utf-8"))

    assert len(titles) == 3000
    assert len(store["titles_by_id"]) == 3000
    assert len(wtw) > 0
    assert len(dd) == 46
    assert len(credits_data) == 5
    assert store["metadata"]["movie_count"] == 2477
    assert store["metadata"]["series_count"] == 523


def test_empty_certification_mapped_to_unknown() -> None:
    _ensure_processed()
    titles = json.loads((PROCESSED / "titles_clean.json").read_text(encoding="utf-8"))
    assert all(isinstance(t["certification_in"], str) and t["certification_in"] != "" for t in titles)
    unknown_count = sum(1 for t in titles if t["certification_in"] == "Unknown")
    assert unknown_count == 1226


def test_every_title_has_where_to_watch_and_as_of_and_tmdb() -> None:
    _ensure_processed()
    titles = json.loads((PROCESSED / "titles_clean.json").read_text(encoding="utf-8"))
    for t in titles:
        assert len(t["where_to_watch"]) >= 1, f"Missing where_to_watch for {t['title_id']}"
        assert len(t["platforms_grouped"]) >= 1
        assert t["availability_checked"] != ""
        assert t["tmdb_url"].startswith("https://www.themoviedb.org/")
        has_free = any(o["access_type"] in ("Free", "Free with ads") for o in t["where_to_watch"])
        assert t["free_to_watch"] is has_free


def test_series_have_seasons_and_clean_numeric_types() -> None:
    _ensure_processed()
    titles = json.loads((PROCESSED / "titles_clean.json").read_text(encoding="utf-8"))
    for t in titles:
        assert isinstance(t["release_year"], int)
        assert isinstance(t["genres"], list)
        assert isinstance(t["mood"], list)
        assert isinstance(t["themes"], list)
        if t["type"] == "Series":
            assert isinstance(t["seasons"], int) and t["seasons"] >= 1
        else:
            assert t["seasons"] is None
