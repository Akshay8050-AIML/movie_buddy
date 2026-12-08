"""Phase 4 tests: query parser, ChromaDB retrieval, more-like, and empty-match relaxation."""

from __future__ import annotations

import pytest

from src.retrieval.query_parser import parse_query
from src.retrieval.retriever import MovieBuddyRetriever


@pytest.fixture(scope="module")
def retriever() -> MovieBuddyRetriever:
    return MovieBuddyRetriever()


def test_parse_apple_tv_movie_does_not_force_series() -> None:
    intent = parse_query("comedy movie on Apple TV")
    assert intent["types"] == ["Movie"]
    assert intent["platforms"] == ["Apple TV"]


def test_sample_query_strict_filters_and_latency(retriever: MovieBuddyRetriever) -> None:
    res = retriever.retrieve("Something light about friendship, Kannada or Hindi, under 2 hours, free to watch")
    assert res["elapsed_ms"] < 500.0
    assert 1 <= len(res["picks"]) <= 5
    for p in res["picks"]:
        assert p["language"] in ("Kannada", "Hindi")
        assert p["intensity"] == "Light"
        assert p["runtime_min"] is not None and p["runtime_min"] <= 120
        assert any(
            acc in ("Free", "Free with ads")
            for plat in p["streaming_platforms"]
            for acc in plat["access_types"]
        )


def test_more_like_dataset_and_missing_title(retriever: MovieBuddyRetriever) -> None:
    ok_res = retriever.retrieve("more like Chashme Baddoor")
    assert ok_res["more_like_found"] is True
    assert ok_res["anchor_title"] == "Chashme Baddoor"
    assert 1 <= len(ok_res["picks"]) <= 5
    assert all(p["title"] != "Chashme Baddoor" for p in ok_res["picks"])

    miss_res = retriever.retrieve("more like NonExistentMovieXYZ123")
    assert miss_res["more_like_found"] is False
    assert miss_res["picks"] == []
    assert "not in Movie Buddy's 3,000-title dataset" in (miss_res["empty_message"] or "")


def test_empty_match_returns_zero_picks_and_relaxation_hint(retriever: MovieBuddyRetriever) -> None:
    res = retriever.retrieve("Kannada comedy movie under 30 minutes free to watch")
    assert res["picks"] == []
    assert res["empty_message"] is not None
    assert len(res["relaxation_suggestions"]) >= 1
    assert res["elapsed_ms"] < 500.0
