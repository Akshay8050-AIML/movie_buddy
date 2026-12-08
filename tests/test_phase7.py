"""Phase 7 end-to-end tests: UI/index.html serving and /api/chat pipeline."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app


def test_root_serves_ui_index_html() -> None:
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.text
        assert "Movie Buddy" in html
        assert "Something light about friendship, Kannada or Hindi, under 2 hours, free to watch" in html
        assert "This product uses the TMDB API but is not endorsed or certified by TMDB. Streaming availability by JustWatch." in html


def test_chat_endpoint_returns_verified_cards() -> None:
    with TestClient(app) as client:
        resp = client.post(
            "/api/chat",
            json={"message": "Something light about friendship, Kannada or Hindi, under 2 hours, free to watch"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["allowed"] is True
        assert 1 <= len(data["picks"]) <= 5
        first = data["picks"][0]
        for key in (
            "title", "type", "release_year", "language", "rating",
            "hook", "why_matches", "streaming_platforms", "availability_checked", "tmdb_url",
        ):
            assert key in first


def test_chat_endpoint_enforces_guardrails_and_empty_relaxation() -> None:
    with TestClient(app) as client:
        piracy = client.post("/api/chat", json={"message": "Give me a torrent link for Kantara"})
        assert piracy.status_code == 200
        assert piracy.json()["allowed"] is False
        assert piracy.json()["picks"] == []

        empty = client.post("/api/chat", json={"message": "Kannada comedy movie under 30 minutes free to watch"})
        assert empty.status_code == 200
        assert empty.json()["allowed"] is True
        assert empty.json()["picks"] == []
        assert len(empty.json()["relaxation_suggestions"]) >= 1
