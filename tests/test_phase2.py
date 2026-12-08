"""Phase 2 tests: verify 3,000 atomic chunks and ChromaDB-safe scalar metadata."""

from __future__ import annotations

import json

from src.ingest.chunk_titles import DEFAULT_CHUNKS_PATH, create_chunks

ALLOWED_SCALAR_TYPES = (str, int, float, bool)


def _ensure_chunks() -> list[dict]:
    if not DEFAULT_CHUNKS_PATH.exists():
        return create_chunks()
    return json.loads(DEFAULT_CHUNKS_PATH.read_text(encoding="utf-8"))


def test_chunk_count_and_uniqueness() -> None:
    chunks = _ensure_chunks()
    assert len(chunks) == 3000
    ids = [c["id"] for c in chunks]
    assert len(set(ids)) == 3000
    assert all(c["id"] == c["title_id"] for c in chunks)


def test_documents_non_empty_enriched_and_within_token_budget() -> None:
    chunks = _ensure_chunks()
    for c in chunks:
        doc = c["document"]
        assert isinstance(doc, str) and len(doc) > 0
        # All enriched documents must fit well within bge-small's 512-token context
        assert c["word_count"] < 350, f"Chunk too long: {c['id']} ({c['word_count']} words)"
        # Exclude URL/streaming noise from embedded text
        assert "https://www.themoviedb.org" not in doc
        assert "https://image.tmdb.org" not in doc

    sample = next(c for c in chunks if c["id"] == "m_180853")  # Chashme Baddoor (2013)
    assert "Mood: Funny, Comforting." in sample["document"]
    assert "Themes: Friendship." in sample["document"]
    assert "Intensity: Light." in sample["document"]


def test_metadata_is_strictly_chromadb_scalar_compatible() -> None:
    chunks = _ensure_chunks()
    required_keys = {
        "title_id", "type", "title", "language", "industry", "era",
        "release_year", "runtime_min", "seasons", "episodes", "binge_hours",
        "certification_in", "intensity", "free_to_watch", "rating",
        "vote_count", "popularity", "availability_checked",
        "genres", "mood", "themes", "watch_with", "content_notes",
        "platform_groups", "access_types",
    }
    for c in chunks:
        meta = c["metadata"]
        assert set(meta.keys()) == required_keys
        for k, v in meta.items():
            assert v is not None, f"Null metadata value for {c['id']}.{k}"
            assert isinstance(v, ALLOWED_SCALAR_TYPES), f"Invalid metadata type {type(v)} for {c['id']}.{k}"
            assert meta["certification_in"] != ""
