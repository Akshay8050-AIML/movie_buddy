"""Phase 3 tests: verify ChromaDB persistence at data/chroma, 384d FastEmbed vectors, latency, and RAM."""

from __future__ import annotations

import sys
import time

import chromadb
from fastembed import TextEmbedding

from src.ingest.build_index import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
)
from tests.test_phase0 import _get_rss_mb


def test_chroma_collection_exists_with_3000_vectors() -> None:
    assert DEFAULT_CHROMA_DIR.exists(), "data/chroma directory missing"
    client = chromadb.PersistentClient(path=str(DEFAULT_CHROMA_DIR))
    col = client.get_collection(name=DEFAULT_COLLECTION_NAME)
    assert col.count() == 3000

    sample = col.get(ids=["m_180853", "tv_91021"], include=["metadatas", "embeddings", "documents"])
    assert len(sample["ids"]) == 2
    assert len(sample["embeddings"][0]) == 384
    by_id = dict(zip(sample["ids"], sample["metadatas"]))
    assert by_id["m_180853"]["title"] == "Chashme Baddoor"
    assert by_id["m_180853"]["free_to_watch"] is True
    assert by_id["tv_91021"]["language"] == "Kannada"


def test_warm_similarity_search_latency_and_memory() -> None:
    embedder = TextEmbedding(model_name=DEFAULT_EMBEDDING_MODEL)
    client = chromadb.PersistentClient(path=str(DEFAULT_CHROMA_DIR))
    col = client.get_collection(name=DEFAULT_COLLECTION_NAME)

    # Warm-up query (excludes one-time ONNX graph initialization)
    warm_vec = list(embedder.embed(["warm up"]))[0].tolist()
    col.query(query_embeddings=[warm_vec], n_results=3)

    # Timed query 1: Filtered friendship query
    t0 = time.perf_counter()
    q_vec = list(embedder.embed(["something light about friendship"]))[0].tolist()
    res = col.query(
        query_embeddings=[q_vec],
        n_results=5,
        where={
            "$and": [
                {"language": {"$in": ["Kannada", "Hindi"]}},
                {"free_to_watch": True},
                {"runtime_min": {"$gt": 0}},
                {"runtime_min": {"$lte": 120}},
            ]
        },
        include=["metadatas", "distances"],
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0, f"Query took {elapsed_ms:.1f} ms (>= 200 ms)"
    assert "m_180853" in res["ids"][0]

    # Timed query 2: Unfiltered vibe query
    t1 = time.perf_counter()
    q_vec2 = list(embedder.embed(["mind bending sci-fi thriller"]))[0].tolist()
    res2 = col.query(query_embeddings=[q_vec2], n_results=10, include=["metadatas", "distances"])
    elapsed2_ms = (time.perf_counter() - t1) * 1000.0
    assert elapsed2_ms < 200.0, f"Query 2 took {elapsed2_ms:.1f} ms (>= 200 ms)"
    assert len(res2["ids"][0]) == 10

    # No PyTorch and RSS comfortably under 450 MB
    assert "torch" not in sys.modules
    rss_mb = _get_rss_mb()
    assert 0.0 < rss_mb < 450.0, f"Warm RSS too high: {rss_mb:.1f} MB"
