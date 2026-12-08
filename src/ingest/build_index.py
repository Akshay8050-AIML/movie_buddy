"""Phase 3: Embed all 3,000 chunks with FastEmbed (BAAI/bge-small-en-v1.5) and store in data/chroma."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import chromadb
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.json"
DEFAULT_CHROMA_DIR = ROOT / "data" / "chroma"
DEFAULT_COLLECTION_NAME = "movie_buddy_titles"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def build_chroma_index(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 128,
    reset: bool = True,
) -> dict[str, Any]:
    """Embed all chunks locally on CPU via FastEmbed ONNX and persist to ChromaDB."""
    chunks_path = Path(chunks_path)
    chroma_dir = Path(chroma_dir)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not chunks:
        raise ValueError(f"No chunks found in {chunks_path}")

    t_start = time.perf_counter()
    embedder = TextEmbedding(model_name=model_name)
    t_model_ready = time.perf_counter()

    client = chromadb.PersistentClient(path=str(chroma_dir))
    if reset:
        existing = [c.name for c in client.list_collections()]
        if collection_name in existing:
            client.delete_collection(name=collection_name)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine", "embedding_model": model_name},
    )

    total = len(chunks)
    embedding_dim = 0

    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        ids = [c["id"] for c in batch]
        docs = [c["document"] for c in batch]
        metas = [c["metadata"] for c in batch]

        vectors = [vec.tolist() for vec in embedder.embed(docs, batch_size=batch_size)]
        if vectors and embedding_dim == 0:
            embedding_dim = len(vectors[0])

        collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=docs,
            metadatas=metas,
        )

    elapsed = time.perf_counter() - t_start
    count = collection.count()
    disk_bytes = sum(p.stat().st_size for p in chroma_dir.rglob("*") if p.is_file())

    return {
        "collection_name": collection_name,
        "chroma_dir": str(chroma_dir),
        "embedding_model": model_name,
        "embedding_dim": embedding_dim,
        "indexed_count": count,
        "model_load_sec": round(t_model_ready - t_start, 2),
        "total_elapsed_sec": round(elapsed, 2),
        "disk_mb": round(disk_bytes / (1024 * 1024), 2),
    }


if __name__ == "__main__":
    summary = build_chroma_index()
    print(json.dumps(summary, indent=2))
