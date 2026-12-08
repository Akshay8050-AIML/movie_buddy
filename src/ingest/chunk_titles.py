"""Phase 2: Build enriched 1-document-per-title chunks with ChromaDB-safe scalar metadata."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_TITLES_CLEAN_PATH = DEFAULT_PROCESSED_DIR / "titles_clean.json"
DEFAULT_CHUNKS_PATH = DEFAULT_PROCESSED_DIR / "chunks.json"


def _pipe_join(values: list[str]) -> str:
    """Encode list values as pipe-delimited string for unambiguous substring filtering."""
    cleaned = [str(v).strip() for v in values if v and str(v).strip()]
    if not cleaned:
        return ""
    return "|" + "|".join(cleaned) + "|"


def build_document_text(title: dict[str, Any]) -> str:
    """Construct the enriched embedding text while keeping watch/URL/rating noise out."""
    parts: list[str] = []

    base_text = (title.get("search_text") or "").strip()
    if base_text:
        parts.append(base_text)
    else:
        # Defensive fallback if search_text were ever empty
        parts.append(
            f"{title.get('title', '')} ({title.get('release_year') or ''}). "
            f"{title.get('language', '')} {title.get('type', '')}. "
            f"{title.get('hook', '')} {title.get('overview', '')}".strip()
        )

    # Append curated vibe and creator fields omitted from raw search_text
    if title.get("mood"):
        parts.append(f"Mood: {', '.join(title['mood'])}.")
    if title.get("themes"):
        parts.append(f"Themes: {', '.join(title['themes'])}.")
    if title.get("intensity"):
        parts.append(f"Intensity: {title['intensity']}.")
    if title.get("watch_with"):
        parts.append(f"Watch with: {', '.join(title['watch_with'])}.")
    if title.get("director_or_creator"):
        role = "Director" if title.get("type") == "Movie" else "Creator"
        parts.append(f"{role}: {title['director_or_creator']}.")
    if title.get("top_cast"):
        parts.append(f"Cast: {', '.join(title['top_cast'])}.")

    return " ".join(p for p in parts if p).strip()


def build_chroma_metadata(title: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Build flat scalar-only metadata compatible with ChromaDB where-filters."""
    return {
        "title_id": str(title["title_id"]),
        "type": str(title.get("type") or "Movie"),
        "title": str(title.get("title") or ""),
        "language": str(title.get("language") or "Unknown"),
        "industry": str(title.get("industry") or "Unknown"),
        "era": str(title.get("era") or ""),
        "release_year": int(title["release_year"]) if title.get("release_year") is not None else -1,
        "runtime_min": int(title["runtime_min"]) if title.get("runtime_min") is not None else -1,
        "seasons": int(title["seasons"]) if title.get("seasons") is not None else -1,
        "episodes": int(title["episodes"]) if title.get("episodes") is not None else -1,
        "binge_hours": float(title["binge_hours"]) if title.get("binge_hours") is not None else -1.0,
        "certification_in": str(title.get("certification_in") or "Unknown"),
        "intensity": str(title.get("intensity") or "Medium"),
        "free_to_watch": bool(title.get("free_to_watch", False)),
        "rating": float(title["rating"]) if title.get("rating") is not None else -1.0,
        "vote_count": int(title.get("vote_count") or 0),
        "popularity": float(title.get("popularity") or 0.0),
        "availability_checked": str(title.get("availability_checked") or ""),
        "genres": _pipe_join(title.get("genres") or []),
        "mood": _pipe_join(title.get("mood") or []),
        "themes": _pipe_join(title.get("themes") or []),
        "watch_with": _pipe_join(title.get("watch_with") or []),
        "content_notes": _pipe_join(title.get("content_notes") or []),
        "platform_groups": _pipe_join(title.get("platform_groups") or []),
        "access_types": _pipe_join(title.get("access_types") or []),
    }


def create_chunks(
    titles_clean_path: Path = DEFAULT_TITLES_CLEAN_PATH,
    chunks_output_path: Path = DEFAULT_CHUNKS_PATH,
) -> list[dict[str, Any]]:
    """Transform cleaned titles into 3,000 atomic chunks and write to data/processed/chunks.json."""
    titles_clean_path = Path(titles_clean_path)
    chunks_output_path = Path(chunks_output_path)

    titles = json.loads(titles_clean_path.read_text(encoding="utf-8"))
    chunks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for title in titles:
        tid = str(title["title_id"])
        if tid in seen_ids:
            raise ValueError(f"Duplicate title_id while chunking: {tid}")
        seen_ids.add(tid)

        doc = build_document_text(title)
        meta = build_chroma_metadata(title)
        chunks.append(
            {
                "id": tid,
                "title_id": tid,
                "document": doc,
                "word_count": len(doc.split()),
                "char_count": len(doc),
                "metadata": meta,
            }
        )

    chunks_output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = chunks_output_path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(chunks, fh, ensure_ascii=False, indent=2)
    os.replace(tmp_path, chunks_output_path)

    return chunks


if __name__ == "__main__":
    built = create_chunks()
    max_words = max(c["word_count"] for c in built)
    avg_words = sum(c["word_count"] for c in built) / len(built)
    print(f"Created {len(built)} chunks -> {DEFAULT_CHUNKS_PATH}")
    print(f"Word count stats: avg={avg_words:.1f}, max={max_words}")
