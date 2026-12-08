"""Phase 4: ChromaDB + FastEmbed hybrid retriever with metadata filters and relaxation."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import chromadb
from fastembed import TextEmbedding

from src.ingest.build_index import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
)
from src.retrieval.query_parser import parse_query

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_TITLES_STORE_PATH = ROOT / "data" / "processed" / "titles_store.json"


class MovieBuddyRetriever:
    """Stateless hybrid retriever backed by ChromaDB, FastEmbed, and titles_store.json."""

    def __init__(
        self,
        chroma_dir: Path = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        titles_store_path: Path = DEFAULT_TITLES_STORE_PATH,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        self.chroma_dir = Path(chroma_dir)
        self.collection_name = collection_name
        self.titles_store_path = Path(titles_store_path)

        store_data = json.loads(self.titles_store_path.read_text(encoding="utf-8"))
        self.titles_by_id: dict[str, dict[str, Any]] = store_data["titles_by_id"]
        self.credits: list[dict[str, str]] = store_data.get("credits", [])
        self.metadata_summary: dict[str, Any] = store_data.get("metadata", {})

        # Precompute lowercase title index for "more like <title>" lookups
        self._title_lookup: list[tuple[str, str, dict[str, Any]]] = [
            (t["title"].lower(), t["original_title"].lower(), t)
            for t in self.titles_by_id.values()
        ]

        self.embedder = TextEmbedding(model_name=model_name)
        # Warm up ONNX runtime once at init
        list(self.embedder.embed(["warmup"]))

        self.client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.collection = self.client.get_collection(name=self.collection_name)

    def _build_chroma_where(self, intent: dict[str, Any]) -> dict[str, Any] | None:
        """Build ChromaDB-compatible scalar where-clause ($eq, $ne, $in, $gt, $lte, $gte)."""
        clauses: list[dict[str, Any]] = []

        if intent["types"]:
            if len(intent["types"]) == 1:
                clauses.append({"type": intent["types"][0]})
            else:
                clauses.append({"type": {"$in": intent["types"]}})

        if intent["languages"]:
            if len(intent["languages"]) == 1:
                clauses.append({"language": intent["languages"][0]})
            else:
                clauses.append({"language": {"$in": intent["languages"]}})

        if intent["eras"]:
            if len(intent["eras"]) == 1:
                clauses.append({"era": intent["eras"][0]})
            else:
                clauses.append({"era": {"$in": intent["eras"]}})

        if intent["year_min"] is not None:
            clauses.append({"release_year": {"$gte": int(intent["year_min"])}})
        if intent["year_max"] is not None:
            clauses.append({"release_year": {"$lte": int(intent["year_max"])}})

        if intent["max_runtime_min"] is not None:
            # Exclude -1 sentinel so unknown-runtime titles never pass strict runtime filters
            clauses.append({"runtime_min": {"$gt": 0}})
            clauses.append({"runtime_min": {"$lte": int(intent["max_runtime_min"])}})

        if intent["min_runtime_min"] is not None:
            clauses.append({"runtime_min": {"$gte": int(intent["min_runtime_min"])}})

        if intent["free_only"]:
            clauses.append({"free_to_watch": True})

        if intent["intensities"]:
            if len(intent["intensities"]) == 1:
                clauses.append({"intensity": intent["intensities"][0]})
            else:
                clauses.append({"intensity": {"$in": intent["intensities"]}})
        elif intent["exclude_intensities"]:
            for ex in intent["exclude_intensities"]:
                clauses.append({"intensity": {"$ne": ex}})

        if intent["family_safe"]:
            clauses.append({"certification_in": {"$ne": "A"}})

        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def _passes_post_filters(self, title: dict[str, Any], intent: dict[str, Any]) -> bool:
        """Filter pipe-delimited multi-value fields and series binge constraints in Python."""
        if intent["max_binge_hours"] is not None and title["type"] == "Series":
            bh = title.get("binge_hours")
            if bh is None or bh > intent["max_binge_hours"]:
                return False

        want_platforms = set(intent["platforms"])
        want_access = set(intent["access_types"])
        if want_platforms or want_access:
            matched_offer = False
            for off in title["where_to_watch"]:
                plat_ok = (
                    not want_platforms
                    or off["platform_group"] in want_platforms
                    or off["platform"] in want_platforms
                )
                acc_ok = not want_access or off["access_type"] in want_access
                if plat_ok and acc_ok:
                    matched_offer = True
                    break
            if not matched_offer:
                return False

        if intent["exclude_notes"]:
            if any(note in title["content_notes"] for note in intent["exclude_notes"]):
                return False

        return True

    def _score_candidate(
        self, title: dict[str, Any], distance: float, intent: dict[str, Any]
    ) -> tuple[float, dict[str, float]]:
        """Combine cosine similarity, tag alignment, and rating into a transparent score."""
        cosine_sim = max(0.0, 1.0 - float(distance))
        vec_score = cosine_sim * 12.0

        tag_bonus = 0.0
        title_moods = set(title["mood"])
        title_themes = set(title["themes"])
        title_genres = set(title["genres"])
        title_watch = set(title["watch_with"])

        for m in intent["moods"]:
            if m in title_moods:
                tag_bonus += 2.5
        for th in intent["themes"]:
            if th in title_themes:
                tag_bonus += 3.5
        for g in intent["genres"]:
            if g in title_genres:
                tag_bonus += 2.0
        for ww in intent["watch_with"]:
            if ww in title_watch or "Anyone" in title_watch:
                tag_bonus += 1.5

        if intent["max_runtime_min"] is not None and not intent["types"] and not intent["episode_duration_hint"]:
            if title["type"] == "Movie":
                tag_bonus += 1.0

        rating = title["rating"] if title["rating"] is not None else 6.0
        votes = title["vote_count"]
        bayesian = (votes * rating + 50 * 6.5) / (votes + 50)

        if intent["hidden_gem"]:
            if rating >= 6.8 and votes <= 400 and title["popularity"] < 15.0:
                quality_score = 3.5 + (rating - 6.5)
            else:
                quality_score = bayesian * 0.15
        elif intent["top_rated"]:
            quality_score = bayesian * 0.7
        else:
            quality_score = bayesian * 0.3

        total = vec_score + tag_bonus + quality_score
        breakdown = {
            "total": round(total, 4),
            "cosine_sim": round(cosine_sim, 4),
            "tag_bonus": round(tag_bonus, 2),
            "quality_score": round(quality_score, 2),
        }
        return total, breakdown

    def _resolve_more_like_anchor(self, title_query: str) -> dict[str, Any] | None:
        q = title_query.strip().lower()
        if not q:
            return None
        # Exact match first
        for t_low, orig_low, record in self._title_lookup:
            if q == t_low or q == orig_low:
                return record
        # Substring match fallback
        matches = [
            record
            for t_low, orig_low, record in self._title_lookup
            if q in t_low or q in orig_low
        ]
        if matches:
            matches.sort(key=lambda r: (r["vote_count"], r["popularity"]), reverse=True)
            return matches[0]
        return None

    def _query_candidates(
        self, query_vec: list[float], intent: dict[str, Any], n_results: int = 80
    ) -> list[tuple[float, dict[str, float], dict[str, Any]]]:
        where_clause = self._build_chroma_where(intent)
        res = self.collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            where=where_clause,
            include=["distances"],
        )
        ids = res["ids"][0] if res["ids"] else []
        dists = res["distances"][0] if res["distances"] else []

        scored: list[tuple[float, dict[str, float], dict[str, Any]]] = []
        for tid, dist in zip(ids, dists):
            title = self.titles_by_id.get(tid)
            if not title:
                continue
            if not self._passes_post_filters(title, intent):
                continue
            total, breakdown = self._score_candidate(title, dist, intent)
            scored.append((total, breakdown, title))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def _suggest_relaxations(
        self, query_vec: list[float], intent: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Probe single-filter relaxations when 0 strict matches are found."""
        probes: list[tuple[str, str, dict[str, Any]]] = []
        if intent["max_runtime_min"] is not None:
            probes.append(("max_runtime_min", f"runtime <= {intent['max_runtime_min']} min", {"max_runtime_min": None}))
        if intent["free_only"]:
            probes.append(("free_only", "free to watch only", {"free_only": False, "access_types": []}))
        if intent["platforms"]:
            probes.append(("platforms", f"platform ({', '.join(intent['platforms'])})", {"platforms": []}))
        if intent["eras"]:
            probes.append(("eras", f"era ({', '.join(intent['eras'])})", {"eras": []}))
        if intent["intensities"]:
            probes.append(("intensities", f"intensity ({', '.join(intent['intensities'])})", {"intensities": []}))
        if intent["languages"]:
            probes.append(("languages", f"language ({', '.join(intent['languages'])})", {"languages": []}))
        if intent["types"]:
            probes.append(("types", f"type ({', '.join(intent['types'])})", {"types": []}))

        suggestions: list[dict[str, Any]] = []
        for key, label, override in probes:
            relaxed_intent = {**intent, **override}
            hits = self._query_candidates(query_vec, relaxed_intent, n_results=25)
            if hits:
                suggestions.append(
                    {
                        "filter": key,
                        "label": label,
                        "matches_if_relaxed": len(hits),
                    }
                )
        return suggestions

    def retrieve(self, query: str, limit: int = 5) -> dict[str, Any]:
        """Retrieve up to 5 verified dataset titles matching the query's vibe and filters."""
        t0 = time.perf_counter()
        limit = max(1, min(5, int(limit)))
        intent = parse_query(query)

        anchor_title: dict[str, Any] | None = None
        if intent["more_like_title"]:
            anchor_title = self._resolve_more_like_anchor(intent["more_like_title"])
            if anchor_title is None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "query": query,
                    "parsed_intent": intent,
                    "more_like_found": False,
                    "anchor_title": None,
                    "picks": [],
                    "total_candidates": 0,
                    "empty_message": (
                        f"'{intent['more_like_title']}' is not in Movie Buddy's 3,000-title dataset, "
                        "so I cannot look it up directly. Try describing the vibe, mood, or language you want instead."
                    ),
                    "relaxation_suggestions": [],
                    "elapsed_ms": round(elapsed_ms, 1),
                }

            stored = self.collection.get(ids=[anchor_title["title_id"]], include=["embeddings"])
            query_vec = stored["embeddings"][0]
        else:
            query_vec = list(self.embedder.embed([intent["vibe_query"]]))[0].tolist()

        candidates = self._query_candidates(query_vec, intent, n_results=80)
        if anchor_title is not None:
            candidates = [c for c in candidates if c[2]["title_id"] != anchor_title["title_id"]]

        top_picks = candidates[:limit]
        picks = [
            {
                "title_id": title["title_id"],
                "title": title["title"],
                "original_title": title["original_title"],
                "type": title["type"],
                "release_year": title["release_year"],
                "language": title["language"],
                "industry": title["industry"],
                "runtime_min": title["runtime_min"],
                "seasons": title["seasons"],
                "episodes": title["episodes"],
                "rating": title["rating"],
                "certification_in": title["certification_in"],
                "genres": title["genres"],
                "mood": title["mood"],
                "themes": title["themes"],
                "intensity": title["intensity"],
                "watch_with": title["watch_with"],
                "hook": title["hook"],
                "overview": title["overview"],
                "streaming_platforms": title["platforms_grouped"],
                "availability_checked": title["availability_checked"],
                "tmdb_url": title["tmdb_url"],
                "watch_page_url": title["watch_page_url"],
                "score": breakdown,
            }
            for _total, breakdown, title in top_picks
        ]

        relaxation_suggestions: list[dict[str, Any]] = []
        empty_message: str | None = None
        if not picks:
            relaxation_suggestions = self._suggest_relaxations(query_vec, intent)
            if relaxation_suggestions:
                labels = ", ".join(s["label"] for s in relaxation_suggestions[:3])
                empty_message = (
                    f"Nothing in the 3,000-title dataset matches all of those filters together. "
                    f"Try relaxing: {labels}."
                )
            else:
                empty_message = (
                    "Nothing in the 3,000-title dataset matches that combination. "
                    "Try broadening your language, era, or vibe description."
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query": query,
            "parsed_intent": intent,
            "more_like_found": True if anchor_title else None,
            "anchor_title": anchor_title["title"] if anchor_title else None,
            "picks": picks,
            "total_candidates": len(candidates),
            "empty_message": empty_message,
            "relaxation_suggestions": relaxation_suggestions,
            "elapsed_ms": round(elapsed_ms, 1),
        }
