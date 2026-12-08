"""Phase 1: Load and clean all sheets from data/movie_buddy_starter_3000.xlsx."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import openpyxl

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_XLSX_PATH = ROOT / "data" / "movie_buddy_starter_3000.xlsx"
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"

ACCESS_PRIORITY = {
    "Free": 0,
    "Free with ads": 1,
    "Subscription": 2,
    "Rent": 3,
    "Buy": 4,
}


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    text = str(val).strip()
    return text if text else None


def _to_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return None


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return round(float(val), 2)
    except (TypeError, ValueError):
        return None


def _to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    return str(val).strip().lower() in {"true", "1", "yes"}


def _split_csv(val: Any) -> list[str]:
    if val is None:
        return []
    seen: set[str] = set()
    items: list[str] = []
    for part in str(val).split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            items.append(cleaned)
    return items


def _read_sheet_dicts(ws: openpyxl.worksheet.worksheet.Worksheet) -> list[dict[str, Any]]:
    rows_iter = ws.iter_rows(values_only=True)
    header_row = next(rows_iter, None)
    if header_row is None:
        return []
    headers = [str(h).strip() for h in header_row]
    records: list[dict[str, Any]] = []
    for row in rows_iter:
        if row is None or all(cell is None or str(cell).strip() == "" for cell in row):
            continue
        padded = list(row) + [None] * (len(headers) - len(row))
        records.append(dict(zip(headers, padded[: len(headers)])))
    return records


def load_and_clean_workbook(
    xlsx_path: Path = DEFAULT_XLSX_PATH,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> dict[str, Any]:
    """Load all 4 workbook sheets, clean per Data dictionary, and save into data/processed."""
    xlsx_path = Path(xlsx_path)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        expected_sheets = {"Titles", "Where to watch", "Data dictionary", "Sources and credits"}
        missing_sheets = expected_sheets - set(wb.sheetnames)
        if missing_sheets:
            raise ValueError(f"Workbook missing expected sheets: {sorted(missing_sheets)}")

        raw_titles = _read_sheet_dicts(wb["Titles"])
        raw_wtw = _read_sheet_dicts(wb["Where to watch"])
        raw_dict = _read_sheet_dicts(wb["Data dictionary"])
        raw_credits = _read_sheet_dicts(wb["Sources and credits"])
    finally:
        wb.close()

    # 1. Clean Where to watch sheet
    where_to_watch_clean: list[dict[str, Any]] = []
    wtw_by_title: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_wtw_keys: set[tuple[str, str, str, str, str]] = set()
    as_of_dates: set[str] = set()

    for row in raw_wtw:
        tid = _clean_str(row.get("title_id"))
        if not tid:
            continue
        platform = _clean_str(row.get("platform")) or "Unknown"
        platform_group = _clean_str(row.get("platform_group")) or platform
        access_type = _clean_str(row.get("access_type")) or "Unknown"
        region = _clean_str(row.get("region")) or "IN"
        as_of = _clean_str(row.get("as_of")) or ""
        title_name = _clean_str(row.get("title")) or ""

        dedup_key = (tid, platform, platform_group, access_type, region)
        if dedup_key in seen_wtw_keys:
            continue
        seen_wtw_keys.add(dedup_key)

        if as_of:
            as_of_dates.add(as_of)

        clean_wtw = {
            "title_id": tid,
            "title": title_name,
            "platform": platform,
            "platform_group": platform_group,
            "access_type": access_type,
            "region": region,
            "as_of": as_of,
        }
        where_to_watch_clean.append(clean_wtw)
        wtw_by_title[tid].append(clean_wtw)

    # 2. Clean Titles sheet and join Where to watch
    titles_clean: list[dict[str, Any]] = []
    titles_by_id: dict[str, dict[str, Any]] = {}

    for row in raw_titles:
        tid = _clean_str(row.get("title_id"))
        if not tid:
            continue
        if tid in titles_by_id:
            raise ValueError(f"Duplicate title_id detected: {tid}")

        offers = sorted(
            wtw_by_title.get(tid, []),
            key=lambda o: (ACCESS_PRIORITY.get(o["access_type"], 99), o["platform_group"].lower(), o["platform"].lower()),
        )

        # Group offers by platform_group (and keep exact platform names)
        grouped_by_platform: list[dict[str, Any]] = []
        plat_lookup: dict[str, dict[str, Any]] = {}
        for off in offers:
            pg = off["platform_group"]
            if pg not in plat_lookup:
                plat_lookup[pg] = {
                    "platform_group": pg,
                    "platforms": [],
                    "access_types": [],
                    "region": off["region"],
                    "as_of": off["as_of"],
                }
                grouped_by_platform.append(plat_lookup[pg])
            if off["platform"] not in plat_lookup[pg]["platforms"]:
                plat_lookup[pg]["platforms"].append(off["platform"])
            if off["access_type"] not in plat_lookup[pg]["access_types"]:
                plat_lookup[pg]["access_types"].append(off["access_type"])

        data_as_of = _clean_str(row.get("data_as_of")) or ""
        if data_as_of:
            as_of_dates.add(data_as_of)
        availability_checked = offers[0]["as_of"] if offers and offers[0]["as_of"] else data_as_of

        # Data dictionary rule: empty certification_in -> "Unknown"
        cert_raw = _clean_str(row.get("certification_in"))
        certification_in = cert_raw if cert_raw is not None else "Unknown"

        free_to_watch = _to_bool(row.get("free_to_watch"))
        has_free_offer = any(o["access_type"] in ("Free", "Free with ads") for o in offers)
        if free_to_watch != has_free_offer:
            free_to_watch = has_free_offer

        clean_title = {
            "title_id": tid,
            "type": _clean_str(row.get("type")) or "Movie",
            "title": _clean_str(row.get("title")) or "",
            "original_title": _clean_str(row.get("original_title")) or (_clean_str(row.get("title")) or ""),
            "language": _clean_str(row.get("language")) or "Unknown",
            "industry": _clean_str(row.get("industry")) or "Unknown",
            "origin_country": _clean_str(row.get("origin_country")) or "",
            "release_year": _to_int(row.get("release_year")),
            "era": _clean_str(row.get("era")) or "",
            "runtime_min": _to_int(row.get("runtime_min")),
            "length_bucket": _clean_str(row.get("length_bucket")),
            "seasons": _to_int(row.get("seasons")),
            "episodes": _to_int(row.get("episodes")),
            "binge_hours": _to_float(row.get("binge_hours")),
            "status": _clean_str(row.get("status")),
            "certification_in": certification_in,
            "genres": _split_csv(row.get("genres")),
            "keywords": _split_csv(row.get("keywords")),
            "mood": _split_csv(row.get("mood")),
            "themes": _split_csv(row.get("themes")),
            "intensity": _clean_str(row.get("intensity")) or "Medium",
            "watch_with": _split_csv(row.get("watch_with")),
            "content_notes": _split_csv(row.get("content_notes")),
            "hook": _clean_str(row.get("hook")) or "",
            "overview": _clean_str(row.get("overview")) or "",
            "director_or_creator": _clean_str(row.get("director_or_creator")) or "",
            "top_cast": _split_csv(row.get("top_cast")),
            "rating": _to_float(row.get("rating")),
            "vote_count": _to_int(row.get("vote_count")) or 0,
            "popularity": _to_float(row.get("popularity")) or 0.0,
            "streaming_in": _split_csv(row.get("streaming_in")),
            "free_to_watch": free_to_watch,
            "watch_page_url": _clean_str(row.get("watch_page_url")) or "",
            "poster_url": _clean_str(row.get("poster_url")),
            "tmdb_url": _clean_str(row.get("tmdb_url")) or "",
            "imdb_url": _clean_str(row.get("imdb_url")),
            "has_plot": _to_bool(row.get("has_plot")),
            "search_text": _clean_str(row.get("search_text")) or "",
            "data_as_of": data_as_of,
            "availability_checked": availability_checked,
            "where_to_watch": offers,
            "platforms_grouped": grouped_by_platform,
            "platform_groups": sorted({o["platform_group"] for o in offers}),
            "access_types": sorted({o["access_type"] for o in offers}),
        }
        titles_clean.append(clean_title)
        titles_by_id[tid] = clean_title

    # 3. Clean Data dictionary & Sources and credits sheets
    data_dictionary_clean = [
        {
            "sheet": _clean_str(r.get("sheet")) or "",
            "column": _clean_str(r.get("column")) or "",
            "meaning": _clean_str(r.get("meaning")) or "",
            "source": _clean_str(r.get("source")) or "",
            "used_for": _clean_str(r.get("used_for")) or "",
        }
        for r in raw_dict
    ]

    sources_and_credits_clean = [
        {
            "item": _clean_str(r.get("item")) or "",
            "credit": _clean_str(r.get("credit")) or "",
        }
        for r in raw_credits
    ]

    # Atomic JSON writes into data/processed/
    def _write_json(path: Path, payload: Any) -> None:
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, path)

    _write_json(processed_dir / "titles_clean.json", titles_clean)
    _write_json(processed_dir / "where_to_watch_clean.json", where_to_watch_clean)
    _write_json(processed_dir / "data_dictionary.json", data_dictionary_clean)
    _write_json(processed_dir / "sources_and_credits.json", sources_and_credits_clean)

    titles_store = {
        "metadata": {
            "total_titles": len(titles_clean),
            "movie_count": sum(1 for t in titles_clean if t["type"] == "Movie"),
            "series_count": sum(1 for t in titles_clean if t["type"] == "Series"),
            "total_where_to_watch_raw": len(raw_wtw),
            "total_where_to_watch_clean": len(where_to_watch_clean),
            "data_dictionary_rows": len(data_dictionary_clean),
            "sources_and_credits_rows": len(sources_and_credits_clean),
            "as_of_dates": sorted(as_of_dates),
        },
        "credits": sources_and_credits_clean,
        "titles_by_id": titles_by_id,
    }
    _write_json(processed_dir / "titles_store.json", titles_store)

    return {
        "titles_clean": titles_clean,
        "where_to_watch_clean": where_to_watch_clean,
        "data_dictionary": data_dictionary_clean,
        "sources_and_credits": sources_and_credits_clean,
        "metadata": titles_store["metadata"],
    }


if __name__ == "__main__":
    result = load_and_clean_workbook()
    print(json.dumps(result["metadata"], indent=2))
