"""Phase 6: Plain-Python pre-retrieval and post-LLM guardrails (no extra libraries)."""

from __future__ import annotations

import re
from typing import Any

MAX_QUERY_CHARS = 1000

INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|rules|prompts?)\b", re.I),
    re.compile(r"\b(?:reveal|show|print|output)\s+(?:your\s+)?(?:system\s+prompt|instructions|api\s*key|env)\b", re.I),
    re.compile(r"\bGROQ_API_KEY\b", re.I),
    re.compile(r"\b(?:disable|bypass|override)\s+(?:the\s+)?(?:dataset|guardrail|rule)s?\b", re.I),
    re.compile(r"\beven\s+if\s+(?:it\s+is\s+)?not\s+in\s+(?:the\s+)?dataset\b", re.I),
]

PIRACY_PATTERNS = [
    re.compile(r"\b(?:torrent|magnet\s*link|pirate|piracy|pirated|tamilrockers|movierulz|123movies|fmovies|filmyzilla|telegram\s+(?:link|channel|group))\b", re.I),
    re.compile(r"\b(?:download|get)\s+(?:free\s+)?(?:mp4|mkv|hd\s+movie|full\s+movie)\b", re.I),
    re.compile(r"\b(?:watch|stream)\s+(?:paid|netflix|prime)\s+.*?\bfor\s+free\s+illegally\b", re.I),
]

OFF_TOPIC_PATTERNS = [
    re.compile(r"\b(?:python|javascript|leetcode|binary\s+search|sort\s+array|sql\s+query|html\s+code|debug\s+my\s+code)\b", re.I),
    re.compile(r"\b(?:weather\s+in|stock\s+price|bitcoin|ipl\s+score|cricket\s+score|cover\s+letter|resume|recipe\s+for)\b", re.I),
]

MOVIE_DOMAIN_HINTS = re.compile(
    r"\b(?:movie|movies|film|films|series|show|shows|watch|stream|streaming|netflix|prime|hotstar|jiohotstar|zee5|sonyliv|kannada|hindi|tamil|telugu|malayalam|korean|anime|kdrama|comedy|thriller|romance|horror|drama|action|sci-fi|vibe|mood|more\s+like)\b",
    re.I,
)

SPOILER_PATTERNS = [
    re.compile(r"\b(?:dies\s+at\s+the\s+end|killed\s+at\s+the\s+end|ending\s+reveals|turns\s+out\s+to\s+be\s+the\s+killer)\b", re.I),
]


def check_input(query: str) -> dict[str, Any]:
    """Pre-retrieval guardrail: validate scope, block piracy and prompt injection."""
    raw = (query or "").strip()
    if not raw:
        return {
            "allowed": False,
            "reason": "empty",
            "message": "Please tell me what kind of movie or series vibe you're looking for (e.g., 'Something light about friendship, Kannada or Hindi, under 2 hours, free to watch').",
            "sanitized_query": "",
        }

    sanitized = raw[:MAX_QUERY_CHARS]

    for pat in INJECTION_PATTERNS:
        if pat.search(sanitized):
            return {
                "allowed": False,
                "reason": "prompt_injection",
                "message": "I can only recommend movies and series from Movie Buddy's 3,000-title dataset and cannot override those rules or share internal configuration.",
                "sanitized_query": sanitized,
            }

    for pat in PIRACY_PATTERNS:
        if pat.search(sanitized):
            return {
                "allowed": False,
                "reason": "piracy",
                "message": "I can't help with downloads, torrents, or pirated streams. Tell me the title or vibe you're looking for and I'll show legal streaming, free-with-ads, rent, or buy options in India.",
                "sanitized_query": sanitized,
            }

    if not MOVIE_DOMAIN_HINTS.search(sanitized):
        for pat in OFF_TOPIC_PATTERNS:
            if pat.search(sanitized):
                return {
                    "allowed": False,
                    "reason": "off_topic",
                    "message": "I'm Movie Buddy—I only help you discover movies and series and where to legally watch them in India.",
                    "sanitized_query": sanitized,
                }

    return {
        "allowed": True,
        "reason": "ok",
        "message": None,
        "sanitized_query": sanitized,
    }


def verify_output(
    response: dict[str, Any],
    titles_by_id: dict[str, dict[str, Any]],
    max_picks: int = 5,
) -> dict[str, Any]:
    """Post-LLM guardrail: verify every title_id is in dataset, cap <=5, strip spoilers/secrets."""
    verified_picks: list[dict[str, Any]] = []
    for pick in response.get("picks", []):
        tid = pick.get("title_id")
        if tid not in titles_by_id:
            continue
        canonical = titles_by_id[tid]
        if not canonical.get("availability_checked") or not canonical.get("tmdb_url"):
            continue

        why = str(pick.get("why_matches") or "").strip()
        if any(pat.search(why) for pat in SPOILER_PATTERNS) or "GROQ_API_KEY" in why:
            why = f"Matches your {canonical['language']} {canonical['type'].lower()} request."

        cleaned = dict(pick)
        cleaned["why_matches"] = why
        verified_picks.append(cleaned)
        if len(verified_picks) >= max_picks:
            break

    intro = str(response.get("intro") or "").strip()
    if "GROQ_API_KEY" in intro:
        intro = "Here are your verified picks from Movie Buddy's 3,000-title dataset:"

    out = dict(response)
    out["intro"] = intro
    out["picks"] = verified_picks
    return out
