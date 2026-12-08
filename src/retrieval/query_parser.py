"""Phase 4: Deterministic natural-language query and filter parser (no LLM)."""

from __future__ import annotations

import re
from typing import Any

FILTER_STOPWORDS = frozenset(
    {
        "a", "an", "and", "any", "about", "all", "am", "are", "as", "at", "be", "been",
        "best", "between", "but", "by", "can", "could", "do", "does", "for", "from",
        "get", "give", "good", "great", "have", "here", "i", "if", "in", "into", "is",
        "it", "its", "just", "like", "looking", "me", "more", "most", "movie", "movies",
        "film", "films", "series", "show", "shows", "my", "need", "new", "not", "of",
        "on", "one", "or", "out", "over", "please", "recommend", "recommendation",
        "recommendations", "something", "some", "stream", "streaming", "suggest",
        "tell", "than", "that", "the", "their", "them", "then", "there", "these",
        "they", "this", "those", "to", "too", "under", "up", "us", "want", "watch",
        "watching", "what", "when", "where", "which", "who", "with", "would", "you",
        "your", "hours", "hour", "hrs", "hr", "minutes", "minute", "mins", "min",
        "less", "below", "within", "above", "longer", "shorter", "free", "india",
        "kannada", "sandalwood", "hindi", "bollywood", "tamil", "kollywood",
        "telugu", "tollywood", "malayalam", "mollywood", "english", "hollywood",
        "korean", "kdrama", "japanese", "spanish", "french", "indian", "south",
        "netflix", "amazon", "prime", "video", "jiohotstar", "hotstar", "disney",
        "zee5", "sonyliv", "sony", "liv", "sun", "nxt", "aha", "mx", "player",
        "manoramamax", "lionsgate", "crunchyroll", "mubi", "youtube", "apple",
        "vi", "shemaroome", "hungama", "subscription", "rent", "buy", "ott",
        "alone", "solo", "parents", "date", "night", "hidden", "gem", "gems",
        "underrated", "rated", "top", "critically", "acclaimed", "episodes",
        "episode", "seasons", "season", "binge", "bingeable", "short", "quick",
        "recent", "latest", "classic", "90s", "80s", "70s", "2000s", "2010s",
        "2020s", "1990s", "1980s", "1970s", "also", "either", "only", "very",
    }
)

LANGUAGE_PATTERNS: list[tuple[re.Pattern[str], list[str]]] = [
    (re.compile(r"\b(?:kannada|sandalwood)\b", re.I), ["Kannada"]),
    (re.compile(r"\b(?:hindi|bollywood)\b", re.I), ["Hindi"]),
    (re.compile(r"\b(?:tamil|kollywood)\b", re.I), ["Tamil"]),
    (re.compile(r"\b(?:telugu|tollywood)\b", re.I), ["Telugu"]),
    (re.compile(r"\b(?:malayalam|mollywood)\b", re.I), ["Malayalam"]),
    (re.compile(r"\b(?:english|hollywood)\b", re.I), ["English"]),
    (re.compile(r"\b(?:korean|k-?drama|kdrama)\b", re.I), ["Korean"]),
    (re.compile(r"\b(?:japanese|anime|j-?drama)\b", re.I), ["Japanese"]),
    (re.compile(r"\bspanish\b", re.I), ["Spanish"]),
    (re.compile(r"\bfrench\b", re.I), ["French"]),
    (re.compile(r"\bsouth indian\b", re.I), ["Kannada", "Tamil", "Telugu", "Malayalam"]),
    (re.compile(r"\bindian\b", re.I), ["Kannada", "Hindi", "Tamil", "Telugu", "Malayalam"]),
]

PLATFORM_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bnetflix\b", re.I), "Netflix"),
    (re.compile(r"\b(?:amazon\s*prime(?:\s*video)?|prime\s*video)\b", re.I), "Amazon Prime Video"),
    (re.compile(r"\b(?:jio\s*hotstar|hotstar|disney\+?\s*hotstar)\b", re.I), "JioHotstar"),
    (re.compile(r"\bzee\s*5\b", re.I), "ZEE5"),
    (re.compile(r"\bsony\s*liv\b", re.I), "SonyLIV"),
    (re.compile(r"\bsun\s*nxt\b", re.I), "Sun NXT"),
    (re.compile(r"\b(?:amazon\s*)?mx\s*player\b", re.I), "MX Player"),
    (re.compile(r"\baha\b", re.I), "aha"),
    (re.compile(r"\bmanorama\s*max\b", re.I), "ManoramaMAX"),
    (re.compile(r"\blionsgate(?:\s*play)?\b", re.I), "Lionsgate Play"),
    (re.compile(r"\bcrunchyroll\b", re.I), "Crunchyroll"),
    (re.compile(r"\bmubi\b", re.I), "MUBI"),
    (re.compile(r"\byoutube\b", re.I), "YouTube"),
    (re.compile(r"\bapple\s*tv\b", re.I), "Apple TV"),
    (re.compile(r"\bvi\s*movies(?:\s*and\s*tv)?\b", re.I), "Vi Movies and TV"),
    (re.compile(r"\bshemaroo(?:\s*me)?\b", re.I), "ShemarooMe"),
    (re.compile(r"\bhungama(?:\s*play)?\b", re.I), "Hungama Play"),
]

MOOD_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:funny|comedy|hilarious|laugh|witty|humou?r|romcom|rom-com|slapstick|quirky|goofy|fun)\b", re.I), "Funny"),
    (re.compile(r"\b(?:feel[\s-]?good|heartwarming|uplifting|cheerful|wholesome|sweet|happy|joyful|delightful)\b", re.I), "Feel good"),
    (re.compile(r"\b(?:comforting|cozy|cosy|warm|soothing|gentle|relaxing|chill|rainy day)\b", re.I), "Comforting"),
    (re.compile(r"\b(?:hopeful|inspiring|inspirational|motivating|triumphant|optimistic)\b", re.I), "Hopeful"),
    (re.compile(r"\b(?:romantic|romance|love story|mushy|swoon|passionate)\b", re.I), "Romantic"),
    (re.compile(r"\b(?:nostalgic|nostalgia|throwback|retro|childhood)\b", re.I), "Nostalgic"),
    (re.compile(r"\b(?:tense|gripping|nail[\s-]?biting|edge of (?:my |the )?seat|suspense(?:ful)?|thriller|high[\s-]?stakes)\b", re.I), "Tense"),
    (re.compile(r"\b(?:dark|gritty|noir|bleak|sinister|twisted|brooding)\b", re.I), "Dark"),
    (re.compile(r"\b(?:chilling|scary|creepy|eerie|horror|spooky|haunting|terrifying)\b", re.I), "Chilling"),
    (re.compile(r"\b(?:mind[\s-]?bending|trippy|cerebral|twist|puzzle|time loop|surreal)\b", re.I), "Mind bending"),
    (re.compile(r"\b(?:thought[\s-]?provoking|philosophical|deep|meaningful|poignant|nuanced|smart)\b", re.I), "Thought provoking"),
    (re.compile(r"\b(?:epic|grand|sweeping|spectacle|larger than life|blockbuster|action[\s-]?packed)\b", re.I), "Epic"),
    (re.compile(r"\b(?:heartbreaking|sad|tearjerker|emotional|tragic|cry|bittersweet|moving)\b", re.I), "Heartbreaking"),
]

THEME_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:friendship|friends|buddy|buddies|bromance|pals?|dosti|yaari|gang|roommates?|mates)\b", re.I), "Friendship"),
    (re.compile(r"\b(?:first love|young love|crush|high school romance)\b", re.I), "First love"),
    (re.compile(r"\b(?:family|parents?|siblings?|father|mother|brother|sister|generational)\b", re.I), "Family"),
    (re.compile(r"\b(?:crime|mystery|detective|whodunit|investigation|heist|murder|police|cop)\b", re.I), "Crime and mystery"),
    (re.compile(r"\b(?:music|musical|band|singer|concert|rockstar|melody)\b", re.I), "Music"),
    (re.compile(r"\b(?:superhero|superheroes|superpower|comic book|marvel|dc)\b", re.I), "Superheroes"),
    (re.compile(r"\b(?:revenge|vengeance|payback|retribution)\b", re.I), "Revenge"),
    (re.compile(r"\b(?:survival|survive|stranded|wilderness|apocalypse)\b", re.I), "Survival"),
    (re.compile(r"\b(?:college|campus|university|hostel|student)\b", re.I), "College life"),
    (re.compile(r"\b(?:social issue|society|inequality|caste|justice|corruption|system)\b", re.I), "Social issues"),
    (re.compile(r"\b(?:self[\s-]?discovery|soul[\s-]?searching|finding oneself|identity)\b", re.I), "Self discovery"),
    (re.compile(r"\b(?:coming of age|growing up|teen|adolescence|youth)\b", re.I), "Coming of age"),
    (re.compile(r"\b(?:sports?|cricket|football|boxing|athlete|coach|championship|tournament)\b", re.I), "Sports"),
    (re.compile(r"\b(?:small town|village|rural|countryside|hometown)\b", re.I), "Small town"),
    (re.compile(r"\b(?:female lead|women[\s-]?centric|strong woman|heroine)\b", re.I), "Female lead"),
    (re.compile(r"\b(?:time travel|time loop|multiverse|parallel universe)\b", re.I), "Time travel"),
    (re.compile(r"\b(?:mythology|folklore|legend|folktale|mythic)\b", re.I), "Mythology and folklore"),
    (re.compile(r"\b(?:mental health|depression|anxiety|therapy|grief|healing)\b", re.I), "Mental health"),
    (re.compile(r"\b(?:road trip|travel|journey|backpacking|highway)\b", re.I), "Road trip"),
    (re.compile(r"\b(?:underdog|rags to riches|against all odds|comeback)\b", re.I), "Underdog"),
]

GENRE_PATTERNS: list[tuple[re.Pattern[str], list[str]]] = [
    (re.compile(r"\b(?:sci[\s-]?fi|science fiction)\b", re.I), ["Science Fiction", "Sci-Fi & Fantasy"]),
    (re.compile(r"\b(?:thriller|suspense)\b", re.I), ["Thriller", "Mystery"]),
    (re.compile(r"\b(?:comedy|funny|romcom|rom-com)\b", re.I), ["Comedy"]),
    (re.compile(r"\b(?:romance|romantic|romcom|rom-com)\b", re.I), ["Romance"]),
    (re.compile(r"\b(?:horror|scary|ghost)\b", re.I), ["Horror"]),
    (re.compile(r"\b(?:action)\b", re.I), ["Action", "Action & Adventure"]),
    (re.compile(r"\b(?:adventure)\b", re.I), ["Adventure", "Action & Adventure"]),
    (re.compile(r"\b(?:animation|animated|anime)\b", re.I), ["Animation"]),
    (re.compile(r"\b(?:fantasy)\b", re.I), ["Fantasy", "Sci-Fi & Fantasy"]),
    (re.compile(r"\b(?:documentary|docu)\b", re.I), ["Documentary"]),
    (re.compile(r"\b(?:drama)\b", re.I), ["Drama"]),
    (re.compile(r"\b(?:crime)\b", re.I), ["Crime"]),
    (re.compile(r"\b(?:mystery)\b", re.I), ["Mystery"]),
]

MORE_LIKE_RE = re.compile(
    r"\b(?:more\s+like|similar\s+to|like\s+the\s+(?:movie|film|series|show)|movies?\s+like|series\s+like)\s+[\"']?([^,\"'.?!\n]+)",
    re.I,
)


def parse_query(query: str) -> dict[str, Any]:
    """Extract structured metadata filters and semantic vibe text from a user query."""
    raw = (query or "").strip()
    lower = raw.lower()

    # Mask platform names before checking generic words like "tv"
    masked = lower
    platforms: list[str] = []
    for pat, pgroup in PLATFORM_PATTERNS:
        if pat.search(masked):
            if pgroup not in platforms:
                platforms.append(pgroup)
            masked = pat.sub(" ", masked)

    # Languages
    languages: list[str] = []
    for pat, langs in LANGUAGE_PATTERNS:
        if pat.search(lower):
            for lang in langs:
                if lang not in languages:
                    languages.append(lang)

    # Type (Movie vs Series)
    types: list[str] = []
    wants_movie = bool(re.search(r"\b(?:movies?|films?|cinema|feature)\b", masked))
    wants_series = bool(
        re.search(r"\b(?:series|shows?|web\s*series|tv\s*shows?|tv|episodes?|seasons?|binge|kdrama|k-drama|anime|sitcoms?)\b", masked)
    )
    if wants_movie and not wants_series:
        types = ["Movie"]
    elif wants_series and not wants_movie:
        types = ["Series"]

    # Runtime / Binge duration
    max_runtime_min: int | None = None
    min_runtime_min: int | None = None
    max_binge_hours: float | None = None
    episode_duration_hint = bool(re.search(r"\b(?:episodes?|eps?)\b", lower))

    m_under_hr = re.search(
        r"\b(?:under|less than|below|within|max|up to|<=|<|at most)\s+(?:an?|(\d+(?:\.\d+)?))\s*(?:hours?|hrs?|h)\b",
        lower,
    )
    if m_under_hr:
        hrs = float(m_under_hr.group(1)) if m_under_hr.group(1) else 1.0
        if "binge" in lower:
            max_binge_hours = hrs
        else:
            max_runtime_min = int(round(hrs * 60))

    m_under_min = re.search(
        r"\b(?:under|less than|below|within|max|up to|<=|<|at most)\s+(\d+)\s*(?:minutes?|mins?|m)\b",
        lower,
    )
    if m_under_min:
        max_runtime_min = int(m_under_min.group(1))

    m_over_hr = re.search(
        r"\b(?:over|more than|above|at least|>=|>|longer than)\s+(?:an?|(\d+(?:\.\d+)?))\s*(?:hours?|hrs?|h)\b",
        lower,
    )
    if m_over_hr:
        hrs = float(m_over_hr.group(1)) if m_over_hr.group(1) else 1.0
        min_runtime_min = int(round(hrs * 60))

    m_over_min = re.search(
        r"\b(?:over|more than|above|at least|>=|>|longer than)\s+(\d+)\s*(?:minutes?|mins?|m)\b",
        lower,
    )
    if m_over_min:
        min_runtime_min = int(m_over_min.group(1))

    if max_runtime_min is None and re.search(r"\b(?:quick watch|short (?:movie|film|watch)|bite[\s-]?sized)\b", lower):
        max_runtime_min = 100
    if max_runtime_min is None and re.search(r"\bshort episodes?\b", lower):
        max_runtime_min = 30
        if not types:
            types = ["Series"]

    # Access types & free_to_watch
    access_types: list[str] = []
    wants_free = bool(
        re.search(r"\b(?:free(?:\s+to\s+watch)?|no subscription|without paying|ad[\s-]?supported|free with ads)\b", lower)
    )
    if wants_free:
        access_types.extend(["Free", "Free with ads"])
    if re.search(r"\b(?:subscription|included|ott)\b", lower) and not re.search(r"\bno subscription\b", lower):
        access_types.append("Subscription")
    if re.search(r"\brent(?:al)?\b", lower):
        access_types.append("Rent")
    if re.search(r"\b(?:buy|purchase)\b", lower):
        access_types.append("Buy")
    access_types = list(dict.fromkeys(access_types))
    free_only = wants_free and not any(a in access_types for a in ("Subscription", "Rent", "Buy"))

    # Intensity
    intensities: list[str] = []
    exclude_intensities: list[str] = []
    if re.search(r"\b(?:not\s+(?:too\s+)?heavy|not\s+(?:too\s+)?dark|nothing\s+heavy|nothing\s+dark)\b", lower):
        exclude_intensities.append("Heavy")
    elif re.search(r"\b(?:light|easy[\s-]?watch|breezy|casual|lighthearted|light-hearted)\b", lower):
        intensities.append("Light")
    if re.search(r"\b(?:heavy|intense|hard[\s-]?hitting)\b", lower) and not re.search(r"\bnot\s+(?:too\s+)?heavy\b", lower):
        if "Heavy" not in intensities and "Heavy" not in exclude_intensities:
            intensities.append("Heavy")

    # Watch with
    watch_with: list[str] = []
    if re.search(r"\b(?:alone|solo|by myself|on my own)\b", lower):
        watch_with.append("Alone")
    if re.search(r"\b(?:with friends|with the gang|friends night|watch with friends)\b", lower):
        watch_with.append("Friends")
    if re.search(r"\b(?:with family|with parents|family[\s-]?friendly|kids|children|whole family|parents)\b", lower):
        watch_with.append("Family")
    if re.search(r"\b(?:date night|with partner|with my (?:girlfriend|boyfriend|wife|husband|partner)|couple)\b", lower):
        watch_with.append("Date")

    # Moods, Themes, Genres
    moods = [label for pat, label in MOOD_PATTERNS if pat.search(lower)]
    themes = [label for pat, label in THEME_PATTERNS if pat.search(lower)]
    genres: list[str] = []
    for pat, glist in GENRE_PATTERNS:
        if pat.search(lower):
            for g in glist:
                if g not in genres:
                    genres.append(g)

    # Era / Year
    eras: list[str] = []
    year_min: int | None = None
    year_max: int | None = None
    for m_dec in re.finditer(r"\b(19\d0|20\d0)s?\b", lower):
        era_str = f"{m_dec.group(1)}s"
        if era_str not in eras:
            eras.append(era_str)
    for m_short_dec in re.finditer(r"\b([6-9]0)s\b", lower):
        era_str = f"19{m_short_dec.group(1)}s"
        if era_str not in eras:
            eras.append(era_str)
    if re.search(r"\b(?:recent|latest|brand new)\b", lower) and not eras:
        year_min = 2022
    m_after = re.search(r"\b(?:after|since|from)\s+(19\d{2}|20\d{2})\b", lower)
    if m_after:
        year_min = int(m_after.group(1))
    m_before = re.search(r"\b(?:before|prior to|pre[- ]?)(19\d{2}|20\d{2})\b", lower)
    if m_before:
        year_max = int(m_before.group(1))

    # Content guardrails & Quality
    family_safe = bool(re.search(r"\b(?:family[\s-]?safe|clean|safe for kids|with parents|kids|no nudity|no gore|no violence)\b", lower))
    exclude_notes: list[str] = []
    if re.search(r"\bno violence\b", lower):
        exclude_notes.append("Violence")
    if re.search(r"\bno gore\b", lower):
        exclude_notes.append("Gore")
    if re.search(r"\b(?:no sexual|no nudity|clean)\b", lower):
        exclude_notes.append("Sexual content")
    if family_safe:
        for note in ("Adults only (A)", "Sexual content", "Gore"):
            if note not in exclude_notes:
                exclude_notes.append(note)

    hidden_gem = bool(re.search(r"\b(?:hidden gems?|underrated|lesser[\s-]?known|slept on)\b", lower))
    top_rated = bool(re.search(r"\b(?:top rated|highest rated|critically acclaimed|must watch|best rated)\b", lower))

    # "More like <title>"
    more_like_title: str | None = None
    m_more = MORE_LIKE_RE.search(raw)
    if m_more:
        more_like_title = m_more.group(1).strip()

    # Build clean vibe query text for FastEmbed semantic search
    tokens = re.findall(r"[a-z0-9]+", masked)
    vibe_tokens = [t for t in tokens if t not in FILTER_STOPWORDS and not t.isdigit()]
    vibe_query = " ".join(vibe_tokens) if vibe_tokens else raw

    return {
        "raw_query": raw,
        "vibe_query": vibe_query,
        "types": types,
        "languages": languages,
        "platforms": platforms,
        "max_runtime_min": max_runtime_min,
        "min_runtime_min": min_runtime_min,
        "max_binge_hours": max_binge_hours,
        "episode_duration_hint": episode_duration_hint,
        "access_types": access_types,
        "free_only": free_only,
        "intensities": intensities,
        "exclude_intensities": exclude_intensities,
        "watch_with": watch_with,
        "moods": moods,
        "themes": themes,
        "genres": genres,
        "eras": eras,
        "year_min": year_min,
        "year_max": year_max,
        "family_safe": family_safe,
        "exclude_notes": exclude_notes,
        "hidden_gem": hidden_gem,
        "top_rated": top_rated,
        "more_like_title": more_like_title,
    }
