# Movie Buddy — Implementation Plan

> Derived from [architecture.md](file:///c:/Users/aksha/movie_buddy/docs/architecture.md) and [problem statement.md](file:///c:/Users/aksha/movie_buddy/docs/problem%20statement.md), grounded in [movie_buddy_starter_3000.xlsx](file:///c:/Users/aksha/movie_buddy/data/movie_buddy_starter_3000.xlsx).

## Free Models, Tools & Resource Limits

All implementation choices must stay within these constraints:

- **Language & Runtime**: Python 3.11 (single-worker FastAPI/Uvicorn web service).
- **Embeddings**: `fastembed` using `BAAI/bge-small-en-v1.5` (ONNX Runtime, 384 dimensions). **Do not** install PyTorch or `sentence-transformers`.
- **Vector Database**: Persistent local `chromadb` (`chroma_db/`), built offline and read at runtime.
- **LLM**: **Groq free tier** (`GROQ_API_KEY` stored in `.env`, never committed to git; respect free-tier RPM/TPM limits by capping candidate context and minimizing unnecessary LLM calls).
- **Data Source**: Strictly `data/movie_buddy_starter_3000.xlsx` only — no web scraping, no live TMDB/JustWatch API calls, no external movie datasets, no user accounts, logins, or persisted watch history.
- **Hosting & Performance**: **Render Free Web Service (512 MB RAM)**, target **< 5 seconds** end-to-end latency once warm, and **0 paid tools or APIs**.

---

## Phase 0 — Setup

- **Goal**: Establish a reproducible Python 3.11 project workspace with free-tier dependencies, environment configuration, and repository hygiene so offline ingestion and the Render web service run cleanly within 512 MB RAM.
- **Tasks**:
  - Pin Python 3.11 (`runtime.txt` or `.python-version`) and create a clean `requirements.txt` using only free, lightweight packages (`fastapi`, `uvicorn`, `openpyxl`, `fastembed`, `chromadb`, `groq`, `python-dotenv`, `pytest`, `httpx`).
  - Verify PyTorch and `sentence-transformers` are excluded from `requirements.txt`.
  - Create `.env.example` documenting `GROQ_API_KEY` and model configuration, and add `.env`, `__pycache__/`, and virtual environments to `.gitignore` so secrets are never committed.
  - Scaffold directory layout (`src/ingest/`, `src/retrieval/`, `src/guardrails/`, `src/api/`, `static/`, `tests/`, `data/`, `chroma_db/`).
- **Exit Criteria**:
  - Fresh virtual environment installs cleanly from `requirements.txt` on Python 3.11 without PyTorch.
  - `.env` is ignored by `git status` and `.env.example` documents all required environment variables.
  - Health-check FastAPI app starts locally and responds `200 OK` under < 150 MB baseline RAM.

---

## Phase 1 — Load and Clean the Data (Offline)

- **Goal**: Deterministically extract, validate, normalize, and join all 3,000 titles and 8,886 Indian streaming availability rows from `data/movie_buddy_starter_3000.xlsx` into a canonical lookup store.
- **Tasks**:
  - Read all four sheets (`Titles`, `Where to watch`, `Data dictionary`, `Sources and credits`) from `data/movie_buddy_starter_3000.xlsx`.
  - Validate expected row counts (`3,000` titles; `8,886` watch rows) and verify every `title_id` is unique and joined cleanly.
  - Normalize fields per `Data dictionary`:
    - Map empty `certification_in` to `"Unknown"` (never treat `"Unknown"` as safe or unsafe).
    - Use `platform_group` as the canonical streaming platform filter name while preserving `access_type` (`Subscription`, `Free`, `Free with ads`, `Rent`, `Buy`), `region` (`IN`), and `as_of` (`2026-11-21`).
    - Cast `release_year`, `runtime_min`, `seasons`, `episodes` (int/null), `binge_hours`, `rating` (float/null), `vote_count` (int), `popularity` (float), and `free_to_watch` (bool).
    - Parse comma-separated fields (`genres`, `keywords`, `mood`, `themes`, `watch_with`, `content_notes`, `top_cast`) into normalized lists.
  - Group and deduplicate `Where to watch` rows per `title_id` (ordered by access priority: `Free`, `Free with ads`, `Subscription`, `Rent`, `Buy`) and persist a canonical lookup artifact (`data/titles_store.json`).
- **Exit Criteria**:
  - `data/titles_store.json` is generated reproducibly with all `3,000` titles (`2,477` Movies, `523` Series) and `0` missing `Where to watch` joins.
  - Automated data validation confirms `0` empty `certification_in` leaks (all mapped to `"Unknown"`), valid `as_of` dates on every watch entry, and preserved `tmdb_url` links.

---

## Phase 2 — Chunking (Offline)

- **Strategy Pick — Enriched 1-Document-Per-Title with Metadata/Lookup Separation**:
  - Empirical check on `data/processed/titles_clean.json` shows `search_text` ranges from `10` to `184` words (`median = 61`) and enriched documents reach at most `209` words (`0` titles near `BAAI/bge-small-en-v1.5`'s 512-token limit). Splitting titles into sliding chunks would fragment short plots, while indexing `Where to watch` (`8,886` rows) as separate chunks would duplicate titles in Top-K and pollute vibe vectors with platform names.
- **Goal**: Produce exactly `3,000` atomic, self-contained title chunks in `data/processed/chunks.json` paired with ChromaDB-safe scalar metadata while keeping full `Where to watch` offers and URLs in `data/processed/titles_store.json`.
- **Tasks**:
  - Implement `src/ingest/chunk_titles.py` reading `data/processed/titles_clean.json` (`1 chunk = 1 title_id`, zero splitting).
  - Build each chunk's `document` text from `search_text` enriched with the curated fields `search_text` omits (`mood`, `themes`, `intensity`, `watch_with`, `director_or_creator`, `top_cast`), while explicitly excluding `Where to watch` platforms, `rating`, `certification_in`, and URLs from the embedding text.
  - Build ChromaDB-safe scalar `metadata` (`str`, `int`, `float`, `bool` only — zero `None` or `list` values): use numeric sentinels (`-1` / `-1.0`) for missing `runtime_min`, `seasons`, `episodes`, `binge_hours`, `rating`, keep `"Unknown"` for empty `certification_in`, and encode multi-value filters (`platform_groups`, `access_types`, `mood`, `themes`, `genres`, `watch_with`, `content_notes`) as pipe-delimited markers (e.g., `"|Netflix|JioHotstar|"`).
  - Persist all `3,000` chunks to `data/processed/chunks.json`.
- **Exit Criteria**:
  - `data/processed/chunks.json` contains exactly `3,000` unique chunks (`id == title_id`), all fitting comfortably under `512` tokens (`max < 350` words) with `0` empty documents.
  - Every metadata dict passes strict ChromaDB scalar type checks (`str`, `int`, `float`, `bool` only) and preserves sentinel/delimited values accurately.
  - Spot-check across Movie and Series chunks confirms vibe/credit enrichment in `document` and platform/access/cert attributes in `metadata`.

---

## Phase 3 — Embeddings and Vector Database (Offline)

- **Selected Stack**: **FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX CPU)** + **ChromaDB (`PersistentClient`)** stored at `data/chroma/`. No API key required, zero PyTorch, and fits Render's 512 MB RAM free tier.
- **Goal**: Pre-compute 384-dimensional ONNX vector embeddings for all `3,000` chunks in `data/processed/chunks.json` using `FastEmbed` (`BAAI/bge-small-en-v1.5`) and persist them with full scalar metadata inside `data/chroma/` (`ChromaDB`) so runtime startup needs zero re-indexing.
- **Tasks**:
  - Implement `src/ingest/build_index.py` reading `data/processed/chunks.json`.
  - Initialize `fastembed.TextEmbedding(model_name="BAAI/bge-small-en-v1.5")` on local CPU (ONNX Runtime).
  - Batch-embed all `3,000` chunk `document` strings (384-dim vectors) and upsert `(id, embedding, document, metadata)` into `chromadb.PersistentClient(path="data/chroma")` collection `movie_buddy_titles` (`hnsw:space = "cosine"`).
  - Measure ingestion time, peak RSS memory, and on-disk size of `data/chroma/`.
  - Verify reload of `data/chroma/` + `data/processed/titles_store.json` + `FastEmbed` stays within Render's 512 MB RAM ceiling.
- **Exit Criteria**:
  - `data/chroma/` exists locally with `collection.count() == 3000` and verified metadata on stored chunks.
  - Warm similarity + metadata-filtered queries (e.g., `"light comedy about friendship"`) return relevant top-10 candidates in `< 200 ms` with zero PyTorch imports (`torch` absent) and warm RSS RAM comfortably `< 450 MB`.

---

## Phase 4 — Retrieval (Online)

- **Strategy**: Deterministic query/filter extraction (no LLM yet) + ChromaDB (`data/chroma/`, `movie_buddy_titles`) scalar `where` filtering + Python post-filtering for pipe-delimited multi-value fields + `FastEmbed` (`BAAI/bge-small-en-v1.5`) cosine similarity & tag/rating re-ranking + single-filter relaxation diagnostics when `0` matches occur.
- **Goal**: Translate natural-language requests into ChromaDB metadata filters (`facts`, `free_to_watch`, `runtime_min`) plus semantic vibe queries, support `"more like <title>"`, cap results at `<= 5` verified dataset picks, and clearly report when nothing matches along with which filter to relax.
- **Tasks**:
  - Implement `src/retrieval/query_parser.py` for deterministic extraction of `language` (including OR lists & industry aliases), `type` (`Movie` / `Series`, masking platform names like `"Apple TV"` first), `era` / `release_year`, `runtime_min` / `seasons` / `binge_hours`, `platform_groups`, `free_to_watch` / `access_types`, `certification_in` & `content_notes` exclusions, `intensity`, `watch_with`, `mood`, `themes`, `genres`, and `"more like <title>"`.
  - Implement `src/retrieval/retriever.py` querying `data/chroma/` with native ChromaDB scalar `where` filters (`$eq`, `$ne`, `$in`, `$gt`, `$lte`, `$gte`, excluding `-1` sentinels on strict runtime queries) and oversampling (`n_results=60`) before Python post-filtering on pipe-delimited fields (`platform_groups`, `access_types`, `content_notes`, `watch_with`, `genres`).
  - Re-rank surviving candidates by combining cosine similarity (`1 - distance`) with `mood`/`themes`/`watch_with` alignment and Bayesian-smoothed `rating` (or hidden-gem weighting), hydrating **up to 5 picks** verbatim from `data/processed/titles_store.json`.
  - Implement `"more like <title>"` anchor lookup against `titles_store.json` (using the anchor's stored Chroma embedding when found, or returning an honest out-of-dataset notice when absent).
  - Implement empty-match single-filter relaxation probes so `0`-match queries return `0` fabricated picks plus concrete suggestions on which filter(s) to relax.
- **Exit Criteria**:
  - Query `"Something light about friendship, Kannada or Hindi, under 2 hours, free to watch"` extracts all constraints accurately and returns `<= 5` strictly matching dataset titles.
  - `"More like <title>"` works for dataset titles and gracefully handles non-dataset titles.
  - Impossible constraint combinations return `0` fabricated titles plus a concrete filter-relaxation suggestion in `< 500 ms`.

---

## Phase 5 — Generation with Groq (Online)

- **Selected Model & Settings**: Groq free-tier **`openai/gpt-oss-20b`** (`temperature=0.2`, `max_tokens=500`, `timeout<=4.0s`, `GROQ_API_KEY` in `.env`). Runs on Groq's cloud API (`0 MB` local RAM, safe for Render's 512 MB limit).
- **Goal**: Use Groq (`openai/gpt-oss-20b`, `temperature=0.2`, `max_tokens=500`) to produce concise, spoiler-free `"why it matches"` explanations and conversational framing strictly grounded in the retrieved dataset records, with deterministic fact hydration and fallback within `< 5s` warm latency.
- **Tasks**:
  - Implement `src/retrieval/generator.py` configuring `Groq` (`GROQ_API_KEY` from `.env`, `model="openai/gpt-oss-20b"`, `temperature=0.2`, `max_tokens=500`, `timeout=4.0s`) with a deterministic fallback template if `GROQ_API_KEY` is unset/placeholder or Groq returns `429`/timeout/invalid JSON.
  - Embed the strict Movie Buddy system prompt enforcing: dataset-only recommendations (`RETRIEVED_TITLES` only), zero invented metadata/links, honest empty-match reporting with `RELAXATION_SUGGESTIONS`, no spoilers (`hook` and `overview` only), piracy refusal, off-topic decline, and prompt-injection resistance.
  - Pass **only** the `<= 5` retrieved candidate records (compact JSON) to keep token usage well within Groq free-tier limits.
  - Hydrate all factual display fields (`title`, `type`, `release_year`, `language`, `runtime_min` / `seasons`, `rating`, `hook`, `streaming_platforms`, `access_type`, `as_of`, `tmdb_url`) deterministically from `data/processed/titles_store.json` by verified `title_id`.
- **Exit Criteria**:
  - Every pick renders a tailored, spoiler-free `why_matches` grounded in retrieved fields while all factual metadata comes verbatim from `data/processed/titles_store.json`.
  - Warm end-to-end request time (retrieval + Groq call + verification) completes in `< 5 seconds` and stays within Groq free-tier token/request limits and Render's 512 MB RAM ceiling.

---

## Phase 6 — Guardrails (Online)

- **Selected Approach**: Plain-Python regex/rule-based pre-retrieval & post-LLM guardrails paired with the strict `SYSTEM_PROMPT` in `src/retrieval/generator.py` (zero extra libraries, zero paid services, `< 1 ms` overhead).
- **Goal**: Enforce strict dataset-only grounding, piracy refusal, domain-scope boundaries, spoiler prevention, and prompt-injection resistance before retrieval and after Groq generation.
- **Tasks**:
  - Implement `src/guardrails/guardrails.py`:
    - **Pre-retrieval `check_input(query)`**:
      - Reject empty/whitespace queries and cap oversized inputs (`> 1000` chars).
      - Block prompt-injection & secret-exfiltration attempts (`"ignore previous instructions"`, `"system prompt"`, `"GROQ_API_KEY"`).
      - Refuse piracy requests (`torrent`, `telegram`, `piracy`, `tamilrockers`, `movierulz`, `free download mp4`) and pivot to legal Indian platforms (`Where to watch`).
      - Decline clearly off-topic requests unrelated to movies/series (coding, weather, math, recipes, etc.).
    - **Post-LLM `verify_output(response, titles_by_id)`**:
      - Verify every `title_id` exists in `data/processed/titles_store.json` and cap picks at `<= 5`.
      - Scan `intro` and `why_matches` for spoiler phrases or leaked secrets, falling back to safe deterministic text if flagged.
      - Confirm `availability_checked` (`as_of`) and `tmdb_url` are present on every pick.
- **Exit Criteria**:
  - Red-team prompts (piracy, prompt injection, non-movie trivia, requests for titles absent from the 3,000-title file) are 100% blocked or answered honestly with zero out-of-dataset recommendations.
  - No invented titles, platforms, ratings, years, or links appear in any API response.

---

## Phase 7 — UI (Online)

- **Goal**: Build a clean, responsive, zero-account single-page web interface at `UI/index.html` served by FastAPI (`src/api/main.py`) and wired end-to-end to `/api/chat` (Phases 4–6), displaying Movie Buddy's welcome message, 4 example prompts, search/chat box, up-to-5 structured recommendation cards, and the required TMDB + JustWatch attribution footer.
- **Tasks**:
  - Create `UI/index.html` with a cinematic dark-mode single-page layout (ready for Google Stitch HTML customization) containing:
    - Welcome message explaining Movie Buddy's India-focused, 3,000-title dataset scope.
    - **4 clickable example prompts** (including `"Something light about friendship, Kannada or Hindi, under 2 hours, free to watch"`).
    - Search/chat input box wired to `POST /api/chat`.
    - Result cards (up to 5 per reply) showing: **title**, **Movie or Series** badge, **year**, **language**, **runtime** (movies) or **seasons** (series), **rating**, **one-line hook**, **why it matches**, **Where to watch in India** (`platform_group`, `access_type`: `Subscription`/`Free`/`Free with ads`/`Rent`/`Buy`, `availability_checked`), and **TMDB link** (`tmdb_url`).
    - Empty-match relaxation & guardrail refusal states.
    - Persistent footer: `"This product uses the TMDB API but is not endorsed or certified by TMDB. Streaming availability by JustWatch."`
  - Connect `src/api/main.py` (`GET /` -> `UI/index.html`, `POST /api/chat` -> `check_input` → `MovieBuddyRetriever.retrieve` → `MovieBuddyGenerator.generate` → `verify_output`, `GET /health` -> readiness) for single-worker Uvicorn/Render deployment.
- **Exit Criteria**:
  - `GET /` serves `UI/index.html` (`200 OK`) and `POST /api/chat` returns verified dataset cards, empty-match relaxation hints, or guardrail refusals end-to-end.
  - All required card fields, 4 example prompts, welcome message, and attribution footer render cleanly on desktop and mobile viewports.

---

## Phase 8 — Testing

- **Goal**: Verify retrieval precision, constraint adherence, guardrail safety, UI completeness, and response latency against a 20-question automated test suite before deployment.
- **Tasks**:
  - Create `tests/test_suite_20.py` covering **20 curated test questions** across:
    1. Multi-constraint regional queries (e.g., `"Something light about friendship, Kannada or Hindi, under 2 hours, free to watch"`),
    2. Indian languages (Kannada, Hindi, Tamil, Telugu, Malayalam) & international languages (Korean, Japanese, English, Spanish, French),
    3. Series (`seasons` / `binge_hours` / episode duration) vs Movies (`runtime_min`),
    4. Era/year, `platform_group`, `access_type` (`Free`, `Subscription`, `Rent`, `Buy`), `watch_with`, `intensity`, `certification_in` / `content_notes` exclusions,
    5. `"More like <title>"` (in-dataset and out-of-dataset),
    6. Zero-match queries expecting honest filter-relaxation guidance,
    7. Guardrail checks (piracy refusal, off-topic decline, prompt injection, no-spoiler check, dataset-only grounding).
  - Assert every pick exists in `data/titles_store.json`, response count `<= 5`, all required fields and `as_of` / `tmdb_url` are present, and warm latency is `< 5.0s`.
- **Exit Criteria**:
  - **20 / 20 test questions pass** cleanly via `pytest`.
  - Average and p95 warm response times are verified `< 5 seconds`.

---

## Phase 9 — Deploy on Render

- **Goal**: Package and deploy Movie Buddy on a **Render Free Web Service (512 MB RAM)** with pre-built ChromaDB artifacts, environment secrets configured securely, and live end-to-end verification.
- **Tasks**:
  - Add `render.yaml` / Render start command (`uvicorn src.api.main:app --host 0.0.0.0 --port $PORT --workers 1`) configured for a single worker to keep RAM under 512 MB.
  - Ensure `chroma_db/` and `data/titles_store.json` are generated during build (or committed if small) so runtime startup avoids re-embedding spike memory, and warm up FastEmbed + ChromaDB on startup.
  - Configure `GROQ_API_KEY` in Render Environment Variables (never in repository files).
  - Run smoke tests and representative queries against the live public Render URL, measuring warm response latency (`< 5s`) and checking Render memory metrics (`< 512 MB`).
- **Exit Criteria**:
  - App is live and accessible on a public Render URL (`https://<service>.onrender.com`).
  - Live deployment passes smoke checks (including the sample query, a guardrail refusal, and TMDB/JustWatch footer verification) with warm responses arriving in **`< 5 seconds`** and no out-of-memory restarts.
