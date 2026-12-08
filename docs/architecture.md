# Movie Buddy — System Architecture

> Derived from [problem statement.md](file:///c:/Users/aksha/movie_buddy/docs/problem%20statement.md) and the schema of [movie_buddy_starter_3000.xlsx](file:///c:/Users/aksha/movie_buddy/data/movie_buddy_starter_3000.xlsx).

Movie Buddy is a stateless, RAG-powered movie and series recommender for India. It recommends **up to 5 titles** per request **exclusively** from the fixed 3,000-title dataset and tells users where to legally watch them in India, complete with platform (`platform_group`), access type (`Subscription`, `Free`, `Free with ads`, `Rent`, `Buy`), and availability check date (`as_of`).

To stay well within the **Render Free Web Service (512 MB RAM)** limit and deliver responses in **under 5 seconds once warm**, the system is split cleanly into two pipelines:

1. **Offline Ingestion Pipeline** (build-time / pre-deploy): Parses, cleans, joins, chunks, embeds (via FastEmbed ONNX `BAAI/bge-small-en-v1.5`), and persists all 3,000 titles into a local **ChromaDB** vector store and a fast metadata/watch lookup store.
2. **Online Retrieval & Generation Pipeline** (runtime): Enforces input guardrails, extracts structured filters + vibe query, queries ChromaDB + FastEmbed, handles zero-match filter relaxation, generates grounded "why it matches" explanations via **Groq (free tier)**, verifies outputs against the canonical dataset, and renders result cards in the UI.

---

## High-Level System Overview

```mermaid
flowchart LR
    subgraph OFFLINE["Offline Ingestion (Build / Pre-Deploy)"]
        XLSX["Excel Dataset<br/>movie_buddy_starter_3000.xlsx"] --> ING["Clean, Join & Normalize<br/>Titles + Where to watch"]
        ING --> EMB["FastEmbed ONNX<br/>BAAI/bge-small-en-v1.5"]
        EMB --> CHROMA[("Persistent ChromaDB<br/>3,000 Title Vectors + Metadata")]
        ING --> LOOKUP[("Canonical JSON / SQLite Lookup<br/>Where to watch + Full Fields")]
    end

    subgraph ONLINE["Online Retrieval (Render 512 MB Web Service)"]
        USER["User<br/>Web Chat UI"] --> API["FastAPI / Python 3.11<br/>Stateless Backend"]
        API --> GUARD_IN["Input Guardrails<br/>Scope, Piracy, Injection"]
        GUARD_IN --> PARSE["Query & Filter Parser<br/>Vibe + Structured Filters"]
        PARSE --> RET["Hybrid Retriever<br/>FastEmbed + ChromaDB"]
        CHROMA -.->|"Vector + Metadata Query"| RET
        LOOKUP -.->|"Exact Fields & Watch Options"| VERIFY
        RET --> GROQ["Groq Free Tier LLM<br/>Grounded Ranking & Reasons"]
        GROQ --> VERIFY["Output Verifier<br/>Dataset-Only & No-Spoiler Check"]
        VERIFY --> API
        API --> USER
    end
```

---

## 1. Offline Ingestion Pipeline (Phases 1–3)

Offline ingestion runs once whenever `data/movie_buddy_starter_3000.xlsx` is updated (never per user request and with zero live scraping or external API calls). Pre-computing embeddings and persisting ChromaDB before serving keeps runtime memory low and avoids PyTorch/heavy ML dependencies on Render.

```mermaid
flowchart TD
    SRC["Source Workbook<br/>data/movie_buddy_starter_3000.xlsx"] --> READ["Read Sheets<br/>Titles (3,000) & Where to watch (8,886)"]
    READ --> CLEAN_T["Normalize Titles<br/>Empty certification_in = Unknown<br/>Cast release_year, runtime_min, seasons, rating"]
    READ --> CLEAN_W["Normalize Where to watch<br/>Use platform_group for platform names<br/>Keep access_type, region = IN, as_of"]
    CLEAN_T --> JOIN["Join on title_id<br/>Attach grouped watch options & as_of"]
    CLEAN_W --> JOIN
    JOIN --> CHUNK["1-Doc-Per-Title Chunking<br/>Build search_text + structured metadata"]
    CHUNK --> ONNX["FastEmbed ONNX Model<br/>BAAI/bge-small-en-v1.5 (384 dims)"]
    ONNX --> VDB[("ChromaDB Persistent Store<br/>Collection: movie_buddy_titles")]
    JOIN --> META_STORE[("Canonical Title Lookup<br/>Exact fields, links, watch rows")]
```

### Offline Steps

1. **Extract & Validate (`Titles` + `Where to watch`)**
   - Load `Titles` (3,000 rows: 2,477 Movies, 523 Series across 10 languages including Kannada, Hindi, Tamil, Telugu, Malayalam, English, Korean, Japanese, Spanish, French) and `Where to watch` (8,886 rows, region `IN`).
   - Validate schema against the `Data dictionary` sheet and record attribution from `Sources and credits`.

2. **Clean & Normalize**
   - **Certificates**: Treat empty `certification_in` strictly as `"Unknown"` (never inferred as safe or unsafe).
   - **Platform Names**: Use `platform_group` as the canonical platform filter name (e.g., `Netflix`, `Amazon Prime Video`, `JioHotstar`, `ZEE5`, `SonyLIV`, `Sun NXT`, `aha`, `MX Player`, `ManoramaMAX`, `Prime Video add on`, `Apple TV`, `YouTube`), while retaining display details and `access_type` (`Subscription`, `Free`, `Free with ads`, `Rent`, `Buy`).
   - **Numeric & Boolean Fields**: Normalize `release_year` (int), `runtime_min` (int or null; movie runtime or average series episode length), `seasons` / `episodes` / `binge_hours` (series), `rating` (float or null), `free_to_watch` (boolean), and `as_of` freshness date (`2026-11-21`).
   - **Multi-value Tags**: Parse comma-separated `genres`, `mood`, `themes`, `watch_with`, `content_notes`, and `keywords` into clean filterable structures.

3. **Chunking Strategy (1 Document = 1 Title)**
   - No arbitrary sliding-window text splitting is used because each row already represents a discrete recommendation unit (`search_text` combines title, year, language, type, genres, keywords, `hook`, and `overview`).
   - **Vector Document Text**: `search_text` enriched with canonical `mood`, `themes`, `intensity`, `watch_with`, `director_or_creator`, and `top_cast` so semantic vibe queries (`"something light about friendship"`) match both plot and curated mood/theme tags.
   - **ChromaDB Metadata**: Store Chroma-compatible scalar fields (`title_id`, `type`, `language`, `industry`, `era`, `release_year`, `runtime_min`, `seasons`, `binge_hours`, `certification_in`, `intensity`, `free_to_watch`, `rating`, `popularity`) plus flattened tag markers for fast `where` filtering.
   - **Canonical Lookup Store**: Persist complete per-title records (including the full grouped `Where to watch` list, `hook`, `overview`, `tmdb_url`, `watch_page_url`) keyed by `title_id` so online retrieval never relies on lossy LLM recall for facts.

4. **Embedding & Persistent Storage**
   - Embed all 3,000 title documents in batches using **FastEmbed** (`BAAI/bge-small-en-v1.5`, ONNX runtime — no PyTorch, no `sentence-transformers`).
   - Persist vectors and metadata to a local **ChromaDB** directory (`chroma_db/`) alongside the canonical lookup file (`data/titles_store.json`), ready to be loaded read-only by the online service.

---

## 2. Online Retrieval & Generation Pipeline (Phases 4–7)

Online retrieval is completely stateless (no user accounts, logins, or watch history). Every user message passes through safety guardrails, intent/filter extraction, metadata-filtered vector retrieval, Groq grounded generation, and strict output verification.

```mermaid
flowchart TD
    Q["User Query<br/>e.g. Something light about friendship,<br/>Kannada or Hindi, under 2 hrs, free"] --> G1{"Input Guardrails<br/>Movie/Series topic?<br/>No piracy or injection?"}
    G1 -->|"Off-topic"| REF_TOPIC["Polite Decline<br/>Movies & series in India only"]
    G1 -->|"Piracy request"| REF_PIRACY["Refuse Piracy<br/>Offer legal India platforms only"]
    G1 -->|"Valid & safe"| PARSE["Intent & Filter Extractor<br/>Filters + Vibe text + More-like check"]

    PARSE --> MORE{"More like a specific title?"}
    MORE -->|"Yes"| ANCHOR["Lookup Anchor Title in Dataset<br/>Use its embedding / search_text"]
    MORE -->|"No"| Q_EMB["Embed Vibe Query<br/>FastEmbed BAAI/bge-small-en-v1.5"]

    ANCHOR --> CHROMA_Q["ChromaDB Hybrid Query<br/>Metadata where-filters + Top-K Cosine"]
    Q_EMB --> CHROMA_Q

    CHROMA_Q --> CHECK_EMPTY{"Any matches found?"}
    CHECK_EMPTY -->|"No"| RELAX["Relaxation Analyzer<br/>Identify blocking filter(s) to relax"]
    RELAX --> RESP_EMPTY["Honest Empty-Match Reply<br/>Suggest specific filter to relax"]

    CHECK_EMPTY -->|"Yes (Top Candidates)"| RANK["Score, Deduplicate & Cap<br/>Select up to 5 verified candidates"]
    RANK --> LLM["Groq Free Tier LLM<br/>Generate why_matches (no spoilers)"]
    LLM --> V_OUT["Output Guardrail & Hydrator<br/>Verify title_ids in dataset<br/>Attach exact year, rating, watch rows, TMDB URL"]
    V_OUT --> CARDS["Render UI Cards (max 5)<br/>+ TMDB & JustWatch Footer"]
```

### Online Request Sequence

```mermaid
sequenceDiagram
    participant U as "User"
    participant UI as "Web Chat UI"
    participant API as "FastAPI Backend"
    participant GRD as "Guardrails"
    participant RET as "FastEmbed + ChromaDB"
    participant LLM as "Groq Free Tier"
    participant DB as "Canonical Dataset Store"

    U->>UI: Submit prompt or click example
    UI->>API: POST /api/chat (message)
    API->>GRD: Check scope, piracy, prompt injection
    alt Blocked (off-topic or piracy)
        GRD-->>API: Refusal message (legal options if applicable)
        API-->>UI: Safe refusal response
    else Allowed
        API->>LLM: Parse filters + vibe
        API->>RET: Query with metadata filters + BGE-small vector
        RET-->>API: Top candidate title_ids + distances
        API->>DB: Hydrate exact rows + Where to watch (as_of)
        alt 0 strict matches
            API->>RET: Probe relaxed filters to find nearest matches
            API-->>UI: Explain no match + suggest filter to relax
        else 1 to 5+ matches
            API->>LLM: Write concise why_matches from hook & overview only
            LLM-->>API: Structured reasons for selected title_ids
            API->>GRD: Verify all title_ids exist in dataset; overwrite facts from DB
            GRD-->>API: Verified up to 5 cards
            API-->>UI: Render pick cards + TMDB/JustWatch footer
        end
    end
```

### Online Component Details

1. **Input Guardrails (Phase 6)**
   - **Prompt Injection Defense**: System instructions isolate user messages as untrusted data; any attempt to override rules, reveal prompts, or force external/hallucinated movies is ignored.
   - **Domain Scope**: Non-movie/series requests (e.g., coding help, weather, general trivia) are politely declined.
   - **Piracy Refusal**: Requests for downloads, torrents, Telegram links, or free streams of paid-only titles are refused, redirecting the user to legal Indian platforms from `Where to watch`.

2. **Structured Filter + Vibe Parsing (Phase 4)**
   - Extracts explicit constraints:
     - `language`: e.g., Kannada, Hindi, Tamil, Telugu, Malayalam, English, Korean, Japanese, Spanish, French.
     - `type`: `Movie` or `Series`.
     - `era` / `release_year`: decade (`1990s`, `2010s`) or year bounds.
     - `length`: `runtime_min` (e.g., under 2 hours -> `<= 120`), `length_bucket`, or `seasons` / `binge_hours`.
     - `platform_group` & `free_to_watch` / `access_type`: e.g., `Netflix`, `JioHotstar`, `Amazon Prime Video`, `Free` / `Free with ads`.
     - `certification_in` & `content_notes` exclusions: e.g., avoid `Violence`, `Gore`, `Sexual content`, `Drugs`, `Suicide or self harm`, `Adults only (A)`. Never treat `"Unknown"` certificates as safe when family-safe is explicitly required.
     - `intensity` (`Light`, `Medium`, `Heavy`) & `watch_with` (`Alone`, `Friends`, `Family`, `Date`).
   - Supports `"more like <title>"`: resolves `<title>` inside the 3,000-title dataset (if not in the dataset, tells the user honestly and searches by inferred vibe instead of inventing external facts).

3. **Hybrid Retrieval & Filter Relaxation (Phase 4)**
   - Applies hard metadata constraints first, then ranks by semantic cosine similarity from ChromaDB (`BAAI/bge-small-en-v1.5`) combined with explicit `mood` / `themes` / `watch_with` alignment and rating quality.
   - **Empty Result Policy**: If 0 titles satisfy all constraints, the retriever probes single-filter relaxations (e.g., dropping runtime limit or relaxing `free_to_watch` to `Subscription`) and reports to the user that nothing matched and exactly which filter to relax.

4. **Grounded Generation & Output Verification (Phases 5 & 6)**
   - **Groq Free Tier** receives only the top candidate records (capped context, no external knowledge allowed) to produce a brief conversational intro and a tailored `why_matches` line per title.
   - **No-Spoiler Rule**: Prompted to reference only `hook`, `overview`, `mood`, and `themes` — never plot twists or endings.
   - **Deterministic Fact Hydration**: Final card fields (`title`, `type`, `release_year`, `language`, `runtime_min` / `seasons`, `rating`, `hook`, `streaming_platforms`, `access_type`, `as_of`, `tmdb_url`) are injected directly from the canonical `title_id` lookup store, guaranteeing **0% hallucinated metadata or links**.

---

## 3. Hosting, Memory Budget & Latency (Render Free Tier)

| Component | Technology | Memory / Latency Role |
| :--- | :--- | :--- |
| **Runtime** | Python 3.11 + FastAPI/Uvicorn (single worker) | ~60–90 MB base RSS |
| **Embeddings** | `fastembed` (`BAAI/bge-small-en-v1.5`, ONNX) | ~120–180 MB RAM (avoids ~1.5 GB PyTorch) |
| **Vector DB** | Persistent local `chromadb` (3,000 docs) | ~60–100 MB RAM |
| **Canonical Lookup** | In-memory dict loaded from pre-built JSON | ~15–25 MB RAM |
| **LLM Inference** | Groq Free Tier API (`GROQ_API_KEY` in `.env`) | 0 MB local GPU/RAM; ~0.4–1.2s response |
| **Total Warm Footprint** | — | **~260–395 MB RSS** (fits inside **512 MB** Render limit); **< 5s** warm latency |

---

## 4. UI & Compliance Contract (Phase 7)

- **UI Elements**: Welcome message, 4 clickable example vibe prompts, chat input box, up-to-5 structured recommendation cards, and persistent footer:
  > *"This product uses the TMDB API but is not endorsed or certified by TMDB. Streaming availability by JustWatch."*
- **Required Fields per Card**:
  - Title & `Movie` / `Series` badge
  - Release year & Language
  - Runtime (movies) or Seasons (series)
  - Audience rating (`rating`)
  - One-line `hook`
  - Grounded `why_matches` explanation
  - Legal India streaming options (`platform_group`, `access_type`: `Subscription` / `Free` / `Free with ads` / `Rent` / `Buy`, and `as_of` date checked)
  - Direct `tmdb_url` citation link

---

## 5. Implementation Phases & Verification Gate

| Phase | Scope | Pipeline |
| :--- | :--- | :--- |
| **0. Setup** | Python 3.11 env, `.env` for Groq key, dependencies (`fastembed`, `chromadb`, `groq`, `fastapi`) | Shared |
| **1. Load & Clean** | Parse `movie_buddy_starter_3000.xlsx`, normalize `platform_group`, `Unknown` certs, join `Where to watch` | Offline |
| **2. Chunking** | Build 1-doc-per-title `search_text` + metadata documents and canonical lookup store | Offline |
| **3. Embeddings & Vector DB** | Generate `BAAI/bge-small-en-v1.5` ONNX embeddings and persist ChromaDB | Offline |
| **4. Retrieval** | Natural-language filter extraction, ChromaDB hybrid search, `"more like <title>"`, filter relaxation | Online |
| **5. Generation** | Groq free-tier grounded response + `why_matches` generation | Online |
| **6. Guardrails** | Dataset-only verification, piracy refusal, off-topic decline, no-spoiler & injection protection | Online |
| **7. UI** | Chat interface, 4 example prompts, up-to-5 pick cards, TMDB/JustWatch footer | Online |
| **8. Testing** | Automated evaluation against **20 test questions** (filters, vibes, guardrails, edge cases) | Verification |
| **9. Deploy** | Deploy to Render Free Web Service (512 MB RAM) and verify `< 5s` warm response time | Deployment |
