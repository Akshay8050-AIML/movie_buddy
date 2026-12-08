"""FastAPI web service connecting UI/index.html to Phases 4, 5, and 6."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.guardrails.guardrails import check_input, verify_output
from src.retrieval.generator import MovieBuddyGenerator
from src.retrieval.retriever import MovieBuddyRetriever

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent.parent
UI_INDEX_PATH = ROOT / "UI" / "index.html"

_state: dict[str, Any] = {}


def get_retriever() -> MovieBuddyRetriever:
    """Lazy-load FastEmbed, committed data/chroma, and titles_store on first request."""
    if "retriever" not in _state:
        _state["retriever"] = MovieBuddyRetriever()
    return _state["retriever"]


def get_generator() -> MovieBuddyGenerator:
    if "generator" not in _state:
        _state["generator"] = MovieBuddyGenerator()
    return _state["generator"]


app = FastAPI(
    title="Movie Buddy",
    description="Vibe-based movie and series recommender for India (3,000-title dataset).",
    version="1.0.0",
)


class ChatRequest(BaseModel):
    message: str = ""


@app.get("/health")
def health() -> dict[str, str]:
    """Return service readiness without exposing secrets."""
    return {
        "status": "ok",
        "service": "movie-buddy",
        "embedding_model": os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
    }


@app.get("/")
def serve_ui() -> FileResponse:
    """Serve UI/index.html."""
    return FileResponse(UI_INDEX_PATH, media_type="text/html; charset=utf-8")


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    """End-to-end pipeline: Phase 6 input guardrail -> Phase 4 retrieval -> Phase 5 Groq -> Phase 6 output guardrail."""
    guard = check_input(req.message)
    if not guard["allowed"]:
        return {
            "allowed": False,
            "reason": guard["reason"],
            "intro": guard["message"],
            "picks": [],
            "relaxation_suggestions": [],
        }

    retriever = get_retriever()
    generator = get_generator()
    max_picks = int(os.getenv("MAX_PICKS", "5"))

    retrieval_res = retriever.retrieve(guard["sanitized_query"], limit=max_picks)
    gen_res = generator.generate(retrieval_res)
    verified = verify_output(gen_res, retriever.titles_by_id, max_picks=max_picks)

    return {
        "allowed": True,
        "reason": "ok",
        "intro": verified["intro"],
        "picks": verified["picks"],
        "relaxation_suggestions": verified.get("relaxation_suggestions", []),
        "elapsed_ms": retrieval_res.get("elapsed_ms"),
    }
