"""Phase 5 tests: Groq generation (openai/gpt-oss-20b, temp=0.2, max_tokens=500) and grounding."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.retrieval.generator import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    SYSTEM_PROMPT,
    MovieBuddyGenerator,
)
from src.retrieval.retriever import MovieBuddyRetriever


class _FakeCompletions:
    def __init__(self, response_payload: dict | None = None, should_fail: bool = False) -> None:
        self.response_payload = response_payload or {}
        self.should_fail = should_fail
        self.last_kwargs: dict = {}

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        if self.should_fail:
            raise RuntimeError("429 Rate Limit")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.response_payload)))]
        )


class _FakeGroqClient:
    def __init__(self, response_payload: dict | None = None, should_fail: bool = False) -> None:
        self.completions = _FakeCompletions(response_payload=response_payload, should_fail=should_fail)
        self.chat = SimpleNamespace(completions=self.completions)


@pytest.fixture(scope="module")
def retriever() -> MovieBuddyRetriever:
    return MovieBuddyRetriever()


def test_system_prompt_and_model_defaults() -> None:
    assert DEFAULT_GROQ_MODEL == "openai/gpt-oss-20b"
    assert DEFAULT_TEMPERATURE == 0.2
    assert DEFAULT_MAX_TOKENS == 500
    assert "RETRIEVED_TITLES" in SYSTEM_PROMPT
    assert "RELAXATION_SUGGESTIONS" in SYSTEM_PROMPT


def test_scenario_1_grounded_generation_and_hallucination_strip(retriever: MovieBuddyRetriever) -> None:
    ret = retriever.retrieve("Something light about friendship, Kannada or Hindi, under 2 hours, free to watch")
    first_id = ret["picks"][0]["title_id"]

    fake_client = _FakeGroqClient(
        response_payload={
            "intro": "Here are light, free-to-watch picks matching your friendship vibe.",
            "picks": [
                {"title_id": first_id, "why_matches": "Lighthearted friendship comedy streaming free with ads."},
                {"title_id": "m_9999999", "why_matches": "Hallucinated outside title."},
            ],
        }
    )
    gen = MovieBuddyGenerator(client=fake_client)
    out = gen.generate(ret)

    assert fake_client.completions.last_kwargs["model"] == "openai/gpt-oss-20b"
    assert fake_client.completions.last_kwargs["temperature"] == 0.2
    assert fake_client.completions.last_kwargs["max_tokens"] == 500
    assert out["used_llm"] is True
    assert len(out["picks"]) == len(ret["picks"])
    assert all(p["title_id"] != "m_9999999" for p in out["picks"])
    assert out["picks"][0]["why_matches"] == "Lighthearted friendship comedy streaming free with ads."


def test_scenario_2_empty_match_returns_zero_picks(retriever: MovieBuddyRetriever) -> None:
    ret = retriever.retrieve("Kannada comedy movie under 30 minutes free to watch")
    gen = MovieBuddyGenerator(api_key="your_groq_api_key_here")
    out = gen.generate(ret)
    assert out["picks"] == []
    assert out["used_llm"] is False
    assert len(out["relaxation_suggestions"]) >= 1


def test_scenario_3_groq_error_falls_back_gracefully(retriever: MovieBuddyRetriever) -> None:
    ret = retriever.retrieve("Something light about friendship, Kannada or Hindi, under 2 hours, free to watch")
    fake_client = _FakeGroqClient(should_fail=True)
    gen = MovieBuddyGenerator(client=fake_client)
    out = gen.generate(ret)
    assert out["used_llm"] is False
    assert len(out["picks"]) == len(ret["picks"])
    assert all(p["why_matches"] for p in out["picks"])
