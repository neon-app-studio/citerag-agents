import urllib.request

import pytest

from citerag_agents.budget import Budget, BudgetExceeded
from citerag_agents.evaluate import estimate_openai
from citerag_agents.fetch_kjv import CANON, EXPECTED_VERSES
from citerag_agents.knowledge import Knowledge
from citerag_agents.llm import OpenAIChat, parse_relevance


def test_default_paid_model_is_citerags(monkeypatch):
    monkeypatch.delenv("CITERAG_AGENTS_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    assert OpenAIChat().model == "gpt-6.2-sol"


def test_relevance_parser_fails_closed():
    assert parse_relevance("RELEVANT") is True
    assert parse_relevance("NOT_RELEVANT\nThe verse is about a prophecy.") is False
    assert parse_relevance("NOT_FOUND") is False
    assert parse_relevance("I think so") is False


def test_budget_stops_before_the_socket_opens(monkeypatch):
    def explode(*_args, **_kwargs):
        raise AssertionError("urlopen was called")

    monkeypatch.setattr(urllib.request, "urlopen", explode)
    monkeypatch.setenv("CITERAG_AGENTS_ALLOW_PAID", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
    monkeypatch.delenv("CITERAG_AGENTS_DRY_RUN", raising=False)
    llm = OpenAIChat(budget=Budget(cap=0.0))
    with pytest.raises(BudgetExceeded):
        llm.complete([{"role": "user", "content": "What does John 3:16 say?"}])


def test_dry_run_on_the_fixture_does_not_call_openai(monkeypatch):
    def explode(*_args, **_kwargs):
        raise AssertionError("urlopen was called")

    monkeypatch.setattr(urllib.request, "urlopen", explode)
    monkeypatch.setenv("CITERAG_AGENTS_DRY_RUN", "1")
    report = estimate_openai(Knowledge.load())
    assert report["status"] == "dry_run"
    assert report["pass_fail"] == "not_run"
    assert report["corpus_verses"] == 372
    assert report["model"] == "gpt-6.2-sol"
    assert report["estimated_cost_usd"] > 0
    assert report["ceiling_cost_usd"] >= report["estimated_cost_usd"]
    assert report["under_cap"] is True
    assert report["draft_calls"] == report["judge_calls"]
    assert report["draft_calls"] < 40


def test_canon_uses_citerag_book_codes():
    assert len(CANON) == 66
    assert EXPECTED_VERSES == 31102
    names = dict(CANON)
    assert names["JHN"] == "John"
    assert names["PSA"] == "Psalms"
    assert names["1CO"] == "1 Corinthians"
    assert names["REV"] == "Revelation"
