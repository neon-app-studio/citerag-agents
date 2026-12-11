import citerag.citations
import citerag.index

from citerag_agents import guardrails
from citerag_agents.knowledge import Knowledge
from citerag_agents.llm import Completion


class _BadLLM:
    provider = "stub"
    model = "bad"

    def complete(self, messages):
        return Completion(
            "God created great whales on the fifth day [John 3:16].",
            prompt_tokens=3,
            completion_tokens=8,
            provider="stub",
            model="bad",
            cost_usd=0.0,
        )


def test_uses_citerag_bm25_and_citation_checker():
    knowledge = Knowledge.load()
    assert isinstance(knowledge.bm25, citerag.index.BM25)
    assert guardrails.check_citations is citerag.citations.check
    report = guardrails.citation_report(
        "For God so loved the world [John 3:16].",
        knowledge.parser,
        knowledge.corpus.by_uid,
        ["JHN 3:16"],
    )
    assert report["valid"] == ["JHN 3:16"]
    assert report["all_valid"]


def test_fetch_and_missing_reference():
    knowledge = Knowledge.load()
    fetched = knowledge.fetch("John 3:16")
    assert fetched["ok"]
    assert fetched["verses"][0]["uid"] == "JHN 3:16"
    assert "loved the world" in fetched["verses"][0]["text"]
    missing = knowledge.fetch("Genesis 51:1")
    assert not missing["ok"]
    assert missing["reason"] == "not_in_corpus"


def test_beginning_quotes_genesis_and_records_zero_cost():
    result = Knowledge.load().answer("What did God create in the beginning?")
    assert result["outcome"] == "answered"
    assert result["review"]["checks"][0]["uid"] == "GEN 1:1"
    assert result["usage"]["provider"] == "stub"
    assert result["usage"]["cost_usd"] == 0.0
    assert result["usage"]["token_method"] == "word_count"
    assert result["latency_ms"] >= 0


def test_bad_draft_is_refused_even_when_the_model_emits_it():
    result = Knowledge.load(llm=_BadLLM()).answer("What does John 3:16 say?")
    assert result["outcome"] == "refused"
    assert result["reason"] == "unsupported"
    assert result["answer"] == "Not found in the KJV text."
    assert "whales" in result["withheld"]


def test_fabricated_reference_does_not_verify():
    verdict = Knowledge.load().verify_citation("Genesis 99:1", "In the beginning God created the heaven.")
    assert not verdict["exists"]
    assert not verdict["supports"]
