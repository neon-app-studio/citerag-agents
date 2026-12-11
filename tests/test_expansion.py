"""Paraphrase retrieval uses a general synonym map, not question ids."""

import pytest

from citerag_agents.config import FULL_CORPUS
from citerag_agents.knowledge import Knowledge
from citerag_agents.synonyms import expansion_terms


def _rank(knowledge: Knowledge, question: str, uid: str, k: int = 8) -> int | None:
    found = [passage["uid"] for passage in knowledge.search(question, k)["passages"]]
    return found.index(uid) + 1 if uid in found else None


def test_expansion_is_token_based():
    assert "careful" in expansion_terms("How should I deal with anxiety?")
    assert "suffereth" in expansion_terms("Is love patient?")
    assert expansion_terms("What did God create in the beginning?") == []


def test_fixture_retrieves_the_paraphrase_gold_in_the_top_8():
    knowledge = Knowledge.load()
    assert _rank(knowledge, "How should I deal with anxiety?", "PHP 4:6") is not None
    assert _rank(knowledge, "Is love patient?", "1CO 13:4") is not None
    # A direct quote is not pushed off rank 1 by the map.
    assert _rank(knowledge, "Be careful for nothing.", "PHP 4:6") == 1
    assert _rank(knowledge, "Quote Psalm 23:1.", "PSA 23:1") == 1


@pytest.mark.skipif(not FULL_CORPUS.is_file(), reason="full KJV is downloaded locally and is not in git")
def test_full_kjv_retrieves_the_paraphrase_gold_in_the_top_8():
    knowledge = Knowledge.load(FULL_CORPUS)
    assert _rank(knowledge, "How should I deal with anxiety?", "PHP 4:6") is not None
    assert _rank(knowledge, "Is love patient?", "1CO 13:4") is not None
