"""Citation layouts a model actually writes. The fixture verses are the real KJV lines."""

from citerag_agents.knowledge import Knowledge

PSALM = (
    '"A Psalm of David. The LORD is my shepherd; I shall not want."\n'
    "[Psalm 23:1]"
)
MATTHEW = (
    '"Ye are the light of the world. A city that is set on an hill cannot be hid." '
    "[Matthew 5:14]\n"
    '"Let your light so shine before men, that they may see your good works, '
    'and glorify your Father which is in heaven." [Matthew 5:16]'
)
RANGE = (
    "Ye are the light of the world. A city that is set on an hill cannot be hid. "
    "Let your light so shine before men, that they may see your good works, "
    "and glorify your Father which is in heaven. [Matthew 5:14-16]"
)
AND_FORM = (
    "Ye are the light of the world. A city that is set on an hill cannot be hid. "
    "[Matthew 5:14 and 5:16] "
    "Let your light so shine before men, that they may see your good works, "
    "and glorify your Father which is in heaven."
)


def test_psalm_quote_with_citation_on_the_next_line_is_cited():
    knowledge = Knowledge.load()
    review = knowledge.verify_answer(PSALM, context_uids=["PSA 23:1"])
    assert "uncited_sentence" not in review["problems"]
    assert any(check["uid"] == "PSA 23:1" and check["supports"] for check in review["checks"])
    assert review["ok"]


def test_matthew_multiline_quotes_are_cited():
    knowledge = Knowledge.load()
    review = knowledge.verify_answer(MATTHEW, context_uids=["MAT 5:14", "MAT 5:16"])
    assert "uncited_sentence" not in review["problems"]
    cited = {check["uid"] for check in review["checks"] if check["supports"]}
    assert {"MAT 5:14", "MAT 5:16"} <= cited
    assert review["ok"]


def test_range_at_the_end_of_a_multi_sentence_quote_is_cited():
    knowledge = Knowledge.load()
    review = knowledge.verify_answer(RANGE, context_uids=["MAT 5:14", "MAT 5:15", "MAT 5:16"])
    assert "uncited_sentence" not in review["problems"]
    assert {check["uid"] for check in review["checks"]} >= {"MAT 5:14", "MAT 5:16"}


def test_and_between_verse_numbers_counts_as_two_citations():
    listed = Knowledge.load().list_citations(AND_FORM)
    assert {"MAT 5:14", "MAT 5:16"} <= {item["uid"] for item in listed["citations"]}


def test_a_claim_after_the_last_citation_is_still_uncited():
    text = '"The LORD is my shepherd; I shall not want." [Psalm 23:1] The capital of France is Paris.'
    listed = Knowledge.load().list_citations(text)
    assert any("Paris" in sentence for sentence in listed["uncited_sentences"])
    assert any(item["uid"] == "PSA 23:1" for item in listed["citations"])


def test_parenthetical_citation_is_accepted():
    text = "The LORD is my shepherd; I shall not want. (Psalm 23:1)"
    review = Knowledge.load().verify_answer(text, context_uids=["PSA 23:1"])
    assert "uncited_sentence" not in review["problems"]
    assert any(check["uid"] == "PSA 23:1" for check in review["checks"])
