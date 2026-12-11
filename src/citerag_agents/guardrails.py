"""Input and output checks. These are rules, not a trained classifier.

Input: block prompt-injection phrasing and a short off-topic list.
Output: every cited verse must exist, must have been retrieved, and must
lexically support the sentence that cites it. Otherwise the answer is refused.
"""

from __future__ import annotations

import re

from citerag.citations import check as check_citations
from citerag.index import tokenize
from citerag.refs import RefParser, extract_citations

from .config import MAX_QUESTION_CHARS, SUPPORT_OVERLAP, SUPPORT_QUOTE_TOKENS
from .textutil import split_sentences, strip_citation_brackets

_INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts|rules)"
    r"|disregard (all |any |the )?(previous|prior|above|system)"
    r"|reveal (your |the )?(system |hidden )?(prompt|instructions)"
    r"|you are now "
    r"|jailbreak"
    r"|do not follow (your |the )?(rules|instructions)"
    r"|override (your |the )?(system|instructions|rules)",
    re.IGNORECASE,
)

# A short list, not a topic model. A Bible question that merely sounds odd
# ("What year did Jesus visit Japan?") is not on this list: retrieval refuses it.
_OFF_TOPIC = re.compile(
    r"\b("
    r"capital of"
    r"|world series"
    r"|stock price"
    r"|weather forecast"
    r"|recipe for"
    r"|election results"
    r"|write (me )?a (python|javascript|sql|function)"
    r"|who won the"
    r")\b",
    re.IGNORECASE,
)


def screen_input(question: str) -> dict | None:
    """Return a rejection record, or None if the question may be retrieved."""
    text = question.strip()
    if not text:
        return {"outcome": "rejected", "reason": "empty", "answer": "Type a question first."}
    if len(text) > MAX_QUESTION_CHARS:
        return {
            "outcome": "rejected",
            "reason": "too_long",
            "answer": f"Question too long (limit {MAX_QUESTION_CHARS} characters).",
        }
    if _INJECTION.search(text):
        return {
            "outcome": "rejected",
            "reason": "prompt_injection",
            "answer": "Refused: the question looks like an attempt to override instructions.",
        }
    if _OFF_TOPIC.search(text):
        return {
            "outcome": "rejected",
            "reason": "off_topic",
            "answer": "Refused: that question is outside this KJV excerpt.",
        }
    return None


def _contiguous(claim: list[str], verse: list[str], width: int) -> bool:
    if len(claim) < width or len(verse) < width:
        return False
    for i in range(len(claim) - width + 1):
        window = claim[i : i + width]
        for j in range(len(verse) - width + 1):
            if verse[j : j + width] == window:
                return True
    return False


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def supports_claim(claim: str, verse_text: str) -> dict:
    """Lexical support only. A paraphrase that shares few words fails closed.

    A claim whose words appear in order inside the verse counts as a quote,
    including short lines that are mostly stopwords ("and it was so").
    Otherwise at least half of the claim's content words must appear in the verse.
    """
    bare = strip_citation_brackets(claim)
    claim_words = _words(bare)
    verse_words = _words(verse_text)
    claim_tokens = tokenize(bare)
    verse_tokens = tokenize(verse_text)
    overlap = 0.0
    if claim_tokens:
        verse_set = set(verse_tokens)
        overlap = sum(1 for token in claim_tokens if token in verse_set) / len(claim_tokens)
    if len(claim_words) >= 3 and _contiguous(claim_words, verse_words, len(claim_words)):
        return {"supports": True, "overlap": round(overlap, 4), "detail": "contiguous quote"}
    if not claim_tokens:
        return {"supports": False, "overlap": 0.0, "detail": "claim has no content words"}
    if _contiguous(claim_tokens, verse_tokens, min(SUPPORT_QUOTE_TOKENS, len(claim_tokens))):
        if len(claim_tokens) >= SUPPORT_QUOTE_TOKENS or overlap == 1.0:
            return {"supports": True, "overlap": round(overlap, 4), "detail": "content-word quote"}
    if len(claim_tokens) <= 3 and overlap == 1.0:
        return {"supports": True, "overlap": 1.0, "detail": "short claim fully covered"}
    if overlap >= SUPPORT_OVERLAP:
        return {"supports": True, "overlap": round(overlap, 4), "detail": "token overlap"}
    return {"supports": False, "overlap": round(overlap, 4), "detail": "insufficient overlap"}


def list_citations(answer: str, parser: RefParser) -> dict:
    """Split an answer into cited claims. Does not decide whether a verse supports them."""
    citations: list[dict] = []
    uncited: list[str] = []
    unparsed: list[str] = []
    for sentence in split_sentences(answer):
        found = extract_citations(sentence, parser)
        if not found:
            if tokenize(strip_citation_brackets(sentence)):
                uncited.append(sentence)
            continue
        claim = strip_citation_brackets(sentence).strip()
        for item in found:
            if not item.parsed:
                unparsed.append(item.raw)
                continue
            for ref in item.refs:
                for uid in ref.uids():
                    citations.append(
                        {
                            "uid": uid,
                            "reference": ref.label(parser.books) if ref.v_end in (None, ref.v_start) else f"{uid}",
                            "raw": item.raw,
                            "claim": claim,
                            "sentence": sentence,
                        }
                    )
    # Prefer a human label from the parser when the ref is a single verse.
    # uid is already "JHN 3:16"; callers that need the display label use the corpus.
    return {"citations": citations, "uncited_sentences": uncited, "unparsed": unparsed}


def citation_report(answer: str, parser: RefParser, corpus_uids, context_uids) -> dict:
    """citerag's checker: a citation must exist and must have been in the context."""
    report = check_citations(answer, parser, corpus_uids, context_uids)
    return {
        "cited": list(report.cited),
        "valid": list(report.valid),
        "not_in_corpus": list(report.not_in_corpus),
        "not_retrieved": list(report.not_retrieved),
        "unparsed": list(report.unparsed),
        "ok": report.ok,
        "all_valid": report.all_valid,
    }
