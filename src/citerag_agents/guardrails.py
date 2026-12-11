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
from .textutil import split_after_last_citation, split_sentences, strip_citation_brackets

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


_PAREN_CITATION = re.compile(r"\(([^()\n]{0,80}\d+\s*:\s*\d+[^()\n]{0,40})\)")
_AND_IN_CITATION = re.compile(
    r"\[([^\[\]]*?)\s+(\d+)\s*:\s*(\d+)\s+and\s+(?:(\d+)\s*:\s*)?(\d+)([^\[\]]*?)\]",
    re.IGNORECASE,
)


def _expand_and_citations(text: str) -> str:
    """[Matthew 5:14 and 5:16] -> [Matthew 5:14; Matthew 5:16]. Ranges like 5:14-16 stay."""

    def repl(match: re.Match[str]) -> str:
        book, chapter, verse, chapter2, verse2, tail = match.groups()
        chapter2 = chapter2 or chapter
        return f"[{book} {chapter}:{verse}; {book} {chapter2}:{verse2}{tail}]"

    return _AND_IN_CITATION.sub(repl, text)


def _citation_only(line: str) -> bool:
    return not tokenize(strip_citation_brackets(line))


def normalize_answer(text: str) -> str:
    """Make legitimate citation layouts visible to the bracket parser.

    Parenthetical citations become brackets. A citation sitting on its own line
    is joined to the line above. 'and' between two verse numbers inside a
    citation becomes a second citation. Quotation marks are left in place.
    """
    text = _PAREN_CITATION.sub(lambda match: "[" + match.group(1).strip() + "]", text)
    text = _expand_and_citations(text)
    paragraphs = re.split(r"\n\s*\n", text.strip())
    normalized = []
    for paragraph in paragraphs:
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        merged: list[str] = []
        for line in lines:
            if merged and _citation_only(line):
                merged[-1] = f"{merged[-1].rstrip()} {line}"
            else:
                merged.append(line)
        normalized.append(" ".join(merged))
    return "\n\n".join(normalized)


def _emit(citations: list[dict], unparsed: list[str], parser: RefParser, claim: str, found) -> None:
    for item in found:
        if not item.parsed:
            unparsed.append(item.raw)
            continue
        for ref in item.refs:
            for uid in ref.uids():
                citations.append(
                    {
                        "uid": uid,
                        "reference": ref.label(parser.books) if ref.v_end in (None, ref.v_start) else uid,
                        "raw": item.raw,
                        "claim": claim,
                        "sentence": claim,
                    }
                )


def list_citations(answer: str, parser: RefParser) -> dict:
    """Split an answer into cited claims. Does not decide whether a verse supports them.

    A citation covers the sentence it sits in and any sentences back to the
    previous citation. That is a quote of several sentences with the citation
    at the end. Text that still follows the last citation, and has content
    words, is an uncited claim.
    """
    citations: list[dict] = []
    uncited: list[str] = []
    unparsed: list[str] = []
    for paragraph in re.split(r"\n\s*\n", normalize_answer(answer)):
        sentences = split_sentences(paragraph)
        index = 0
        while index < len(sentences):
            cursor = index
            found = []
            while cursor < len(sentences):
                found = extract_citations(sentences[cursor], parser)
                if found:
                    break
                cursor += 1
            if cursor == len(sentences):
                for sentence in sentences[index:]:
                    if tokenize(strip_citation_brackets(sentence)):
                        uncited.append(sentence)
                break
            head, tail = split_after_last_citation(sentences[cursor])
            parts = [strip_citation_brackets(sentences[pos]).strip() for pos in range(index, cursor)]
            parts.append(strip_citation_brackets(head).strip())
            claim = re.sub(r"\s+", " ", " ".join(part for part in parts if part)).strip(" \"'“”")
            _emit(citations, unparsed, parser, claim, found)
            tail = tail.strip()
            if tokenize(strip_citation_brackets(tail)):
                uncited.append(tail)
            index = cursor + 1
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
