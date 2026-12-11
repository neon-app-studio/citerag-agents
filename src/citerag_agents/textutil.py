"""Small text helpers shared by the stub model and the citation check."""

from __future__ import annotations

import re

_WORD = re.compile(r"\w+")
_CITATION_BRACKETS = re.compile(r"\[([^\[\]]{2,80})\]")
_LOOKS_LIKE_CITATION = re.compile(r"\d+\s*:\s*\d+")


def word_count(text: str) -> int:
    """Approximate token count: regex words, not a model tokenizer."""
    return len(_WORD.findall(text))


def strip_citation_brackets(text: str) -> str:
    """Remove [John 3:16] style brackets. Leave KJV supplied words such as [was]."""

    def repl(match: re.Match[str]) -> str:
        if _LOOKS_LIKE_CITATION.search(match.group(1)):
            return " "
        return match.group(0)

    return _CITATION_BRACKETS.sub(repl, text)


def split_after_last_citation(sentence: str) -> tuple[str, str]:
    """Text after the last real citation in a sentence is not covered by it."""
    matches = [
        match
        for match in _CITATION_BRACKETS.finditer(sentence)
        if _LOOKS_LIKE_CITATION.search(match.group(1))
    ]
    if not matches:
        return sentence, ""
    cut = matches[-1].end()
    return sentence[:cut], sentence[cut:]


def split_sentences(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    parts = re.split(r"(?<=[.!?])\s+", stripped)
    return [part.strip() for part in parts if part.strip()]
