"""Pluggable completion. The default is a deterministic quoter, not a language model.

An OpenAI adapter exists for a later run. It refuses to send anything unless
LLM_PROVIDER=openai and CITERAG_AGENTS_ALLOW_PAID=1. This repository's tests
never set that flag, and they fail if a socket is opened without it.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass

from citerag.index import tokenize

from .config import MIN_OVERLAP_TO_ANSWER, paid_calls_allowed
from .textutil import split_sentences, word_count

NOT_FOUND = "NOT_FOUND"
_PROMPT = re.compile(r"^Mode: (?P<mode>\w+)\nPassages:\n(?P<body>.*)\n\nQuestion: (?P<question>.*)\Z", re.S)
_PASSAGE = re.compile(r"^\[(?P<label>[^\]]+)\] (?P<text>.*)$")


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    provider: str
    model: str
    cost_usd: float | None

    def as_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "token_method": "word_count",
            "provider": self.provider,
            "model": self.model,
            "cost_usd": self.cost_usd,
        }


def _overlap(question: str, verse: str) -> int:
    """How many of the question's content words appear in the verse.

    Counting verse words instead would let a long verse win by repeating one
    shared word. Ties keep retrieval order because sorted() is stable.
    """
    verse_tokens = set(tokenize(verse))
    return sum(1 for token in tokenize(question) if token in verse_tokens)


def parse_prompt(messages: list[dict]) -> tuple[str, list[dict[str, str]], str]:
    user = next(message["content"] for message in messages if message["role"] == "user")
    match = _PROMPT.match(user)
    if match is None:
        raise ValueError("prompt is not in the expected Mode / Passages / Question form")
    passages = []
    for line in match.group("body").splitlines():
        if not line.strip():
            continue
        parsed = _PASSAGE.match(line)
        if parsed is None:
            raise ValueError(f"bad passage line: {line[:80]}")
        passages.append({"label": parsed.group("label"), "text": parsed.group("text")})
    return match.group("mode"), passages, match.group("question")


def _quote(passages: list[dict[str, str]]) -> str:
    """Cite every sentence, with the citation before the final period.

    A trailing "[John 3:16]" after a period is its own sentence to the splitter,
    which would then mark the verse itself as uncited.
    """
    parts: list[str] = []
    for passage in passages[:3]:
        sentences = split_sentences(passage["text"]) or [passage["text"]]
        for sentence in sentences:
            sentence = sentence.strip().rstrip(".!?")
            parts.append(f"{sentence} [{passage['label']}].")
    return " ".join(parts)


class StubLLM:
    """Quote a retrieved verse, or say NOT_FOUND. Same input always gives the same text."""

    provider = "stub"
    model = "stub-quote-v1"

    def complete(self, messages: list[dict]) -> Completion:
        prompt_tokens = word_count("\n".join(message["content"] for message in messages))
        mode, passages, question = parse_prompt(messages)
        if mode == "quote" and passages:
            text = _quote(passages)
        elif mode == "grounded" and passages:
            ranked = sorted(passages, key=lambda passage: -_overlap(question, passage["text"]))
            best = ranked[0]
            if _overlap(question, best["text"]) >= MIN_OVERLAP_TO_ANSWER:
                text = _quote([best])
            else:
                text = NOT_FOUND
        else:
            text = NOT_FOUND
        return Completion(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=word_count(text),
            provider=self.provider,
            model=self.model,
            cost_usd=0.0,
        )


class OpenAIChat:
    """HTTP adapter. Disabled unless paid calls are explicitly turned on."""

    provider = "openai"

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")

    def complete(self, messages: list[dict]) -> Completion:
        if not paid_calls_allowed():
            raise RuntimeError(
                "Paid API calls are disabled. Set LLM_PROVIDER=openai and "
                "CITERAG_AGENTS_ALLOW_PAID=1 to enable this adapter. "
                "The default stub does not call the network."
            )
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("OPENAI_API_KEY is empty.")
        body = json.dumps(
            {"model": self.model, "messages": messages, "max_completion_tokens": 600}
        ).encode()
        request = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
            payload = json.loads(response.read().decode())
        text = (payload["choices"][0]["message"]["content"] or "").strip()
        usage = payload.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or word_count(body.decode()))
        completion_tokens = int(usage.get("completion_tokens") or word_count(text))
        cost = _configured_cost(prompt_tokens, completion_tokens)
        return Completion(text, prompt_tokens, completion_tokens, self.provider, self.model, cost)


def _configured_cost(prompt_tokens: int, completion_tokens: int) -> float | None:
    raw_in = os.environ.get("CITERAG_AGENTS_PRICE_IN", "").strip()
    raw_out = os.environ.get("CITERAG_AGENTS_PRICE_OUT", "").strip()
    if not raw_in or not raw_out:
        return None
    price_in = float(raw_in)
    price_out = float(raw_out)
    return round(prompt_tokens / 1e6 * price_in + completion_tokens / 1e6 * price_out, 6)


def load_llm() -> StubLLM | OpenAIChat:
    from .config import llm_provider

    provider = llm_provider()
    if provider == "stub":
        return StubLLM()
    if provider == "openai":
        return OpenAIChat()
    raise RuntimeError(f"Unknown LLM_PROVIDER {provider!r}. Use 'stub' or 'openai'.")
