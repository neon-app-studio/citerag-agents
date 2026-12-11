"""Pluggable completion. The default is a deterministic quoter, not a language model.

An OpenAI adapter exists for the paid full-KJV eval. It refuses to send anything unless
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
from citerag.pipeline import SYSTEM_PROMPT

from .budget import Budget, count_message_tokens
from .config import (
    DRAFT_MAX_COMPLETION_TOKENS,
    JUDGE_MAX_COMPLETION_TOKENS,
    MIN_OVERLAP_TO_ANSWER,
    model_name,
    paid_calls_allowed,
)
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
    token_method: str = "word_count"

    def as_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "token_method": self.token_method,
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


JUDGE_SYSTEM = (
    "You decide whether the draft answers the question from the King James verses. "
    "A verse that only shares a word with the question is not enough. "
    "Reply with exactly RELEVANT or NOT_RELEVANT as the first line."
)


_FORMAT = (
    "Format the answer like this, and no other way: "
    "The LORD is my shepherd [Psalm 23:1]. "
    "Put the bracketed citation in the same sentence as the claim, before the period. "
    "If one citation covers several sentences, put a range at the end of that quote, "
    "for example [Matthew 5:14-16]. Do not put a citation on a line by itself. "
    "Do not state anything the passages do not say."
)


def build_model_messages(question: str, passages: list[dict]) -> list[dict]:
    """The prompt a paid model sees. Citation rules are citerag's, plus a fixed layout."""
    body = "\n".join(f"[{passage['label']}] {passage['text']}" for passage in passages)
    user = f"Passages:\n{body}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT + "\n" + _FORMAT}, {"role": "user", "content": user}]


def build_judge_messages(question: str, answer: str, verses: list[dict]) -> list[dict]:
    body = "\n".join(f"[{verse['label']}] {verse['text']}" for verse in verses)
    user = f"Question: {question}\n\nDraft:\n{answer}\n\nVerses as stored:\n{body}"
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_relevance(text: str) -> bool:
    """Fail closed. NOT_RELEVANT, NOT_FOUND, or an unclear reply is not relevant."""
    head = text.strip().splitlines()[0].upper() if text.strip() else ""
    if "NOT_RELEVANT" in head or head.startswith("NOT_FOUND") or head.startswith("NO"):
        return False
    if "RELEVANT" in head or head.startswith("YES"):
        return True
    return False


class OpenAIChat:
    """HTTP adapter. Disabled unless paid calls are explicitly turned on.

    authorize() runs before the socket opens. Stored cost uses the token counts
    on the API response and the price table.
    """

    provider = "openai"

    def __init__(self, model: str | None = None, budget: Budget | None = None) -> None:
        self.model = model or model_name()
        self.budget = budget if budget is not None else Budget()

    def complete(
        self,
        messages: list[dict],
        max_tokens: int = DRAFT_MAX_COMPLETION_TOKENS,
        purpose: str = "draft",
    ) -> Completion:
        if os.environ.get("CITERAG_AGENTS_DRY_RUN", "").strip() == "1":
            raise RuntimeError("Dry run: refusing to call the API.")
        if not paid_calls_allowed():
            raise RuntimeError(
                "Paid API calls are disabled. Set LLM_PROVIDER=openai and "
                "CITERAG_AGENTS_ALLOW_PAID=1 to enable this adapter. "
                "The default stub does not call the network."
            )
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("OPENAI_API_KEY is empty.")
        estimated_prompt = count_message_tokens(messages)
        self.budget.authorize(self.model, estimated_prompt, max_tokens)
        body = json.dumps(
            {"model": self.model, "messages": messages, "max_completion_tokens": max_tokens}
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
        if usage.get("prompt_tokens") is None or usage.get("completion_tokens") is None:
            prompt_tokens = estimated_prompt
            completion_tokens = count_message_tokens([{"role": "assistant", "content": text}])
            method = "tiktoken_o200k_base_estimate"
        else:
            prompt_tokens = int(usage["prompt_tokens"])
            completion_tokens = int(usage["completion_tokens"])
            method = "api"
        cost = self.budget.record(self.model, prompt_tokens, completion_tokens, purpose)
        return Completion(
            text, prompt_tokens, completion_tokens, self.provider, self.model, cost, method
        )

    def judge(self, question: str, answer: str, verses: list[dict]) -> tuple[bool, Completion]:
        messages = build_judge_messages(question, answer, verses)
        completion = self.complete(messages, max_tokens=JUDGE_MAX_COMPLETION_TOKENS, purpose="relevance")
        return parse_relevance(completion.text), completion


def load_llm() -> StubLLM | OpenAIChat:
    from .config import llm_provider

    provider = llm_provider()
    if provider == "stub":
        return StubLLM()
    if provider == "openai":
        return OpenAIChat()
    raise RuntimeError(f"Unknown LLM_PROVIDER {provider!r}. Use 'stub' or 'openai'.")
