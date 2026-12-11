"""Price paid calls and stop before a call that would cross the cap.

Estimates use tiktoken. The paid run replaces that estimate with the token
counts on the API response, then adds the table price. A call is not started
if spent + the worst case for that call (its max completion tokens) would
pass CITERAG_AGENTS_MAX_USD.
"""

from __future__ import annotations

import os

from .config import MODEL_PRICES, max_usd


class BudgetExceeded(RuntimeError):
    def __init__(self, spent: float, projected: float, cap: float) -> None:
        self.spent = spent
        self.projected = projected
        self.cap = cap
        super().__init__(
            f"Stopped before an API call that would put spend at ${projected:.4f}, "
            f"over the ${cap:.2f} cap. Spent so far ${spent:.4f}. No further calls will be made."
        )


class Budget:
    def __init__(self, cap: float | None = None) -> None:
        self.cap = max_usd() if cap is None else cap
        self.spent = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls: list[dict] = []

    def price(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        pin, pout = price_per_million(model)
        return round(prompt_tokens / 1e6 * pin + completion_tokens / 1e6 * pout, 6)

    def authorize(self, model: str, prompt_tokens: int, max_completion_tokens: int) -> float:
        """Return the worst-case cost, or raise before any socket is opened."""
        projected = round(self.spent + self.price(model, prompt_tokens, max_completion_tokens), 6)
        if projected > self.cap + 1e-9:
            raise BudgetExceeded(self.spent, projected, self.cap)
        return projected

    def record(self, model: str, prompt_tokens: int, completion_tokens: int, purpose: str) -> float:
        cost = self.price(model, prompt_tokens, completion_tokens)
        self.spent = round(self.spent + cost, 6)
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.calls.append(
            {
                "purpose": purpose,
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost_usd": cost,
                "spent_usd": self.spent,
            }
        )
        return cost

    def as_dict(self) -> dict:
        return {
            "cap_usd": self.cap,
            "spent_usd": self.spent,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "calls": len(self.calls),
        }


def price_per_million(model: str) -> tuple[float, float]:
    """Env overrides win. Otherwise only models in MODEL_PRICES are allowed."""
    raw_in = os.environ.get("CITERAG_AGENTS_PRICE_IN", "").strip()
    raw_out = os.environ.get("CITERAG_AGENTS_PRICE_OUT", "").strip()
    if raw_in and raw_out:
        return float(raw_in), float(raw_out)
    if model not in MODEL_PRICES:
        known = ", ".join(sorted(MODEL_PRICES))
        raise RuntimeError(
            f"No price for model {model!r}. Known models: {known}. "
            "Set CITERAG_AGENTS_PRICE_IN and CITERAG_AGENTS_PRICE_OUT (USD per 1M tokens) "
            "to price a different model. This process will not guess."
        )
    return MODEL_PRICES[model]


def count_tokens(text: str) -> int:
    """Offline estimate. gpt-6.2-sol is not in tiktoken's model list, so this is o200k_base."""
    import tiktoken

    encoding = tiktoken.get_encoding("o200k_base")
    return len(encoding.encode(text))


def count_message_tokens(messages: list[dict]) -> int:
    """Chat-markup estimate: 4 tokens of overhead per message, plus 2 for the reply prime."""
    total = 2
    for message in messages:
        total += 4 + count_tokens(message.get("content") or "")
    return total
