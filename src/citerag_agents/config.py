"""Paths and environment. Importing this does not contact the network."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CITERAG_SRC = REPO_ROOT / "vendor" / "citerag" / "src"
DEFAULT_CORPUS = REPO_ROOT / "vendor" / "citerag" / "tests" / "fixtures" / "mini_kjv.jsonl"
RESULTS_DIR = REPO_ROOT / "results"

NOT_FOUND_TEXT = "Not found in the KJV text."
MAX_QUESTION_CHARS = 1000
SEARCH_K_MAX = 20
# A cited sentence is supported when at least this share of its content words
# appear in the verse, or when four content words in a row are a quote.
# Fixed before the eval was run. See README limitations.
SUPPORT_OVERLAP = 0.5
SUPPORT_QUOTE_TOKENS = 4
# Grounded mode quotes a verse only when the question shares at least this
# many content words with it. One shared word is not enough.
MIN_OVERLAP_TO_ANSWER = 2


def _load_dotenv(path: Path) -> None:
    """KEY=VALUE lines. Real environment variables win. Empty and placeholder values are skipped."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip("\"'")
        if not value or value.endswith("..."):
            continue
        os.environ.setdefault(key.strip().removeprefix("export "), value)


def ensure_citerag_on_path() -> None:
    if not (CITERAG_SRC / "citerag" / "__init__.py").is_file():
        raise RuntimeError(
            "The citerag submodule is missing at vendor/citerag. "
            "Run: git submodule update --init vendor/citerag"
        )
    entry = str(CITERAG_SRC)
    if entry not in sys.path:
        sys.path.insert(0, entry)


def corpus_path() -> Path:
    raw = os.environ.get("CITERAG_AGENTS_CORPUS", "").strip()
    path = Path(raw) if raw else DEFAULT_CORPUS
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def llm_provider() -> str:
    return os.environ.get("LLM_PROVIDER", "stub").strip().lower() or "stub"


def a2a_token() -> str:
    return os.environ.get("A2A_BEARER_TOKEN", "").strip()


def paid_calls_allowed() -> bool:
    return os.environ.get("CITERAG_AGENTS_ALLOW_PAID", "").strip() == "1"


def max_usd() -> float:
    """Hard stop for paid calls. The default is the cap Neon approved."""
    return float(os.environ.get("CITERAG_AGENTS_MAX_USD", "3.00"))


def model_name() -> str:
    """Paid model. CITERAG_AGENTS_MODEL wins, then OPENAI_MODEL, then citerag's model."""
    return (
        os.environ.get("CITERAG_AGENTS_MODEL", "").strip()
        or os.environ.get("OPENAI_MODEL", "").strip()
        or "gpt-6.2-sol"
    )


# USD per 1M tokens (input, output). gpt-6.2-sol is the pair citerag records
# in its config as the standard-tier price checked on Dec 11, 2026.
# Other models are not priced here. Set CITERAG_AGENTS_PRICE_IN and
# CITERAG_AGENTS_PRICE_OUT to override, or to price a different model.
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "gpt-6.2-sol": (2.00, 10.00),
}

FULL_CORPUS = REPO_ROOT / "data" / "kjv.jsonl"
# Assumed completion sizes for a dry run. The paid run bills the API's own counts.
# The ceiling instead uses the max_completion_tokens sent on the request.
DRY_RUN_DRAFT_COMPLETION_TOKENS = 120
DRY_RUN_JUDGE_COMPLETION_TOKENS = 16
DRAFT_MAX_COMPLETION_TOKENS = 400
JUDGE_MAX_COMPLETION_TOKENS = 32


_load_dotenv(REPO_ROOT / ".env")
ensure_citerag_on_path()
