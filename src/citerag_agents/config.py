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


_load_dotenv(REPO_ROOT / ".env")
ensure_citerag_on_path()
