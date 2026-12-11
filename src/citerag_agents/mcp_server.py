"""MCP server over stdio. Tools call the knowledge service; stdout is the protocol."""

from __future__ import annotations

import logging
import sys

from mcp.server.mcpserver import MCPServer

from . import __version__
from .knowledge import get_service
from .observe import configure_logging

INSTRUCTIONS = (
    "Tools for a King James Version excerpt loaded through citerag. "
    "search_passages finds verses, fetch_verse loads one reference, "
    "answer_with_citations quotes a verse or refuses, "
    "verify_citation checks that a claim is supported by that verse. "
    "Answers are refused when a citation is missing or does not support the claim."
)


def build_server() -> MCPServer:
    server = MCPServer(
        "citerag",
        version=__version__,
        instructions=INSTRUCTIONS,
        log_level="WARNING",
    )

    @server.tool(description="Search the KJV excerpt. Exact references such as John 3:16 are fetched directly; other questions use BM25.")
    def search_passages(query: str, k: int = 5) -> dict:
        return get_service().search(query, k)

    @server.tool(description="Load a verse or a short range by reference, for example 'John 3:16' or 'Proverbs 3:5-6'.")
    def fetch_verse(reference: str) -> dict:
        return get_service().fetch(reference)

    @server.tool(description="Answer a question by quoting retrieved verses with citations, or refuse.")
    def answer_with_citations(question: str) -> dict:
        return get_service().answer(question)

    @server.tool(description="Check one citation: the verse must exist and lexically support the claim. The verse text is loaded from the corpus, not from the caller.")
    def verify_citation(reference: str, claim: str) -> dict:
        return get_service().verify_citation(reference, claim)

    @server.tool(description="List citations and uncited sentences in an answer. Does not judge whether the verses support the claims.")
    def list_citations(answer: str) -> dict:
        return get_service().list_citations(answer)

    @server.tool(description="Verifier check for a paid model: do the cited verses, as stored, answer the question? Skipped when the provider is the offline stub.")
    def judge_relevance(question: str, answer: str) -> dict:
        return get_service().judge_relevance(question, answer)

    return server


def main() -> None:
    # The MCP stdio transport owns stdout. Keep logs on stderr.
    configure_logging()
    root = logging.getLogger()
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.WARNING)
    root.addHandler(handler)
    root.setLevel(logging.WARNING)
    build_server().run("stdio")


if __name__ == "__main__":
    main()
