"""Call one MCP tool over stdio and print the JSON result. For the README, not for tests."""

from __future__ import annotations

import asyncio
import json
import sys

from .agents import McpSession
from .observe import configure_logging


async def _main(name: str, arguments: dict) -> dict:
    session = McpSession()
    try:
        return await session.call(name, arguments)
    finally:
        await session.aclose()


def main() -> None:
    configure_logging()
    if len(sys.argv) < 3:
        print(
            "usage: python -m citerag_agents.mcp_call <tool> '<json arguments>'\n"
            "tools: search_passages, fetch_verse, answer_with_citations, verify_citation, list_citations",
            file=sys.stderr,
        )
        raise SystemExit(2)
    name = sys.argv[1]
    arguments = json.loads(sys.argv[2])
    print(json.dumps(asyncio.run(_main(name, arguments)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
