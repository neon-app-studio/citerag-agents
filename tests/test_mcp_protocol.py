import pytest

from citerag_agents.agents import McpSession

pytestmark = pytest.mark.asyncio


async def test_stdio_client_discovers_and_calls_tools():
    session = McpSession()
    await session.start()
    try:
        names = set(await session.list_tools())
        assert {"search_passages", "fetch_verse", "answer_with_citations", "verify_citation", "list_citations"} <= names
        search = await session.call("search_passages", {"query": "John 3:16", "k": 3})
        assert search["passages"][0]["uid"] == "JHN 3:16"
        fetched = await session.call("fetch_verse", {"reference": "John 3:16"})
        assert "loved the world" in fetched["verses"][0]["text"]
        bad = await session.call(
            "verify_citation",
            {"reference": "John 3:16", "claim": "God created great whales on the fifth day."},
        )
        assert bad["exists"] is True
        assert bad["supports"] is False
        good = await session.call(
            "verify_citation",
            {"reference": "Genesis 1:1", "claim": "In the beginning God created the heaven and the earth."},
        )
        assert good["supports"] is True
        missing = await session.call("fetch_verse", {"reference": "Genesis 51:1"})
        assert missing["ok"] is False
        answer = await session.call("answer_with_citations", {"question": "What does John 3:16 say?"})
        assert answer["outcome"] == "answered"
        assert answer["usage"]["cost_usd"] == 0.0
        assert any(check["uid"] == "JHN 3:16" for check in answer["review"]["checks"])
    finally:
        await session.aclose()
