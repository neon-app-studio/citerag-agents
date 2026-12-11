"""Run one question through the researcher and the verifier on localhost."""

from __future__ import annotations

import asyncio
import json

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import new_text_message
from a2a.types.a2a_pb2 import AgentSkill, Role, SendMessageRequest, TaskState

from .a2a_server import agent_card, build_app, free_port, serve
from .agents import ResearcherExecutor, VerifierExecutor
from .config import a2a_token
from .observe import configure_logging


def researcher_card(url: str):
    return agent_card(
        "KJV Researcher",
        "Answers a question from a KJV excerpt by calling citerag over MCP, then asks the verifier over A2A.",
        url,
        [
            AgentSkill(
                id="answer-with-citations",
                name="Answer with citations",
                description="Quote KJV verses that support the answer, or refuse.",
                tags=["kjv", "rag", "citations"],
                examples=["What did God create in the beginning?"],
            )
        ],
    )


def verifier_card(url: str):
    return agent_card(
        "KJV Verifier",
        "Checks every citation in a draft by loading the verse itself over MCP. Does not trust the researcher's copy of the text.",
        url,
        [
            AgentSkill(
                id="verify-citations",
                name="Verify citations",
                description="Accept a draft only when every cited verse exists and supports its sentence.",
                tags=["kjv", "citations", "guardrails"],
                examples=['{"question": "...", "answer": "For God so loved the world. [John 3:16]"}'],
            )
        ],
    )


async def run_question(question: str) -> dict:
    configure_logging()
    token = a2a_token()
    verifier = VerifierExecutor()
    vport = free_port()
    verifier_url = f"http://127.0.0.1:{vport}"
    researcher = ResearcherExecutor(verifier_url, token=token)
    rport = free_port()
    researcher_url = f"http://127.0.0.1:{rport}"
    vapp = build_app(verifier, verifier_card(verifier_url), token)
    rapp = build_app(researcher, researcher_card(researcher_url), token)
    await verifier.start()
    await researcher.start()
    vserver = await serve(vapp, vport)
    rserver = await serve(rapp, rport)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        async with httpx.AsyncClient(timeout=30, headers=headers) as http:
            card = await A2ACardResolver(httpx_client=http, base_url=researcher_url).get_agent_card()
            client = await create_client(
                agent=card,
                client_config=ClientConfig(streaming=False, httpx_client=http),
            )
            request = SendMessageRequest(message=new_text_message(question, role=Role.ROLE_USER))
            task = None
            async for chunk in client.send_message(request):
                if chunk.HasField("task"):
                    task = chunk.task
        if task is None or not task.status.message.parts:
            raise RuntimeError("researcher returned no task message")
        body = json.loads(task.status.message.parts[0].text)
        body["researcher_task_id"] = task.id
        body["researcher_task_state"] = TaskState.Name(task.status.state)
        return body
    finally:
        await rserver.aclose()
        await vserver.aclose()
        await researcher.aclose()
        await verifier.aclose()


def main() -> None:
    import sys

    question = " ".join(sys.argv[1:]).strip() or "What did God create in the beginning?"
    body = asyncio.run(run_question(question))
    print(body.get("answer", ""))
    usage = body.get("usage") or {}
    summary = {
        "outcome": body.get("outcome"),
        "reason": body.get("reason"),
        "route": body.get("route"),
        "latency_ms": body.get("latency_ms"),
        "cost_usd": usage.get("cost_usd"),
        "provider": usage.get("provider"),
        "verifier": None if not body.get("verifier") else body["verifier"].get("outcome"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
