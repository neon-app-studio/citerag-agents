"""Researcher and Verifier, two A2A agents.

The researcher retrieves by calling the citerag MCP server over stdio.
The verifier checks every citation by calling that same server over its own
stdio session. They pass the draft answer over A2A HTTP JSON-RPC, not by
calling each other as Python functions.
"""

from __future__ import annotations

import json
import sys
from contextlib import AsyncExitStack

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import new_text_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events.event_queue_v2 import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types.a2a_pb2 import Role, SendMessageRequest, TaskState
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from .a2a_server import open_task
from .config import REPO_ROOT, a2a_token, corpus_path
from .observe import Timer, log_event, new_request_id


def _payload(message: str) -> dict:
    text = message.strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return {"text": text}
        if isinstance(data, dict):
            return data
    return {"text": text}


def _tool_result(result) -> dict:
    if getattr(result, "is_error", False):
        detail = ""
        content = getattr(result, "content", None) or []
        if content and hasattr(content[0], "text"):
            detail = content[0].text
        raise RuntimeError(detail or "MCP tool returned an error")
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    content = getattr(result, "content", None) or []
    if content and hasattr(content[0], "text"):
        return json.loads(content[0].text)
    raise RuntimeError("MCP tool returned no content")


class McpSession:
    """One long-lived stdio session with the citerag MCP server."""

    def __init__(self) -> None:
        self._stack: AsyncExitStack | None = None
        self._client: Client | None = None

    async def _ensure(self) -> Client:
        if self._client is None:
            self._stack = AsyncExitStack()
            params = StdioServerParameters(
                command=sys.executable,
                args=["-m", "citerag_agents.mcp_server"],
                cwd=str(REPO_ROOT),
                env={
                    "PYTHONPATH": str(REPO_ROOT / "src"),
                    "LLM_PROVIDER": "stub",
                    "CITERAG_AGENTS_ALLOW_PAID": "",
                    "CITERAG_AGENTS_CORPUS": str(corpus_path()),
                },
            )
            self._client = await self._stack.enter_async_context(Client(params))
        return self._client

    async def start(self) -> None:
        """Open the session on the caller's task.

        anyio cancel scopes must be exited from the task that entered them.
        Agent execute() runs on a different task, so tests and the demo call
        start() and aclose() themselves.
        """
        await self._ensure()

    async def list_tools(self) -> list[str]:
        client = await self._ensure()
        listed = await client.list_tools()
        return [tool.name for tool in listed.tools]

    async def call(self, name: str, arguments: dict) -> dict:
        client = await self._ensure()
        return _tool_result(await client.call_tool(name, arguments))

    async def aclose(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
            self._client = None


async def _finish(updater: TaskUpdater, state: str, body: dict) -> None:
    message = updater.new_agent_message(
        [new_text_part(json.dumps(body), media_type="application/json")]
    )
    if state == "completed":
        await updater.complete(message=message)
    elif state == "rejected":
        await updater.reject(message=message)
    elif state == "failed":
        await updater.failed(message=message)
    else:
        raise ValueError(state)


class VerifierExecutor(AgentExecutor):
    """Independently checks each citation in the draft it is given."""

    def __init__(self) -> None:
        self.mcp = McpSession()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        timer = Timer()
        request_id = new_request_id()
        updater = await open_task(context, event_queue)
        incoming = _payload(context.get_user_input())
        answer = incoming.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            body = {
                "ok": False,
                "outcome": "rejected",
                "reason": "missing_answer",
                "request_id": request_id,
                "checks": [],
            }
            await _finish(updater, "rejected", body)
            return
        try:
            listed = await self.mcp.call("list_citations", {"answer": answer})
            checks = []
            for item in listed.get("citations", []):
                verdict = await self.mcp.call(
                    "verify_citation",
                    {"reference": item["reference"], "claim": item["claim"]},
                )
                checks.append(
                    {
                        "reference": item["reference"],
                        "uid": item.get("uid"),
                        "claim": item.get("claim"),
                        "exists": verdict.get("exists"),
                        "supports": verdict.get("supports"),
                        "reason": verdict.get("reason"),
                    }
                )
            problems = []
            if listed.get("unparsed"):
                problems.append("unparsed_citation")
            if listed.get("uncited_sentences"):
                problems.append("uncited_sentence")
            if any(not item["exists"] for item in checks):
                problems.append("not_in_corpus")
            if any(item["exists"] and not item["supports"] for item in checks):
                problems.append("unsupported")
            if not checks:
                problems.append("no_citation")
            structural = [problem for problem in problems if problem != "unsupported"]
            judged = await self.mcp.call(
                "judge_relevance",
                {"question": incoming.get("question") or "", "answer": answer},
            )
            # The stub skips this and the lexical check stands. A paid judge can
            # reject a real verse that does not answer the question.
            if judged.get("reason") == "skipped":
                ok = not problems
            else:
                ok = not structural and judged.get("relevant") is True
                if not judged.get("relevant"):
                    problems.append("not_relevant")
            body = {
                "ok": ok,
                "outcome": "verified" if ok else "rejected",
                "reason": "verified" if ok else problems[0],
                "problems": problems,
                "checks": checks,
                "uncited_sentences": listed.get("uncited_sentences", []),
                "request_id": request_id,
                "question": incoming.get("question"),
                "latency_ms": timer.ms(),
            }
            log_event(
                "verifier",
                request_id=request_id,
                component="verifier",
                outcome=body["outcome"],
                reason=body["reason"],
                latency_ms=body["latency_ms"],
                citations=len(checks),
                cost_usd=0.0,
                provider="stub",
            )
            await _finish(updater, "completed" if ok else "rejected", body)
        except Exception as exc:  # a down MCP server is a failed task, not a pass
            log_event("verifier", request_id=request_id, component="verifier", outcome="failed", reason=str(exc))
            await _finish(
                updater,
                "failed",
                {"ok": False, "outcome": "failed", "reason": "verifier_error", "detail": str(exc), "request_id": request_id},
            )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        if context.task_id and context.context_id:
            updater = TaskUpdater(event_queue, context.task_id, context.context_id)
            await updater.cancel()

    async def start(self) -> None:
        await self.mcp.start()

    async def aclose(self) -> None:
        await self.mcp.aclose()


class ResearcherExecutor(AgentExecutor):
    """Answers a question via MCP, then asks the verifier over A2A before shipping it."""

    def __init__(self, verifier_url: str, token: str | None = None) -> None:
        self.verifier_url = verifier_url.rstrip("/")
        self.token = a2a_token() if token is None else token
        self.mcp = McpSession()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        timer = Timer()
        request_id = new_request_id()
        updater = await open_task(context, event_queue)
        question = context.get_user_input().strip()
        try:
            draft = await self.mcp.call("answer_with_citations", {"question": question})
        except Exception as exc:
            await _finish(
                updater,
                "failed",
                {"ok": False, "outcome": "failed", "reason": "mcp_error", "detail": str(exc), "request_id": request_id, "question": question},
            )
            return

        outcome = draft.get("outcome")
        if outcome == "rejected":
            body = self._body(request_id, question, draft, verifier=None, timer=timer)
            await _finish(updater, "rejected", body)
            return
        if outcome != "answered":
            body = self._body(request_id, question, draft, verifier=None, timer=timer)
            await _finish(updater, "completed", body)
            return

        try:
            verdict = await self._ask_verifier(question, draft["answer"])
        except Exception as exc:
            body = {
                "ok": False,
                "outcome": "failed",
                "reason": "verifier_unavailable",
                "answer": "Refused: the citation check did not complete.",
                "withheld": draft.get("answer"),
                "question": question,
                "request_id": request_id,
                "usage": draft.get("usage"),
                "latency_ms": timer.ms(),
                "detail": str(exc),
            }
            log_event(
                "researcher",
                request_id=request_id,
                component="researcher",
                outcome="failed",
                reason="verifier_unavailable",
                latency_ms=body["latency_ms"],
                cost_usd=(draft.get("usage") or {}).get("cost_usd", 0.0),
                provider=(draft.get("usage") or {}).get("provider", "stub"),
            )
            await _finish(updater, "failed", body)
            return

        if not verdict.get("ok"):
            body = {
                "ok": False,
                "outcome": "refused",
                "reason": "verifier_rejected",
                "answer": "Not found in the KJV text.",
                "withheld": draft.get("answer"),
                "verifier": verdict,
                "question": question,
                "request_id": request_id,
                "usage": draft.get("usage"),
                "route": draft.get("route"),
                "latency_ms": timer.ms(),
            }
            await _finish(updater, "completed", body)
            return

        body = self._body(request_id, question, draft, verifier=verdict, timer=timer)
        body["ok"] = True
        await _finish(updater, "completed", body)

    def _body(self, request_id, question, draft, verifier, timer) -> dict:
        usage = draft.get("usage") or {}
        latency_ms = timer.ms()
        body = {
            "ok": draft.get("outcome") == "answered" and (verifier is None or verifier.get("ok")),
            "outcome": draft.get("outcome"),
            "reason": draft.get("reason"),
            "answer": draft.get("answer"),
            "question": question,
            "request_id": request_id,
            "route": draft.get("route"),
            "usage": usage,
            "passages": draft.get("passages") or [],
            "verifier": verifier,
            "latency_ms": latency_ms,
        }
        log_event(
            "researcher",
            request_id=request_id,
            component="researcher",
            outcome=body["outcome"],
            reason=body["reason"],
            route=body["route"],
            latency_ms=latency_ms,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            token_method=usage.get("token_method"),
            cost_usd=usage.get("cost_usd"),
            provider=usage.get("provider"),
            verified=bool(verifier and verifier.get("ok")),
        )
        return body

    async def _ask_verifier(self, question: str, answer: str) -> dict:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        async with httpx.AsyncClient(timeout=20, headers=headers) as http:
            card = await A2ACardResolver(httpx_client=http, base_url=self.verifier_url).get_agent_card()
            client = await create_client(
                agent=card,
                client_config=ClientConfig(streaming=False, httpx_client=http),
            )
            request = SendMessageRequest(
                message=new_text_message(
                    json.dumps({"question": question, "answer": answer}),
                    role=Role.ROLE_USER,
                )
            )
            task = None
            async for chunk in client.send_message(request):
                if chunk.HasField("task"):
                    task = chunk.task
            if task is None or not task.status.message.parts:
                raise RuntimeError("verifier returned no task message")
            verdict = json.loads(task.status.message.parts[0].text)
            verdict["task_id"] = task.id
            verdict["task_state"] = TaskState.Name(task.status.state)
            return verdict

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        if context.task_id and context.context_id:
            updater = TaskUpdater(event_queue, context.task_id, context.context_id)
            await updater.cancel()

    async def start(self) -> None:
        await self.mcp.start()

    async def aclose(self) -> None:
        await self.mcp.aclose()
