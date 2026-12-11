"""A2A HTTP servers: agent cards at /.well-known/agent-card.json and JSON-RPC SendMessage.

Uses the official a2a-sdk (protocol version 1.0). The method name on the wire
is SendMessage, which is what a2a-sdk 1.4 sends and serves.
"""

from __future__ import annotations

import socket

import uvicorn
from a2a.helpers import new_task_from_user_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events.event_queue_v2 import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentProvider,
    AgentSkill,
    TaskState,
)
from a2a.utils.constants import PROTOCOL_VERSION_CURRENT, TransportProtocol
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from . import __version__


def agent_card(name: str, description: str, url: str, skills: list[AgentSkill]) -> AgentCard:
    return AgentCard(
        name=name,
        description=description,
        version=__version__,
        supported_interfaces=[
            AgentInterface(
                url=url if url.endswith("/") else url + "/",
                protocol_binding=TransportProtocol.JSONRPC,
                protocol_version=PROTOCOL_VERSION_CURRENT,
            )
        ],
        provider=AgentProvider(organization="neon-app-studio", url="https://github.com/neon-app-studio/citerag"),
        capabilities=AgentCapabilities(streaming=False, push_notifications=False),
        default_input_modes=["text/plain", "application/json"],
        default_output_modes=["text/plain", "application/json"],
        skills=skills,
    )


class BearerMiddleware(BaseHTTPMiddleware):
    """Optional shared token on JSON-RPC POSTs. The agent card stays readable."""

    def __init__(self, app, token: str) -> None:
        super().__init__(app)
        self.token = token

    async def dispatch(self, request: Request, call_next):
        if self.token and request.method == "POST":
            if request.headers.get("authorization", "") != f"Bearer {self.token}":
                return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)


def build_app(executor: AgentExecutor, card: AgentCard, token: str = "") -> Starlette:
    handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    app = Starlette(
        routes=[
            *create_agent_card_routes(card),
            *create_jsonrpc_routes(handler, rpc_url="/"),
        ]
    )
    if token:
        app.add_middleware(BearerMiddleware, token=token)
    return app


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class ServerHandle:
    def __init__(self, server: uvicorn.Server, task, port: int) -> None:
        self.server = server
        self.task = task
        self.port = port

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def aclose(self) -> None:
        self.server.should_exit = True
        await self.task


async def serve(app: Starlette, port: int) -> ServerHandle:
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    import asyncio

    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    return ServerHandle(server, task, port)


async def open_task(context: RequestContext, event_queue: EventQueue) -> TaskUpdater:
    """Publish the task in submitted, then move it to working. Required by the SDK."""
    if context.message is None or context.task_id is None or context.context_id is None:
        raise RuntimeError("A2A request has no message or task id")
    await event_queue.enqueue_event(new_task_from_user_message(context.message))
    updater = TaskUpdater(event_queue, context.task_id, context.context_id)
    await updater.start_work()
    return updater


def state_name(state: TaskState) -> str:
    return TaskState.Name(state)
