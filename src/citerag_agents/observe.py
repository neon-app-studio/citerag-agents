"""JSON logs on stderr, plus a per-request latency and cost record.

MCP stdio uses stdout for the protocol, so nothing in this package should print there.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from typing import Any

LOG = logging.getLogger("citerag_agents")

# In-process record of structured events. Tests and the demo read this.
LEDGER: list[dict[str, Any]] = []

_CONFIGURED = False


def configure_logging() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    _CONFIGURED = True


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def log_event(event: str, **fields: Any) -> dict[str, Any]:
    """Write one JSON object to stderr and keep it on the ledger."""
    configure_logging()
    record: dict[str, Any] = {"event": event, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    record.update(fields)
    LOG.info(json.dumps(record, ensure_ascii=False, default=str))
    LEDGER.append(record)
    return record


class Timer:
    def __init__(self) -> None:
        self._t0 = time.perf_counter()

    def ms(self) -> float:
        return round((time.perf_counter() - self._t0) * 1000, 3)
