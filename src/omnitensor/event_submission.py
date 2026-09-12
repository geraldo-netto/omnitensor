"""Private control-socket client for explicit event extraction jobs."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from uuid import uuid4

from .plugins.events import parse_grounded_event_result
from .registry import validate_document
from .socket_transport import ControlSocketError, call_control
from .stable_error import StableError


class EventSubmissionError(StableError, ValueError):
    """Submission or result failed without exposing selected source paths."""


def _validated(schema: str, document: dict, request_id: str) -> dict:
    if validate_document(schema, document) or document.get("requestId") != request_id:
        raise EventSubmissionError("reply-invalid", "invalid or mismatched service reply")
    return document


async def extract_events(sources: tuple[str, ...], *, socket_path: Path | None = None) -> dict:
    identity = "events-" + uuid4().hex
    submission = {
        "version": 1,
        "requestId": identity,
        "workloadId": "event-extraction",
        "payload": {"sources": list(sources)},
    }
    reply = _validated(
        "runtime-job-acknowledgement.schema.json",
        await call_control("submit-job", submission, socket_path=socket_path),
        identity,
    )
    if reply["status"] != "accepted" or reply["jobId"] is None:
        raise EventSubmissionError(reply["code"], "event extraction was not accepted")
    query = {"version": 1, "requestId": identity, "jobId": reply["jobId"]}
    try:
        return await _wait_for_result(query, socket_path)
    except (asyncio.CancelledError, ControlSocketError, EventSubmissionError):
        # If polling ends before a terminal result, release the owned job.
        # A failed cancellation must not hide the original transport failure.
        with contextlib.suppress(ControlSocketError):
            await call_control("cancel-job", query, socket_path=socket_path)
        raise


async def _wait_for_result(query: dict, socket_path: Path | None) -> dict:
    while True:
        reply = _validated(
            "runtime-job-result.schema.json",
            await call_control("get-job-result", query, socket_path=socket_path),
            query["requestId"],
        )
        if reply["jobId"] != query["jobId"]:
            raise EventSubmissionError("reply-invalid", "result belongs to another job")
        if reply["state"] != "running":
            break
        await asyncio.sleep(0.25)
    if reply["state"] != "succeeded":
        raise EventSubmissionError(reply["code"], "event extraction did not succeed")
    result = parse_grounded_event_result(reply.get("output"))
    if result.request_id != query["jobId"]:
        raise EventSubmissionError("reply-invalid", "event result belongs to another job")
    return reply["output"]
