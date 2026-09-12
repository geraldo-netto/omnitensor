"""ie-arch-50 / OMNI-0647: real socket submission and client lifecycle."""

from __future__ import annotations

import asyncio
import json

import pytest
from hypothesis import given
from hypothesis import strategies as st
from test_event_cli import result_document
from test_socket_transport import RecordingHandler, serve

from omnitensor import event_cli, event_submission
from omnitensor.event_submission import EventSubmissionError, extract_events
from omnitensor.registry import validate_document
from omnitensor.socket_transport import ControlSocketError


class EventHandler(RecordingHandler):
    def __init__(self, *, running=0, state="succeeded", outcome="succeeded", corrupt=None):
        super().__init__()
        self.running, self.state, self.outcome, self.corrupt = running, state, outcome, corrupt

    async def _answer(self, method, text):
        request = json.loads(text)
        self.calls.append((method, request))
        base = {
            "version": 1,
            "requestId": request["requestId"],
            "jobId": "job-1",
            "code": "events-extracted",
            "message": "Events processed",
            "timestamp": 1,
        }
        if method == "get-job-result":
            assert validate_document("runtime-job-result-request.schema.json", request) == []
            document = result_document()
            document["requestId"] = "job-1"
            document["outcome"] = self.outcome
            base.update(state="running" if self.running else self.state, output=document)
            self.running = max(0, self.running - 1)
        else:
            schema = "runtime-job-submit" if method == "submit-job" else "runtime-job-cancel"
            assert validate_document(schema + ".schema.json", request) == []
            base["status"] = "accepted" if method == "submit-job" else "cancelled"
        if self.corrupt:
            self.corrupt(method, base)
        return json.dumps(base)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome,exit_code", [("succeeded", 0), ("partial", 2)])
async def test_real_cli_submits_polls_and_saves_pending_private_json(
    tmp_path, capsys, outcome, exit_code
):
    socket = tmp_path / "run" / "control.sock"
    handler = EventHandler(running=1, outcome=outcome)
    source = tmp_path / "source.txt"
    source.write_text("Meeting")
    output = tmp_path / "events.json"
    async with serve(handler, socket):
        status = await asyncio.to_thread(
            event_cli.main,
            ["extract", str(source), "--output", str(output), "--socket", str(socket)],
        )
    assert status == exit_code
    saved = json.loads(output.read_text())
    assert saved["confirmationState"] == "pending" and saved["outcome"] == outcome
    assert output.stat().st_mode & 0o777 == 0o600
    assert [method for method, _ in handler.calls] == [
        "submit-job",
        "get-job-result",
        "get-job-result",
    ]
    assert handler.calls[0][1]["payload"] == {"sources": [str(source)]}
    assert str(source) not in capsys.readouterr().out


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["unknown", "failed", "cancelled"])
async def test_terminal_failure_is_reported_and_never_polled_forever(tmp_path, state):
    handler = EventHandler(state=state)
    socket = tmp_path / "run" / "control.sock"
    async with serve(handler, socket):
        with pytest.raises(EventSubmissionError):
            await extract_events(("/selected.txt",), socket_path=socket)
    assert [method for method, _ in handler.calls] == ["submit-job", "get-job-result", "cancel-job"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["bad-schema", "wrong-request", "wrong-job", "wrong-output"])
async def test_result_boundary_rejects_wrong_or_malformed_reply(tmp_path, fault):
    def corrupt(method, reply):
        if method != "get-job-result":
            return
        if fault == "bad-schema":
            reply["state"] = "invented"
        if fault == "wrong-request":
            reply["requestId"] = "another"
        if fault == "wrong-job":
            reply["jobId"] = "another"
        if fault == "wrong-output":
            reply["output"]["requestId"] = "another"

    handler = EventHandler(corrupt=corrupt)
    socket = tmp_path / "run" / "control.sock"
    async with serve(handler, socket):
        with pytest.raises(EventSubmissionError) as error:
            await extract_events(("/selected.txt",), socket_path=socket)
    assert error.value.code == "reply-invalid"
    assert handler.calls[-1][0] == "cancel-job"


@pytest.mark.asyncio
async def test_rejected_submission_does_not_poll_or_cancel(tmp_path):
    def corrupt(method, reply):
        reply.update(status="rejected", jobId=None, code="not-ready")

    handler = EventHandler(corrupt=corrupt)
    socket = tmp_path / "run" / "control.sock"
    async with serve(handler, socket):
        with pytest.raises(EventSubmissionError) as error:
            await extract_events(("/selected.txt",), socket_path=socket)
    assert error.value.code == "not-ready"
    assert len(handler.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["cancel", "transport"])
async def test_poll_failure_cancels_owned_job_without_hiding_original_error(monkeypatch, failure):
    handler = EventHandler()

    async def call(method, params, **kwargs):
        if method == "get-job-result":
            if failure == "cancel":
                raise asyncio.CancelledError()
            raise ControlSocketError("connection-closed", "service lost")
        if method == "cancel-job":
            handler.calls.append((method, params))
            raise ControlSocketError("connection-closed", "still lost")
        return json.loads(await handler._answer(method, json.dumps(params)))

    monkeypatch.setattr(event_submission, "call_control", call)
    expected = asyncio.CancelledError if failure == "cancel" else ControlSocketError
    with pytest.raises(expected):
        await extract_events(("/selected.txt",))
    assert handler.calls[-1][0] == "cancel-job"


@given(st.integers(min_value=0, max_value=12))
def test_polling_property_stops_at_first_terminal_reply(running):
    handler = EventHandler(running=running)

    async def call(method, params, **kwargs):
        return json.loads(await handler._answer(method, json.dumps(params)))

    async def wait(_):
        pass

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(event_submission, "call_control", call)
        patch.setattr(event_submission.asyncio, "sleep", wait)
        result = asyncio.run(extract_events(("/selected.txt",)))
    assert result["requestId"] == "job-1"
    assert len(handler.calls) == running + 2
    assert all(method != "cancel-job" for method, _ in handler.calls)


def test_ie_obs_80_scan_errors_are_surfaced(tmp_path, monkeypatch, capsys):
    def walk(root, *, onerror, **kwargs):
        onerror(PermissionError("private folder"))
        return iter(())

    monkeypatch.setattr(event_cli.os, "walk", walk)
    output = tmp_path / "events.json"
    assert event_cli.main(["extract", str(tmp_path), "--output", str(output)]) == 2
    assert json.loads(capsys.readouterr().err)["code"] == "directory-unreadable"
    assert not output.exists()


@pytest.mark.parametrize("existing", [True, False])
def test_output_conflict_is_rejected_before_submission(tmp_path, monkeypatch, capsys, existing):
    output = tmp_path / "events.json" if existing else __import__("pathlib").Path("relative.json")
    source = tmp_path / "source.txt"
    source.write_text("Meeting")
    if existing:
        output.write_text("original")

    async def unexpected(*args, **kwargs):
        pytest.fail("must not submit")

    monkeypatch.setattr(event_cli, "extract_events", unexpected)
    assert event_cli.main(["extract", str(source), "--output", str(output)]) == 2
    assert json.loads(capsys.readouterr().err)["code"] == "output-invalid"
    if existing:
        assert output.read_text() == "original"


def test_cli_recursive_flag_includes_nested_selected_sources(tmp_path, monkeypatch):
    folder = tmp_path / "selected"
    nested = folder / "nested"
    nested.mkdir(parents=True)
    source = nested / "event.txt"
    source.write_text("Meeting")
    seen = []

    async def extract(sources, **kwargs):
        seen.extend(sources)
        return result_document()

    monkeypatch.setattr(event_cli, "extract_events", extract)
    assert (
        event_cli.main(
            ["extract", str(folder), "--recursive", "--output", str(tmp_path / "out.json")]
        )
        == 0
    )
    assert seen == [str(source)]
