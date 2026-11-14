"""OMNI-0659: a healthy worker's stderr is consumed for its whole life.

The supervisor piped worker stderr and read it only when startup failed. A
worker that keeps talking after it is ready -- the Qwen3.5 vision runtime
prints per-image diagnostics from native code that ``verbose=False`` does not
reach -- fills the pipe, and then blocks inside ``write(2)`` in the middle of a
request, and a worker killed for failing startup loses the line that said why
behind the output it could not yet write.

These regressions drive real child processes through the real launcher.
"""

from __future__ import annotations

import asyncio
import sys
import textwrap

from omnitensor.plugins import supervisor_process as process
from omnitensor.plugins import supervisor_session as session

# Several times what the kernel pipe plus asyncio's paused buffer can hold
# (64 KiB + 2 x 64 KiB), spread over many request/response exchanges.
FRAMES = 32
NOISE_PER_FRAME = 64 * 1024

CHATTY_SERVER = textwrap.dedent(
    f"""
    import os, sys
    for _ in range({FRAMES}):
        line = sys.stdin.buffer.readline()
        if not line:
            break
        os.write(2, b"encoding image slice " + b"x" * {NOISE_PER_FRAME})
        sys.stdout.buffer.write(b"ok " + line)
        sys.stdout.buffer.flush()
    """
)


def _spec(script: str) -> process.WorkerSpec:
    return process.WorkerSpec("chatty", (sys.executable, "-I", "-c", script))


def test_worker_that_keeps_writing_stderr_answers_every_frame():
    """Multi-frame backpressure: each answer must arrive however much the
    worker has printed on stderr since it became ready."""

    async def scenario():
        worker = await process.AsyncioSubprocessLauncher().launch(_spec(CHATTY_SERVER))
        try:
            for index in range(FRAMES):
                worker.writer.write(f"frame-{index}\n".encode())
                await worker.writer.drain()
                reply = await asyncio.wait_for(worker.reader.readline(), timeout=10)
                assert reply == f"ok frame-{index}\n".encode()
        finally:
            worker.writer.close()
            reaped = await process.terminate_after_timeout(worker, 2.0)
        assert reaped
        assert worker.returncode == 0

    asyncio.run(scenario())


def test_worker_killed_after_flooding_stderr_is_still_reaped():
    """Cleanup: a worker blocked on a full stderr pipe must still be reaped
    by the SIGTERM/SIGKILL escalation instead of leaking as a stop failure."""

    flood_then_hang = textwrap.dedent(
        """
        import os, time
        os.write(2, b"y" * (4 * 1024 * 1024))
        time.sleep(60)
        """
    )

    async def scenario():
        worker = await process.AsyncioSubprocessLauncher().launch(_spec(flood_then_hang))
        reaped = await process.force_stop(worker, 1.0)
        assert reaped
        assert worker.returncode is not None
        assert [task for task in asyncio.all_tasks() if task is not asyncio.current_task()] == []

    asyncio.run(scenario())


def test_cancelled_launch_of_a_chatty_worker_leaves_no_process_or_reader():
    """Cancellation: a launch cancelled mid-handshake stops the child and its
    stderr consumer; nothing outlives the cancelled request."""

    silent_handshake = textwrap.dedent(
        """
        import os, time
        os.write(2, b"z" * (1024 * 1024))
        time.sleep(60)
        """
    )
    launched = []

    class Recording(process.AsyncioSubprocessLauncher):
        async def launch(self, spec):
            worker = await super().launch(spec)
            launched.append(worker)
            return worker

    async def never_answers(*_args, **_options):
        await asyncio.Event().wait()

    async def scenario():
        attempt = asyncio.create_task(
            session.launch_authenticated(
                Recording(),
                _spec(silent_handshake),
                handshake_timeout=60.0,
                startup_timeout=60.0,
                stop_timeout=1.0,
                handshake=never_answers,
                force_stop=process.force_stop,
            )
        )
        while not launched:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)
        attempt.cancel()
        await asyncio.gather(attempt, return_exceptions=True)
        assert attempt.cancelled()
        assert launched[0].returncode is not None
        assert [task for task in asyncio.all_tasks() if task is not asyncio.current_task()] == []

    asyncio.run(scenario())


def test_startup_failure_still_reports_the_tail_of_stderr():
    """The drain must not cost the startup diagnostic it was introduced for."""

    dies_on_import = textwrap.dedent(
        """
        import os, sys
        os.write(2, b"noise " * 50000)
        os.write(2, b"ImportError: cannot import name 'MAX_VISUALS'")
        sys.exit(1)
        """
    )

    async def rejects(*_args, **_options):
        raise TimeoutError

    async def scenario():
        try:
            await session.launch_authenticated(
                process.AsyncioSubprocessLauncher(),
                _spec(dies_on_import),
                handshake_timeout=5.0,
                startup_timeout=5.0,
                stop_timeout=1.0,
                handshake=rejects,
                force_stop=process.force_stop,
            )
        except session.WorkerStartError as error:
            return error.detail
        raise AssertionError("launch should have failed")

    detail = asyncio.run(scenario())
    assert detail.startswith("worker handshake timed out; worker stderr: ")
    assert detail.endswith("ImportError: cannot import name 'MAX_VISUALS'")
    assert len(detail) < process.WORKER_DIAGNOSTIC_TAIL_BYTES + 100


def test_output_after_readiness_is_consumed_but_never_retained():
    """Private handling: once a worker is ready, what it prints may quote a
    person's prompt or image; it is read and discarded, never kept."""

    async def scenario():
        stream = asyncio.StreamReader()
        tail = process.WorkerDiagnosticTail(stream, limit=64)
        stream.feed_data(b"loading model")
        await asyncio.sleep(0)
        assert await tail.collect(timeout=0.01) == "loading model"
        tail.seal()
        stream.feed_data(b"prompt: the private question")
        stream.feed_eof()
        assert await tail.collect(timeout=1.0) == ""
        await tail.finished()

    asyncio.run(scenario())


def test_ready_worker_diagnostics_are_sealed_by_the_launch():
    async def scenario():
        stream = asyncio.StreamReader()
        tail = process.WorkerDiagnosticTail(stream)

        class Worker:
            pid = 7
            reader = writer = object()
            diagnostics = tail

        class Launcher:
            async def launch(self, _spec):
                return Worker()

        async def agree(*_args, **_options):
            return "agreement"

        async def ready(*_args, **_options):
            return None

        async def unexpected_stop(*_args):
            raise AssertionError("a ready worker is not stopped")

        stream.feed_data(b"startup chatter")
        await asyncio.sleep(0)
        _worker, agreement = await session.launch_authenticated(
            Launcher(),
            process.WorkerSpec("ready", ("python",)),
            handshake_timeout=1.0,
            startup_timeout=1.0,
            stop_timeout=1.0,
            handshake=agree,
            await_ready=ready,
            force_stop=unexpected_stop,
        )
        assert agreement == "agreement"
        stream.feed_data(b"describe this private photo")
        stream.feed_eof()
        await tail.finished()
        assert await tail.collect() == ""

    asyncio.run(scenario())
