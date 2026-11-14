"""Worker process contracts, launch, validation, and reaping."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .budgets import (
    ProcfsWorkerUsageProbe,
    WorkerBudgetLimits,
    WorkerResourceUsage,
)
from .ipc import HandshakeOffer, handshake_frame
from .sandbox import FilesystemSandbox

MAX_SUPERVISED_WORKERS = 128
MAX_WORKER_ARGUMENTS = 128
MAX_WORKER_ARGUMENT_CHARS = 4096
DEFAULT_HANDSHAKE_TIMEOUT_SECONDS = 5.0
DEFAULT_STARTUP_TIMEOUT_SECONDS = 60.0
DEFAULT_STOP_TIMEOUT_SECONDS = 0.5
DEFAULT_CANCEL_TIMEOUT_SECONDS = 0.25
# How much of a dying worker's stderr is carried into the failure a person
# sees, and how long the service waits for it. A traceback's tail names the
# import or assertion that killed the worker; the head is boilerplate.
WORKER_DIAGNOSTIC_TAIL_BYTES = 4096
WORKER_DIAGNOSTIC_DRAIN_SECONDS = 0.5
# How much is taken off the stderr pipe per read. A transfer size, not a bound:
# every byte the worker writes is read, however much that is.
WORKER_DIAGNOSTIC_READ_BYTES = 64 * 1024


@dataclass(frozen=True, slots=True)
class WorkerSpec:
    """Validated launch and protocol offer for one active plugin."""

    plugin_id: str
    argv: tuple[str, ...]
    minimum_protocol: int = 1
    maximum_protocol: int = 1
    capabilities: frozenset[str] = frozenset()
    sandbox: FilesystemSandbox | None = None
    budget_limits: WorkerBudgetLimits = field(default_factory=WorkerBudgetLimits)

    def offer(self) -> HandshakeOffer:
        return HandshakeOffer(
            self.plugin_id,
            self.minimum_protocol,
            self.maximum_protocol,
            self.capabilities,
        )


class WorkerDiagnosticTail:
    """Consume a worker's stderr for as long as the worker holds it open.

    A pipe that is read only when startup fails is a pipe that fills: a ready
    worker that keeps writing -- native vision code prints per-image lines
    that ``verbose=False`` never reaches -- blocks inside ``write(2)`` in the
    middle of a request (OMNI-0659). So the pipe is read from launch to EOF.

    What is read is private. It is never logged or forwarded. Until `seal` is
    called only the most recent `limit` bytes are kept in memory, because the
    one place they are shown is a startup failure, whose cause is at the end.
    `seal` is called once the worker is ready, before any request can carry a
    person's prompt or image into it; from then on output is read and dropped.
    """

    def __init__(
        self,
        stream: asyncio.StreamReader,
        *,
        limit: int = WORKER_DIAGNOSTIC_TAIL_BYTES,
        read_bytes: int = WORKER_DIAGNOSTIC_READ_BYTES,
    ) -> None:
        if limit < 1 or read_bytes < 1:
            raise ValueError("diagnostic tail and read sizes must be positive")
        self._limit = limit
        self._read_bytes = read_bytes
        self._tail = b""
        self._retaining = True
        self._pump = asyncio.get_running_loop().create_task(self._consume(stream))

    async def _consume(self, stream: asyncio.StreamReader) -> None:
        with suppress(OSError, ValueError):
            while chunk := await stream.read(self._read_bytes):
                if self._retaining:
                    self._tail = (self._tail + chunk)[-self._limit :]

    def seal(self) -> None:
        """Stop retaining: what follows readiness may quote a request."""
        self._retaining = False
        self._tail = b""

    async def collect(self, timeout: float = WORKER_DIAGNOSTIC_DRAIN_SECONDS) -> str:
        """Return the retained tail once the pipe closes or `timeout` passes.

        Waiting never cancels the reader, so a caller that gives up early or is
        itself cancelled leaves the pipe still being emptied.
        """
        await asyncio.wait({self._pump}, timeout=timeout)
        return self._tail.decode("utf-8", "replace").strip()

    async def finished(self) -> None:
        """Wait for the reader to reach EOF; a reaped worker's pipe is closed."""
        await asyncio.wait({self._pump})


class WorkerProcess(Protocol):
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    # Whatever the worker wrote on stderr, consumed from launch to exit. A
    # worker that dies on import or on a startup assertion explains itself
    # here and nowhere else.
    diagnostics: WorkerDiagnosticTail | None
    pid: int
    usage_probe: Callable[[], WorkerResourceUsage]

    @property
    def returncode(self) -> int | None: ...

    async def wait(self) -> int: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...


class WorkerLauncher(Protocol):
    async def launch(self, spec: WorkerSpec) -> WorkerProcess: ...


class _SubprocessWorker:
    def __init__(
        self,
        process: asyncio.subprocess.Process,
        usage_probe: Callable[[], WorkerResourceUsage],
    ) -> None:
        if process.stdout is None or process.stdin is None:
            raise RuntimeError("worker pipes are unavailable")
        self._process = process
        self.reader = process.stdout
        self.writer = process.stdin
        self.diagnostics = (
            WorkerDiagnosticTail(process.stderr) if process.stderr is not None else None
        )
        self.pid = process.pid
        self.usage_probe = usage_probe

    @property
    def returncode(self) -> int | None:
        return self._process.returncode

    async def wait(self) -> int:
        returncode = await self._process.wait()
        # asyncio reports the exit only once every pipe is closed, so the
        # stderr reader is at EOF here; joining it means a reaped worker
        # leaves no task behind.
        if self.diagnostics is not None:
            await self.diagnostics.finished()
        return returncode

    def terminate(self) -> None:
        self._process.terminate()

    def kill(self) -> None:
        self._process.kill()


class AsyncioSubprocessLauncher:
    """Launch workers without a shell, inherited descriptors, or a shared session."""

    # Workers are launched without a cgroup and without CPU or memory bounds.
    #
    # The unit delegated a cgroup subtree and every worker was given a child of
    # it carrying `pids.max` and `memory.max`. That could never work here: the
    # service's own PID stays in the delegated root, the kernel's
    # no-internal-process rule then refuses to populate
    # `cgroup.subtree_control`, and a child of a controller-less parent has no
    # `pids.max` to write. Every external worker failed at launch with
    # `FileNotFoundError`, which — with stderr discarded — surfaced in the
    # applet as "Configure and qualify …", sending users to look for artifacts
    # that were already installed and ready.
    #
    # Confinement that matters is still in force: `spec.sandbox` wraps the argv
    # and seccomp still gates whether a worker may start at all.
    def __init__(self, *, proc_root: Path = Path("/proc")) -> None:
        self._proc_root = Path(proc_root)

    async def launch(self, spec: WorkerSpec) -> WorkerProcess:
        argv = spec.sandbox.wrap(spec.argv) if spec.sandbox is not None else spec.argv
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            # Kept rather than discarded: a worker that dies on import said why,
            # and throwing that away is what made this failure invisible.
            stderr=asyncio.subprocess.PIPE,
            close_fds=True,
            start_new_session=True,
        )
        probe = ProcfsWorkerUsageProbe(process.pid, proc_root=self._proc_root)
        return _SubprocessWorker(process, probe)


async def drain_worker_diagnostics(
    process: WorkerProcess,
    *,
    timeout: float = WORKER_DIAGNOSTIC_DRAIN_SECONDS,
) -> str:
    """Return the tail of what a worker wrote on stderr; never raise, never hang.

    The wait is abandoned after `timeout` seconds so a child that will not
    close its pipe cannot hold up the failure report.
    """
    tail = getattr(process, "diagnostics", None)
    if tail is None:
        return ""
    return await tail.collect(timeout)


def seal_worker_diagnostics(process: WorkerProcess) -> None:
    """Mark a worker ready: its stderr is from now on read and discarded."""
    tail = getattr(process, "diagnostics", None)
    if tail is not None:
        tail.seal()


def validate_specs(
    specs: Sequence[WorkerSpec],
    *,
    max_workers: int = MAX_SUPERVISED_WORKERS,
    max_arguments: int = MAX_WORKER_ARGUMENTS,
    max_argument_chars: int = MAX_WORKER_ARGUMENT_CHARS,
    validate_offer: Callable[[HandshakeOffer], object] = handshake_frame,
) -> tuple[WorkerSpec, ...]:
    if len(specs) > max_workers:
        raise ValueError(f"at most {max_workers} workers may be supervised")
    ordered = tuple(sorted(specs, key=lambda spec: spec.plugin_id))
    if len({spec.plugin_id for spec in ordered}) != len(ordered):
        raise ValueError("worker plugin IDs must be unique")
    for spec in ordered:
        if not spec.argv or len(spec.argv) > max_arguments:
            raise ValueError(f"worker argv must contain 1-{max_arguments} arguments")
        if any(
            not isinstance(argument, str)
            or not argument
            or "\0" in argument
            or len(argument) > max_argument_chars
            for argument in spec.argv
        ):
            raise ValueError("worker argv contains an invalid argument")
        validate_offer(spec.offer())
    return ordered


def validate_timeout(name: str, value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be positive")


async def cancel_monitor(task: asyncio.Task | None) -> None:
    if task is None:
        return
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def close_writer(writer: asyncio.StreamWriter) -> None:
    writer.close()
    with suppress(ConnectionError, RuntimeError):
        await writer.wait_closed()


async def force_stop(
    process: WorkerProcess,
    timeout: float,
    *,
    close_writer_of=close_writer,
    terminate_of=None,
) -> bool:
    await close_writer_of(process.writer)
    return await (terminate_of or terminate_after_timeout)(process, timeout)


async def terminate_after_timeout(process: WorkerProcess, timeout: float) -> bool:
    """Escalate to SIGTERM then SIGKILL and report whether the child was reaped."""
    try:
        await asyncio.wait_for(process.wait(), timeout=timeout)
        return True
    except TimeoutError:
        process.terminate()
    try:
        await asyncio.wait_for(process.wait(), timeout=timeout)
        return True
    except TimeoutError:
        process.kill()
    try:
        await asyncio.wait_for(process.wait(), timeout=timeout)
    except TimeoutError:
        return False
    return True


__all__ = [
    "AsyncioSubprocessLauncher",
    "DEFAULT_CANCEL_TIMEOUT_SECONDS",
    "DEFAULT_HANDSHAKE_TIMEOUT_SECONDS",
    "DEFAULT_STARTUP_TIMEOUT_SECONDS",
    "DEFAULT_STOP_TIMEOUT_SECONDS",
    "MAX_SUPERVISED_WORKERS",
    "MAX_WORKER_ARGUMENT_CHARS",
    "MAX_WORKER_ARGUMENTS",
    "WorkerDiagnosticTail",
    "WorkerLauncher",
    "WorkerProcess",
    "WorkerSpec",
    "cancel_monitor",
    "close_writer",
    "force_stop",
    "seal_worker_diagnostics",
    "terminate_after_timeout",
    "validate_specs",
    "validate_timeout",
]
