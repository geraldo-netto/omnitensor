"""Worker restart policy and recovery state transitions."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from functools import partial
from typing import Protocol

from .supervisor_diagnostics import (
    WorkerDiagnostic,
    WorkerDiagnosticCode,
    WorkerState,
    WorkerStatus,
)
from .supervisor_process import WorkerProcess, WorkerSpec, validate_timeout
from .supervisor_session import WorkerStartError

DEFAULT_MAX_RESTARTS = 3
DEFAULT_RESTART_INITIAL_BACKOFF_SECONDS = 0.1
DEFAULT_RESTART_MAX_BACKOFF_SECONDS = 5.0
DEFAULT_RESTART_BACKOFF_MULTIPLIER = 2.0
DEFAULT_RESTART_DECAY_SECONDS = 60.0
MAX_RESTARTS = 16


@dataclass(frozen=True, slots=True)
class WorkerRecoveryPolicy:
    max_restarts: int = DEFAULT_MAX_RESTARTS
    initial_backoff_seconds: float = DEFAULT_RESTART_INITIAL_BACKOFF_SECONDS
    max_backoff_seconds: float = DEFAULT_RESTART_MAX_BACKOFF_SECONDS
    backoff_multiplier: float = DEFAULT_RESTART_BACKOFF_MULTIPLIER
    restart_decay_seconds: float = DEFAULT_RESTART_DECAY_SECONDS

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_restarts, bool)
            or not isinstance(self.max_restarts, int)
            or not 0 <= self.max_restarts <= MAX_RESTARTS
        ):
            raise ValueError(f"max_restarts must be between 0 and {MAX_RESTARTS}")
        validate_timeout("initial_backoff_seconds", self.initial_backoff_seconds)
        validate_timeout("max_backoff_seconds", self.max_backoff_seconds)
        validate_timeout("restart_decay_seconds", self.restart_decay_seconds)
        if self.initial_backoff_seconds > self.max_backoff_seconds:
            raise ValueError("initial_backoff_seconds must not exceed max_backoff_seconds")
        if (
            isinstance(self.backoff_multiplier, bool)
            or not isinstance(self.backoff_multiplier, (int, float))
            or not math.isfinite(self.backoff_multiplier)
            or self.backoff_multiplier < 1
        ):
            raise ValueError("backoff_multiplier must be finite and at least 1")

    def delay(self, attempt: int) -> float:
        if (
            isinstance(attempt, bool)
            or not isinstance(attempt, int)
            or not 1 <= attempt <= MAX_RESTARTS
        ):
            raise ValueError(f"attempt must be between 1 and {MAX_RESTARTS}")
        return min(
            self.initial_backoff_seconds * self.backoff_multiplier ** (attempt - 1),
            self.max_backoff_seconds,
        )


def _retained_restart_attempts(attempts: int, uptime: float, decay_seconds: float) -> int:
    return 0 if uptime >= decay_seconds else attempts


class WorkerFailureObserver(Protocol):
    async def cancel_orphaned_jobs(self, plugin_id: str, detail: str) -> None: ...


class NullWorkerFailureObserver:
    async def cancel_orphaned_jobs(self, plugin_id: str, detail: str) -> None:
        return None


async def monitor_worker(host, plugin_id: str, process: WorkerProcess) -> None:
    returncode = await process.wait()
    async with host._lock:
        slot = host._slots.get(plugin_id)
        if slot is None or slot.process is not process:
            return
        host._slots.pop(plugin_id)
        ready_since = host._ready_since.pop(plugin_id)
        attempts = host._restart_attempts.get(plugin_id, 0)
        uptime = asyncio.get_running_loop().time() - ready_since
        attempts = _retained_restart_attempts(
            attempts,
            uptime,
            host._recovery_policy.restart_decay_seconds,
        )
        host._restart_attempts[plugin_id] = attempts
        state = WorkerState.EXITED if returncode == 0 else WorkerState.FAILED
        detail = "worker exited" if returncode == 0 else f"worker exited with status {returncode}"
        host._record_status(
            WorkerStatus(
                plugin_id,
                state,
                process.pid,
                slot.agreement.protocol_version,
                detail,
                attempts,
            )
        )
        host._record_diagnostic(
            WorkerDiagnostic(
                plugin_id,
                WorkerDiagnosticCode.EXITED,
                detail,
                process.pid,
                returncode,
                attempts,
            )
        )
        if (
            host._running
            and host._recovery_policy.max_restarts
            and attempts < host._recovery_policy.max_restarts
        ):
            recovery = asyncio.create_task(host._recover(slot.spec, detail))
            host._recoveries[plugin_id] = recovery
            recovery.add_done_callback(partial(_recovery_finished, host, plugin_id))
        elif host._running and host._recovery_policy.max_restarts:
            _mark_exhausted(host, plugin_id, detail)


async def fail_startup(
    host,
    plugin_id: str,
    error: WorkerStartError,
    attempt: int,
) -> None:
    async with host._lock:
        if host._recoveries.get(plugin_id) is not asyncio.current_task():
            return
        previous = host._statuses[plugin_id]
        host._record_status(
            WorkerStatus(
                plugin_id,
                WorkerState.FAILED,
                error.pid,
                previous.protocol_version,
                error.detail,
                attempt - 1,
            )
        )
        host._restart_attempts[plugin_id] = attempt - 1
        host._recoveries.pop(plugin_id, None)


def _owns_recovery(host, plugin_id: str) -> bool:
    return host._running and host._recoveries.get(plugin_id) is asyncio.current_task()


async def recover_worker(
    host,
    spec: WorkerSpec,
    failure_detail: str,
    *,
    force_stop,
) -> None:
    plugin_id = spec.plugin_id
    await host._cancel_orphaned_jobs(plugin_id, failure_detail)
    last_detail = failure_detail
    first_attempt = host._restart_attempts.get(plugin_id, 0) + 1
    for attempt in range(first_attempt, host._recovery_policy.max_restarts + 1):
        async with host._lock:
            if not _owns_recovery(host, plugin_id):
                return
            previous = host._statuses[plugin_id]
            host._record_status(
                WorkerStatus(
                    plugin_id,
                    WorkerState.RESTARTING,
                    previous.pid,
                    previous.protocol_version,
                    f"worker restart attempt {attempt}",
                    attempt,
                )
            )
            host._restart_attempts[plugin_id] = attempt
        await asyncio.sleep(host._recovery_policy.delay(attempt))
        try:
            process, agreement = await host._launch_authenticated(spec)
        except WorkerStartError as error:
            last_detail = error.detail
            host._record_diagnostic(
                WorkerDiagnostic(
                    plugin_id,
                    WorkerDiagnosticCode.RESTART_FAILED
                    if error.charges_restart
                    else WorkerDiagnosticCode.STARTUP_TIMEOUT,
                    error.detail,
                    error.pid,
                    None,
                    attempt,
                )
            )
            if not error.charges_restart:
                await host._fail_startup(plugin_id, error, attempt)
                return
            continue
        installed = False
        try:
            async with host._lock:
                if not _owns_recovery(host, plugin_id):
                    return
                host._install_ready_slot(spec, process, agreement, attempt)
                host._record_diagnostic(
                    WorkerDiagnostic(
                        plugin_id,
                        WorkerDiagnosticCode.RECOVERED,
                        f"worker recovered after {attempt} restart attempts",
                        process.pid,
                        None,
                        attempt,
                    )
                )
                host._recoveries.pop(plugin_id, None)
                installed = True
                return
        finally:
            if not installed:
                # Shielded: stop() cancels in-flight recovery tasks, and this
                # cleanup runs inside that cancellation.
                await asyncio.shield(force_stop(process, host._stop_timeout))
    async with host._lock:
        if host._recoveries.get(plugin_id) is not asyncio.current_task():
            return
        _mark_exhausted(host, plugin_id, last_detail)


def _mark_exhausted(host, plugin_id: str, last_detail: str) -> None:
    previous = host._statuses.get(plugin_id)
    attempts = host._restart_attempts.get(plugin_id, 0)
    detail = f"worker restart budget exhausted after {attempts} attempts: {last_detail}"
    host._record_status(
        WorkerStatus(
            plugin_id,
            WorkerState.EXHAUSTED,
            previous.pid if previous is not None else None,
            previous.protocol_version if previous is not None else None,
            detail,
            attempts,
        )
    )
    host._record_diagnostic(
        WorkerDiagnostic(
            plugin_id,
            WorkerDiagnosticCode.EXHAUSTED,
            detail,
            previous.pid if previous is not None else None,
            None,
            attempts,
        )
    )
    host._recoveries.pop(plugin_id, None)


def _recovery_finished(host, plugin_id: str, task: asyncio.Task) -> None:
    """Never let a recovery task die unobserved.

    Nothing awaits the task `monitor_worker` creates, so an unexpected
    exception used to leave the worker in FAILED with no diagnostic, the
    finished task pinned in `_recoveries` forever — which stops `recover_worker`
    from ever running again for this plugin — and a GC-time "Task exception was
    never retrieved" as the only trace.
    """
    if host._recoveries.get(plugin_id) is task:
        host._recoveries.pop(plugin_id, None)
    if task.cancelled():
        return
    error = task.exception()
    if error is None:
        return
    host._record_diagnostic(
        WorkerDiagnostic(
            plugin_id,
            WorkerDiagnosticCode.RESTART_FAILED,
            f"recovery task failed: {type(error).__name__}",
            None,
            None,
            host._restart_attempts.get(plugin_id, 0),
        )
    )


async def cancel_orphaned_jobs(host, plugin_id: str, detail: str) -> None:
    try:
        await asyncio.wait_for(
            host._failure_observer.cancel_orphaned_jobs(plugin_id, detail),
            timeout=host._stop_timeout,
        )
    except asyncio.CancelledError:
        raise
    except Exception as error:  # noqa: BLE001 - containment: this must not escape into the caller
        host._record_diagnostic(
            WorkerDiagnostic(
                plugin_id,
                WorkerDiagnosticCode.ORPHAN_CANCEL_FAILED,
                f"orphan cancellation failed: {type(error).__name__}",
                None,
                None,
                0,
            )
        )


__all__ = [
    "DEFAULT_MAX_RESTARTS",
    "DEFAULT_RESTART_BACKOFF_MULTIPLIER",
    "DEFAULT_RESTART_DECAY_SECONDS",
    "DEFAULT_RESTART_INITIAL_BACKOFF_SECONDS",
    "DEFAULT_RESTART_MAX_BACKOFF_SECONDS",
    "MAX_RESTARTS",
    "NullWorkerFailureObserver",
    "WorkerFailureObserver",
    "WorkerRecoveryPolicy",
    "cancel_orphaned_jobs",
    "fail_startup",
    "monitor_worker",
    "recover_worker",
]
