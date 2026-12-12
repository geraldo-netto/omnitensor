"""Start and follow the calibration child (OMNI-0706): the process adapter.

The child is :mod:`omnitensor.benchmark.calibration_worker`, wrapped in the
same bwrap sandbox a plugin worker gets: the runtime's own code and the
interpreter read-only, the corpus and the model files read-only, the GPU lease
writable, and only the workload's chosen render node as a device. Nothing here
loads a model; a GPU fault in the child ends the child, never the service.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .calibration import CalibrationPlan
from .plugins.loading_accelerator import VULKAN_METADATA_ROOTS, vulkan_sysfs_resources
from .plugins.sandbox import FilesystemSandbox
from .plugins.worker_specs import trusted_runtime_paths

LOGGER = logging.getLogger(__name__)
WORKER_MODULE = "omnitensor.benchmark.calibration_worker"
# The import root this module was loaded from, which the child must import too.
PYTHON_PATH = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class WorkerLaunch:
    """How a sandboxed child of this runtime is started."""

    executable: str = sys.executable
    import_paths: tuple[str, ...] = ()
    python_path: Path = PYTHON_PATH


def calibration_command(plan: CalibrationPlan, launch: WorkerLaunch) -> tuple[str, ...]:
    """The sandboxed argv of the child that measures ``plan``."""
    argv = [
        launch.executable,
        "-m",
        WORKER_MODULE,
        "--workload",
        plan.workload_id,
        "--cases-root",
        str(plan.corpus.parent),
        "--lease",
        str(plan.lease),
    ]
    for model in plan.models:
        argv.extend(("--model", f"{model.model_id}={model.path}"))
    sysfs_paths, sysfs_links = vulkan_sysfs_resources((plan.render_node,))
    runtime_paths = [
        *trusted_runtime_paths(launch.import_paths),
        launch.python_path,
        plan.corpus.parent,
        *(model.path for model in plan.models),
        *(path for path in VULKAN_METADATA_ROOTS if path.is_dir()),
        *sysfs_paths,
    ]
    sandbox = FilesystemSandbox.from_permissions(
        (),
        (),
        runtime_paths=runtime_paths,
        trusted_write_paths=(plan.lease,),
        accelerator_devices=(plan.render_node,),
        trusted_symlinks=sysfs_links,
        python_path=launch.python_path,
    )
    return sandbox.wrap(argv)


Spawn = Callable[..., Awaitable[asyncio.subprocess.Process]]


@dataclass(slots=True)
class ChildCalibrationRun:
    """One child: its events in, a stop line or a kill out."""

    process: asyncio.subprocess.Process
    _stop_sent: bool = field(default=False)

    async def events(self) -> AsyncIterator[dict]:
        stream = self.process.stdout
        while True:
            line = await stream.readline()
            if not line:
                break
            try:
                event = json.loads(line)
            except ValueError:
                LOGGER.warning("calibration child wrote a line that is not an event")
                continue
            if isinstance(event, dict):
                yield event
        await self.process.wait()

    def stop(self) -> None:
        if self._stop_sent or self.process.stdin is None:
            return
        self._stop_sent = True
        with contextlib.suppress(BrokenPipeError, ConnectionResetError, RuntimeError):
            self.process.stdin.write(b"stop\n")

    def kill(self) -> None:
        with contextlib.suppress(ProcessLookupError):
            self.process.kill()


class ChildProcessCalibrationRunner:
    """:class:`omnitensor.calibration.CalibrationRunner` over a sandboxed child."""

    def __init__(
        self,
        launch: Callable[[], WorkerLaunch],
        *,
        command: Callable[[CalibrationPlan, WorkerLaunch], Sequence[str]] = calibration_command,
        spawn: Spawn = asyncio.create_subprocess_exec,
    ) -> None:
        self._launch = launch
        self._command = command
        self._spawn = spawn

    async def start(self, plan: CalibrationPlan) -> ChildCalibrationRun:
        argv = tuple(self._command(plan, self._launch()))
        process = await self._spawn(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            # Standard error is the service's own, so what the child says
            # about a load lands in the same journal.
            stdout=asyncio.subprocess.PIPE,
        )
        return ChildCalibrationRun(process)


__all__ = [
    "ChildCalibrationRun",
    "ChildProcessCalibrationRunner",
    "WorkerLaunch",
    "calibration_command",
]
