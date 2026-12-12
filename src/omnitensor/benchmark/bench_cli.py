"""Run the labelled cases against models, and write down what happened.

    python -m omnitensor.benchmark.bench_cli --models qwen3-8b-q4-k-m,qwen3-4b-q4-k-m

Cases are grouped by model and workload. Each workload uses its production
prompt policy and gives the GPU lease back after each generation. Results are written
after each workload finishes, retaining completed trials if a later load or generation fails.

It changes nothing. No policy is written, no receipt is touched, no default
moves — this exists to learn the tradeoff, and deciding on it is a separate
act with its own commit.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from .. import paths
from ..fit import device_memory, estimate, gibibytes, verdict
from ..gguf import GgufError, read_shape
from ..model_library import ModelLibraryError, library_model, library_root
from . import cases as case_files
from .harness import (
    NoCancellation,
    Run,
    asyncio_run,
    case_line,
    loaded_model,
    run_cases,
)
from .report import write_results
from .vulkan_devices import DeviceError, VulkanDevice
from .vulkan_devices import devices as vulkan_devices
from .vulkan_devices import preferred as preferred_device
from .vulkan_devices import select as select_device

DEFAULT_ARTIFACT_ROOT = Path(paths.ARTIFACT_ROOT).expanduser()
DEFAULT_LEASE_ROOT = paths.BENCHMARK_LEASE_ROOT

DEFAULT_MODELS = ("qwen3-8b-q4-k-m", "qwen3-4b-q4-k-m")


class DecodeProgress:
    """Count sampled native chunk arrivals in the current sequential benchmark case."""

    def __init__(self, say) -> None:
        self._say = say
        self._case = None
        self._observations = 0

    async def report(self, event) -> None:
        if event.stage != "native-generation" or event.fraction != 0.5:
            return
        if self._case != event.job_id:
            self._case = event.job_id
            self._observations = 0
        self._observations += 1
        self._say(f"  {self._case}: {self._observations} streamed decode observation(s)")


def model_path(
    artifact_root: Path,
    model_id: str,
    library: Path | None,
    *,
    catalogues: Path | None = None,
) -> Path:
    """The one GGUF inside an installed artifact, else the library's verified copy.

    The store wins because it is what a workload would run. A model that is
    only in the library is measured from there, after every byte has been
    compared with the catalogue's pin, so a result names exactly what it
    measured.
    """
    try:
        return _installed_model(artifact_root, model_id)
    except FileNotFoundError:
        if library is None:
            raise
    return library_model(model_id, library, catalogues)


def _installed_model(artifact_root: Path, model_id: str) -> Path:
    found = sorted((artifact_root / model_id).glob("**/*.gguf"))
    readable = []
    for path in found:
        try:
            read_shape(path)
        except (GgufError, OSError):
            continue  # a projector or a sidecar, not the model
        readable.append(path)
    if not readable:
        raise FileNotFoundError(f"no readable model inside {artifact_root / model_id}")
    return readable[0]


def tasks() -> dict:
    """The task factories the provider itself runs, by workload id."""
    from omnitensor_vulkan_runtime import workload_tasks  # noqa: PLC0415 - provider is optional

    return workload_tasks()


def run_model(
    model_id: str,
    path: Path,
    workloads: Sequence[str],
    *,
    case_root: Path,
    device: VulkanDevice,
    lease_root: Path,
    say,
) -> tuple[Run, ...]:
    """Run each workload in a runtime configured like its production worker."""
    every_task = tasks()
    runs = []
    for workload in workloads:
        task_factory = every_task.get(workload)
        if task_factory is None:
            say(f"skipping {workload}: this provider does not run it")
            continue
        with loaded_model(
            path, device, lease_root=lease_root, workload=workload, say=say
        ) as loaded:
            cases = case_files.load(workload, case_root)
            say(f"{model_id} · {workload}: {len(cases)} cases")
            outcomes = asyncio_run(
                run_cases(
                    loaded.runtime,
                    task_factory(),
                    cases,
                    loaded.store,
                    progress=DecodeProgress(say),
                    cancellation=NoCancellation(),
                    on_case=lambda outcome: say(case_line(outcome)),
                )
            )
            run = loaded.run_of(workload, model_id, outcomes)
            tally = run.tally
            say(
                f"{model_id} · {workload}: {tally.correct}/{tally.total} correct "
                f"({tally.accuracy:.0%}), rules {tally.rule_score:.0%}, "
                f"{run.seconds_per_case:.1f}s per case"
            )
            if tally.failures():
                say(f"  what failed: {json.dumps(tally.failures())}")
            runs.append(run)
    return tuple(runs)


def fit_note(model_id: str, path: Path, device: VulkanDevice, say) -> bool:
    """Say whether this is even expected to fit, before spending the minutes.

    Reuses the prober rather than repeating it, and does not refuse on its own
    estimate: the estimate is an estimate, and a load that succeeds where this
    predicted otherwise is a finding worth having.
    """
    try:
        shape = read_shape(path)
    except (GgufError, OSError) as error:
        say(f"cannot read {model_id}: {error}")
        return False
    # sysfs orders render nodes its own way, so the card is found by what it
    # is — integrated or not — rather than by reusing the Vulkan index.
    matching = [
        card
        for card in device_memory()
        if card.capacity_known and card.integrated == device.integrated
    ]
    if len(matching) != 1:
        say(f"cannot tell which render node is {device.name}; proceeding anyway")
        return True
    memory = matching[0]
    answer = verdict(estimate(shape, 32_768), memory)
    say(
        f"{model_id}: {gibibytes(answer.estimate.weight_bytes)} weights + "
        f"{gibibytes(answer.estimate.cache_bytes)} cache at 32,768 tokens against "
        f"{gibibytes(memory.usable_free_bytes)} free on {memory.device_id} — "
        + ("expected to fit" if answer.fits else f"short {gibibytes(answer.short_by_bytes)}")
    )
    return True


def measure(
    models: Sequence[str],
    workloads: Sequence[str],
    *,
    device: VulkanDevice,
    artifact_root: Path,
    library: Path | None,
    case_root: Path,
    result_root: Path,
    lease_root: Path,
    say,
) -> list[Run]:
    """Measure each model and checkpoint completed workloads before the next load."""
    every_run: list[Run] = []
    for model_id in models:
        try:
            path = model_path(artifact_root, model_id, library)
        except (FileNotFoundError, ModelLibraryError) as missing:
            say(f"cannot measure {model_id}: {missing}")
            continue
        if not fit_note(model_id, path, device, say):
            continue
        for workload in workloads:
            try:
                finished = run_model(
                    model_id,
                    path,
                    [workload],
                    case_root=case_root,
                    device=device,
                    lease_root=lease_root,
                    say=say,
                )
            except Exception as failure:  # noqa: BLE001 - record failures and continue other trials
                reason = f"{type(failure).__name__}: {failure}"
                say(f"{model_id}/{workload} could not be measured: {reason}")
                continue
            every_run.extend(finished)
            written = write_results(every_run, result_root)
            say(f"results written to {written}")
    if not every_run:
        write_results(every_run, result_root)
    return every_run


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnitensor-bench",
        description="Accuracy and speed per (workload, model). Changes nothing.",
    )
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--workloads", default="")
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument(
        "--library",
        type=Path,
        default=library_root(),
        help="model library for catalogued models not in the store "
        "(default: $OMNITENSOR_MODEL_LIBRARY)",
    )
    parser.add_argument("--cases", type=Path, default=None)
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument(
        "--lease-root",
        type=Path,
        default=Path(DEFAULT_LEASE_ROOT).expanduser(),
        help="where the per-card GPU lease is taken",
    )
    parser.add_argument(
        "--device",
        default="",
        help=(
            "which card to measure, by name — 'RX 6600' or '610M'. An index still "
            "works and is checked against the list. Default: the first device."
        ),
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="print the Vulkan devices this machine offers, and their indices",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parser().parse_args(argv)

    def say(message: str) -> None:
        # Unbuffered on purpose: this runs for hours and somebody reads the
        # log while it is still going.
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)

    available = vulkan_devices()
    if arguments.list_devices:
        for card in available:
            say(str(card))
        return 0 if available else 1
    try:
        device = (
            select_device(arguments.device, available)
            if arguments.device
            else preferred_device(available)
        )
    except DeviceError as refusal:
        say(str(refusal))
        return 1
    say(f"measuring on {device}")

    models = [name for name in arguments.models.split(",") if name.strip()]
    case_root = arguments.cases or case_files.case_root()
    # Resolved here rather than as an argparse default, so a machine without
    # the corpus is told which directory is missing instead of measuring
    # nothing and reporting success.
    requested = arguments.workloads or ",".join(case_files.available(case_root))
    workloads = [name for name in requested.split(",") if name.strip()]
    say(f"models: {', '.join(models)}")
    say(f"workloads: {', '.join(workloads)}")

    every_run = measure(
        models,
        workloads,
        device=device,
        artifact_root=arguments.artifacts,
        library=arguments.library,
        case_root=case_root,
        result_root=arguments.results or case_files.benchmark_root() / "results",
        lease_root=arguments.lease_root,
        say=say,
    )

    if not every_run:
        say("nothing was measured")
        return 1
    say("done")
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    sys.exit(main())
