"""The child process that measures one workload's models (OMNI-0706).

The service never loads a model in its own process: a GPU fault during a load
can take the process down with it. It starts this module instead, the way it
starts a plugin worker — inside the same sandbox, with only the workload's
chosen render node mounted and the runtime's GPU lease bound in — and reads
what it reports.

The protocol is one JSON object per line on standard output:

- ``{"event": "model", "modelId": ..., "index": n}`` when model ``n`` (from 1)
  starts loading;
- ``{"event": "case", "modelId": ..., "done": k, "total": t}`` after each case;
- ``{"event": "result", "modelId": ..., "correct": c, "total": t,
  "rulesScore": r, "secondsPerCase": s, "failure": null}`` when a model has run
  the whole corpus, or with ``failure`` set when it could not be measured.

A line ``stop`` on standard input stops the run after the case in hand; the
model it interrupted reports no result, because part of a corpus is not a
measurement of the model. Every case runs to its end: there is no per-case
timeout and no output cap. The one exception is a disqualification, not a
limit (OMNI-0714): a case judged not to end (:mod:`.endless`) stops that model
and reports it with ``failure`` set, so it is not fit for this workload and its
remaining cases are never run. The card is chosen by the sandbox, never by name or
index: only the workload's render node is visible here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager
from pathlib import Path

from . import cases as case_files
from .endless import EndlessGenerationWatch
from .harness import SilentProgress, asyncio_run, loaded_model, run_case
from .scoring import Tally

STOP_LINE = "stop"


def calibrate(
    models: Sequence[tuple[str, Path]],
    cases: Sequence[case_files.Case],
    *,
    load: Callable[[Path], AbstractContextManager],
    task_factory: Callable[[], object],
    emit: Callable[[dict], None],
    stopped: Callable[[], bool],
) -> None:
    """Measure each model on every case, one model at a time."""
    for index, (model_id, path) in enumerate(models, start=1):
        if stopped():
            return
        emit({"event": "model", "modelId": model_id, "index": index})
        outcomes = []
        endless = None
        try:
            with load(path) as loaded:
                for case in cases:
                    if stopped():
                        return
                    watch = EndlessGenerationWatch(
                        [o.timing.seconds for o in outcomes if not o.error]
                    )
                    loaded.runtime.stream_observer = watch.observe
                    try:
                        outcome = asyncio_run(
                            run_case(
                                loaded.runtime,
                                task_factory(),
                                case,
                                loaded.store,
                                progress=SilentProgress(),
                                cancellation=watch,
                            )
                        )
                    finally:
                        loaded.runtime.stream_observer = None
                    if watch.verdict is not None:
                        # Not fit for this workload: stop this model here and
                        # never run its remaining cases (OMNI-0714).
                        endless = f"generation does not end on {case.id}: {watch.verdict}"
                        break
                    outcomes.append(outcome)
                    emit(
                        {
                            "event": "case",
                            "modelId": model_id,
                            "done": len(outcomes),
                            "total": len(cases),
                        }
                    )
        except Exception as failure:  # one model failing is its result  # noqa: BLE001
            emit(_failed(model_id, len(cases), f"{type(failure).__name__}: {failure}"))
            continue
        if endless is not None:
            emit(_failed(model_id, len(cases), endless, outcomes))
            continue
        emit(_measured(model_id, outcomes))


def _measured(model_id: str, outcomes: Sequence) -> dict:
    tally = Tally(tuple(outcome.judgement for outcome in outcomes))
    seconds = [outcome.timing.seconds for outcome in outcomes]
    errored = [outcome for outcome in outcomes if outcome.error]
    return {
        "event": "result",
        "modelId": model_id,
        "correct": tally.correct,
        "total": tally.total,
        "rulesScore": tally.rule_score,
        "secondsPerCase": sum(seconds) / len(seconds) if seconds else 0.0,
        # Fit means every case was answered: one that ended in an error is not.
        "failure": (
            f"{len(errored)} case(s) ended in an error, first {errored[0].case_id}: "
            f"{errored[0].error}"
            if errored
            else None
        ),
    }


def _failed(model_id: str, total: int, failure: str, outcomes: Sequence = ()) -> dict:
    """A model that produced no usable measurement, with what it did finish."""
    tally = Tally(tuple(outcome.judgement for outcome in outcomes))
    seconds = [outcome.timing.seconds for outcome in outcomes]
    return {
        "event": "result",
        "modelId": model_id,
        "correct": tally.correct,
        "total": total,
        "rulesScore": tally.rule_score if outcomes else 0.0,
        "secondsPerCase": sum(seconds) / len(seconds) if seconds else 0.0,
        "failure": failure or "the model could not be measured",
    }


def watch_for_stop(lines: Iterable[str], stop: threading.Event) -> None:
    """Set ``stop`` when the service asks, or when it goes away."""
    for line in lines:
        if line.strip() == STOP_LINE:
            break
    stop.set()


def _model(value: str) -> tuple[str, Path]:
    model_id, separator, path = value.partition("=")
    if not separator or not model_id or not path:
        raise argparse.ArgumentTypeError("a model is MODEL_ID=PATH")
    return model_id, Path(path)


def parser() -> argparse.ArgumentParser:
    built = argparse.ArgumentParser(prog="omnitensor-calibration-worker")
    built.add_argument("--workload", required=True)
    built.add_argument("--cases-root", type=Path, required=True)
    built.add_argument("--lease", type=Path, required=True)
    built.add_argument("--model", type=_model, action="append", required=True)
    return built


def main(argv: Sequence[str] | None = None, *, stdin=None, stdout_fd: int = 1) -> int:
    arguments = parser().parse_args(argv)
    # Events go to a copy of standard output, and standard output itself is
    # pointed at standard error, so a native library that prints cannot put a
    # line into the protocol.
    events = os.fdopen(os.dup(stdout_fd), "w", encoding="utf-8", buffering=1)
    os.dup2(2, stdout_fd)
    stop = threading.Event()
    threading.Thread(target=watch_for_stop, args=(stdin or sys.stdin, stop), daemon=True).start()

    from ..gpu_choice import ggml_workload_device  # noqa: PLC0415 - needs the sandbox's card
    from .bench_cli import tasks  # noqa: PLC0415 - the provider is optional

    device = ggml_workload_device()
    task_factory = tasks()[arguments.workload]
    cases = case_files.load(arguments.workload, arguments.cases_root)

    def emit(event: dict) -> None:
        events.write(json.dumps(event, separators=(",", ":")) + "\n")

    calibrate(
        arguments.model,
        cases,
        load=lambda path: loaded_model(
            path, device, lease=arguments.lease, workload=arguments.workload
        ),
        task_factory=task_factory,
        emit=emit,
        stopped=stop.is_set,
    )
    events.close()
    return 0


if __name__ == "__main__":  # pragma: no cover - the service starts it as a module
    raise SystemExit(main())
