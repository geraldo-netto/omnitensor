"""Model calibration: measure every model a workload can select (OMNI-0706).

Calibration runs one workload's evaluation corpus on each installed model the
workload can choose, one model at a time, and keeps what each scored and how
long a case took, so a client can rank the models by measured accuracy.

Three owner rules shape it:

- **No model is ever loaded in this process.** A GPU fault during a load can
  take its process down, and this process is the service. The measurement runs
  in a child the runtime starts the way it starts a plugin worker; this module
  only plans it, follows its events and keeps its results.
- **One workload at a time, and nobody is refused.** A second request while
  one runs is queued and starts when the first ends.
- **Nothing measured is lost.** Each model's result is stored the moment the
  child reports it, so a calibration cancelled after three models keeps three.
  A cancel stops after the case in hand; asking again stops the child at once.

There is no output cap and no per-case timeout: a slow case is still a case.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol, runtime_checkable

from .atomicio import write_json_atomic
from .model_ranking import Measurement, rank_models
from .stable_error import StableError

LOGGER = logging.getLogger(__name__)
CALIBRATION_STORE_VERSION = 1


class CalibrationError(StableError, ValueError):
    """A workload that cannot be calibrated, with a stable code and a reason."""


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """One model's measurement on one workload's corpus."""

    model_id: str
    correct_cases: int
    case_count: int
    rules_score: float
    seconds_per_case: float
    corpus_sha256: str
    measured_at_ms: int
    failure: str | None = None

    def document(self) -> dict:
        return {
            "modelId": self.model_id,
            "correctCases": self.correct_cases,
            "caseCount": self.case_count,
            "rulesScore": self.rules_score,
            "secondsPerCase": self.seconds_per_case,
            "corpusSha256": self.corpus_sha256,
            "measuredAt": self.measured_at_ms,
            "failure": self.failure,
        }

    @classmethod
    def from_document(cls, document: Mapping[str, object]) -> CalibrationResult:
        return cls(
            str(document["modelId"]),
            int(document["correctCases"]),
            int(document["caseCount"]),
            float(document["rulesScore"]),
            float(document["secondsPerCase"]),
            str(document["corpusSha256"]),
            int(document["measuredAt"]),
            None if document.get("failure") is None else str(document["failure"]),
        )


@dataclass(frozen=True, slots=True)
class CalibrationModel:
    """One installed model the workload can select, and the file that is it."""

    model_id: str
    path: Path


@dataclass(frozen=True, slots=True)
class CalibrationPlan:
    """Everything the child needs to measure one workload."""

    workload_id: str
    models: tuple[CalibrationModel, ...]
    corpus: Path
    corpus_sha256: str
    case_count: int
    render_node: Path
    lease: Path


class CalibrationPlanner(Protocol):
    def plan(self, workload_id: str) -> CalibrationPlan:
        """The plan for one workload, or :class:`CalibrationError`."""


@runtime_checkable
class CalibrationRun(Protocol):
    """One running child, as this module drives it."""

    def events(self) -> AsyncIterator[dict]:
        """Each event the child reports, in order, until it exits."""

    def stop(self) -> None:
        """Ask the child to stop after the case in hand."""

    def kill(self) -> None:
        """Stop the child at once."""


class CalibrationRunner(Protocol):
    async def start(self, plan: CalibrationPlan) -> CalibrationRun:
        """Start the child that measures ``plan``."""


class CalibrationStore:
    """Every workload's last measurement of each model, in the runtime state."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._results: dict[str, dict[str, CalibrationResult]] = self._read()

    def _read(self) -> dict[str, dict[str, CalibrationResult]]:
        try:
            document = json.loads(self._path.read_bytes())
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as error:
            # Kept, never overwritten: a store this runtime cannot read is a
            # person's measurements, and the next record would erase them.
            raise CalibrationError(
                "calibration-store-unreadable", f"{self._path} cannot be read"
            ) from error
        if not isinstance(document, dict) or document.get("version") != CALIBRATION_STORE_VERSION:
            raise CalibrationError("calibration-store-unreadable", f"{self._path} is not a store")
        try:
            return {
                workload: {
                    item["modelId"]: CalibrationResult.from_document(item) for item in results
                }
                for workload, results in document["results"].items()
            }
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise CalibrationError(
                "calibration-store-unreadable", f"{self._path} holds an invalid result"
            ) from error

    def record(self, workload_id: str, result: CalibrationResult) -> None:
        """Keep ``result`` as this model's measurement for the workload."""
        self._results.setdefault(workload_id, {})[result.model_id] = result
        write_json_atomic(
            self._path,
            {"version": CALIBRATION_STORE_VERSION, "results": self.documents()},
            prefix=".calibrations-",
        )

    def disqualified(self, workload_id: str, model_id: str) -> bool:
        """Whether this model has a stored failure on this workload."""
        result = self._results.get(workload_id, {}).get(model_id)
        return result is not None and result.failure is not None

    def rankings(
        self, candidates: Callable[[str], Sequence[str]] = lambda _workload: ()
    ) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
        """Each workload's models in the runtime's order, and those not fit for it.

        One order for every client (OMNI-0715): :func:`rank_models`. A model
        that failed on one workload is not fit for that workload only.
        ``candidates`` names the models a workload can select, so those with no
        measurement are listed last, marked as not measured.
        """
        ranked: dict[str, list[dict]] = {}
        unfit: dict[str, list[dict]] = {}
        for workload, results in sorted(self._results.items()):
            ranking = rank_models(
                (
                    Measurement(
                        result.model_id,
                        result.correct_cases,
                        result.case_count,
                        result.rules_score,
                        result.seconds_per_case,
                        result.failure,
                    )
                    for result in results.values()
                ),
                candidates(workload),
            )
            ranked[workload] = [
                {"rank": item.rank, "modelId": item.model_id, "measured": item.measured}
                for item in ranking.ranked
            ]
            unfit[workload] = [
                {"modelId": model_id, "reason": reason} for model_id, reason in ranking.not_fit
            ]
        return ranked, unfit

    def documents(self) -> dict[str, list[dict]]:
        return {
            workload: [results[model].document() for model in sorted(results)]
            for workload, results in sorted(self._results.items())
        }


@dataclass(slots=True)
class _Active:
    workload_id: str
    model_count: int
    case_count: int
    state: str = "running"
    model_id: str | None = None
    model_index: int = 0
    cases_done: int = 0
    run: CalibrationRun | None = field(default=None, repr=False)

    def document(self) -> dict:
        return {
            "workloadId": self.workload_id,
            "state": self.state,
            "modelId": self.model_id,
            "modelIndex": self.model_index,
            "modelCount": self.model_count,
            "casesDone": self.cases_done,
            "caseCount": self.case_count,
        }


class CalibrationService:
    """The queue of workloads to calibrate, the one that runs, and its results."""

    def __init__(
        self,
        planner: CalibrationPlanner,
        runner: CalibrationRunner,
        store: CalibrationStore,
        *,
        changed: Callable[[], None] = lambda: None,
        candidates: Callable[[str], Sequence[str]] = lambda _workload: (),
        clock_ms: Callable[[], int] = lambda: max(1, int(time.time() * 1000)),
    ) -> None:
        self._planner = planner
        self._runner = runner
        self._store = store
        self._changed = changed
        self._candidates = candidates
        self._clock_ms = clock_ms
        self._queue: deque[str] = deque()
        self._active: _Active | None = None
        self._task: asyncio.Task | None = None

    def bind_changes(self, changed: Callable[[], None]) -> None:
        self._changed = changed

    def request(self, workload_id: str) -> tuple[str, str | None]:
        """Start or queue one workload: ``(status, detail)``."""
        if self._active is not None and self._active.workload_id == workload_id:
            return "running", None
        if workload_id in self._queue:
            return "queued", None
        try:
            self._planner.plan(workload_id)
        except CalibrationError as error:
            return "not-calibratable", error.detail
        self._queue.append(workload_id)
        self._start_next()
        self._changed()
        if self._active is not None and self._active.workload_id == workload_id:
            return "running", None
        return "queued", None

    def cancel(self, workload_id: str) -> str:
        """Withdraw a queued workload, or stop the running one."""
        if workload_id in self._queue:
            self._queue.remove(workload_id)
            self._changed()
            return "cancelled"
        active = self._active
        if active is None or active.workload_id != workload_id:
            return "not-calibrating"
        if active.state == "running":
            active.state = "cancelling"
            if active.run is not None:
                active.run.stop()
            self._changed()
            return "cancelling"
        active.state = "stopping"
        if active.run is not None:
            active.run.kill()
        self._changed()
        return "stopping"

    def document(self) -> dict:
        rankings, not_fit = self._store.rankings(self._candidates)
        return {
            "active": None if self._active is None else self._active.document(),
            "queued": list(self._queue),
            "results": self._store.documents(),
            "rankings": rankings,
            "notFit": not_fit,
        }

    async def stop(self) -> None:
        """Stop the child at once and drop the queue: the service is going."""
        self._queue.clear()
        if self._active is not None and self._active.run is not None:
            self._active.run.kill()
        task = self._task
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def _start_next(self) -> None:
        """Make the head of the queue the active calibration, when none runs."""
        if self._active is not None or not self._queue:
            return
        active = _Active(self._queue.popleft(), 1, 0)
        self._active = active
        self._task = asyncio.get_running_loop().create_task(
            self._run(active), name="omnitensor-calibration"
        )

    async def _run(self, active: _Active) -> None:
        try:
            await self._calibrate(active)
        except asyncio.CancelledError:
            raise
        except Exception:  # a failed child ends one run, never the queue
            LOGGER.exception("calibration of %s ended in an error", active.workload_id)
        finally:
            self._active = None
            self._task = None
            if self._queue:
                self._start_next()
            self._changed()

    async def _calibrate(self, active: _Active) -> None:
        plan = self._planner.plan(active.workload_id)
        # A model that failed or looped on this workload is never run on it
        # again (OMNI-0714): what it did is its result, kept as it stands.
        plan = replace(
            plan,
            models=tuple(
                model
                for model in plan.models
                if not self._store.disqualified(active.workload_id, model.model_id)
            ),
        )
        if not plan.models:
            return
        active.model_count = len(plan.models)
        active.case_count = plan.case_count
        active.run = await self._runner.start(plan)
        # A cancel that arrived while the child was starting still counts.
        if active.state == "cancelling":
            active.run.stop()
        elif active.state == "stopping":
            active.run.kill()
        self._changed()
        async for event in active.run.events():
            self._apply(active.workload_id, plan, active, event)

    def _apply(self, workload_id: str, plan: CalibrationPlan, active: _Active, event) -> None:
        kind = event.get("event") if isinstance(event, dict) else None
        if kind == "model":
            active.model_id = str(event["modelId"])
            active.model_index = int(event["index"])
            active.cases_done = 0
        elif kind == "case":
            active.cases_done = int(event["done"])
        elif kind == "result":
            self._store.record(
                workload_id,
                CalibrationResult(
                    str(event["modelId"]),
                    int(event.get("correct", 0)),
                    int(event.get("total", plan.case_count)),
                    float(event.get("rulesScore", 0.0)),
                    float(event.get("secondsPerCase", 0.0)),
                    plan.corpus_sha256,
                    self._clock_ms(),
                    event.get("failure") or None,
                ),
            )
        else:
            LOGGER.warning("calibration child sent an event this runtime does not read")
            return
        self._changed()


__all__ = [
    "CalibrationError",
    "CalibrationModel",
    "CalibrationPlan",
    "CalibrationPlanner",
    "CalibrationResult",
    "CalibrationRun",
    "CalibrationRunner",
    "CalibrationService",
    "CalibrationStore",
]
