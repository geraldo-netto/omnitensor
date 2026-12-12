"""The one order in which a workload's models are ranked (OMNI-0715).

Accuracy first, performance second, and nothing else, so the order can be
computed by anyone and means the same everywhere:

1. only fit models are ranked: a model that answered every case. A model that
   did not is listed apart with the reason, for that workload only; it still
   ranks on every workload where it was fit;
2. correct cases over total cases, higher first, as an exact fraction;
3. the rules score, higher first;
4. mean seconds per case, lower first;
5. the model id, so equal results still order the same way every time.

A model with no measurement on the workload is listed after every measured
model, ordered by model id, with ``measured`` false: its place says nothing
about its accuracy. Accuracy is never weighed against speed.

Calibration and the benchmark comparison both rank through :func:`rank_models`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class Measurement:
    """What one model scored on one workload, and whether it is fit for it.

    ``unfit`` is the reason the model is not fit for the workload, or ``None``
    when it answered every case.
    """

    model_id: str
    correct: int
    cases: int
    rules_score: float
    seconds_per_case: float
    unfit: str | None = None


@dataclass(frozen=True, slots=True)
class RankedModel:
    """One line of a workload's ranking. An unmeasured model carries no figures."""

    rank: int
    model_id: str
    measured: bool
    correct: int | None = None
    cases: int | None = None
    rules_score: float | None = None
    seconds_per_case: float | None = None


@dataclass(frozen=True, slots=True)
class Ranking:
    """A workload's models in the runtime's order, and the ones not fit for it."""

    ranked: tuple[RankedModel, ...]
    not_fit: tuple[tuple[str, str], ...]


def _order(measurement: Measurement) -> tuple:
    accuracy = (
        Fraction(measurement.correct, measurement.cases) if measurement.cases else Fraction(0)
    )
    return (
        -accuracy,
        -measurement.rules_score,
        measurement.seconds_per_case,
        measurement.model_id,
    )


def rank_models(measurements: Iterable[Measurement], unmeasured: Iterable[str] = ()) -> Ranking:
    """Rank one workload's models.

    ``unmeasured`` are the models the workload can select that have no
    measurement; a model that has one (fit or not) is never listed there.
    """
    measured = list(measurements)
    fit = sorted((item for item in measured if item.unfit is None), key=_order)
    not_fit = tuple(
        (item.model_id, item.unfit)
        for item in sorted(measured, key=lambda item: item.model_id)
        if item.unfit is not None
    )
    known = {item.model_id for item in measured}
    waiting = sorted(set(unmeasured) - known)
    ranked = [
        RankedModel(
            index,
            item.model_id,
            True,
            item.correct,
            item.cases,
            item.rules_score,
            item.seconds_per_case,
        )
        for index, item in enumerate(fit, start=1)
    ]
    ranked.extend(
        RankedModel(index, model_id, False)
        for index, model_id in enumerate(waiting, start=len(ranked) + 1)
    )
    return Ranking(tuple(ranked), not_fit)


__all__ = ["Measurement", "RankedModel", "Ranking", "rank_models"]
