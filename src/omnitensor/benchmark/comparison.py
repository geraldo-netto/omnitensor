"""The benchmark comparison's ranking, from the same function calibration uses (OMNI-0715)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..model_ranking import Measurement, rank_models


def _unfit(run: Mapping, workload_cases: int) -> str | None:
    """Why this run does not make its model fit for the workload, or ``None``.

    Fit means the run answered every case: no error, nothing excluded or
    stopped, and the workload's full case count.
    """
    if not run.get("usableForSelection"):
        return str(run.get("exclusion") or "the run is not usable for selection")
    if run.get("errors"):
        return f"{run['errors']} case(s) ended in an error"
    if int(run.get("cases") or 0) < workload_cases:
        return f"answered {run.get('cases') or 0} of the workload's {workload_cases} cases" + (
            f": {run['note']}" if run.get("note") else ""
        )
    return None


def _newest(runs: Sequence[Mapping]) -> dict[str, Mapping]:
    """Each model's newest usable run, or its newest run when none was usable."""
    chosen: dict[str, Mapping] = {}
    for run in runs:  # the file records runs oldest first
        held = chosen.get(run["modelId"])
        if held is None or run.get("usableForSelection") or not held.get("usableForSelection"):
            chosen[run["modelId"]] = run
    return chosen


def rank_runs(runs: Sequence[Mapping], installed: Mapping[str, Sequence[str]]) -> dict:
    """Rank each workload's models from the comparison's run records.

    ``installed`` is the models each workload can select; those with no run are
    listed last as not measured. The result has the comparison file's
    ``ranking`` and ``notFit`` shape.
    """
    ranking: dict[str, list[dict]] = {}
    not_fit: dict[str, list[dict]] = {}
    for workload in sorted(installed):
        newest = _newest([run for run in runs if run["workload"] == workload])
        workload_cases = max((int(run.get("cases") or 0) for run in newest.values()), default=0)
        measurements = [
            Measurement(
                run["modelId"],
                int(run.get("correct") or 0),
                int(run.get("cases") or 0),
                float(run.get("rulesScore") or 0.0),
                float(run["secondsPerCase"]) if run.get("secondsPerCase") is not None else 0.0,
                _unfit(run, workload_cases),
            )
            for run in newest.values()
        ]
        ranked = rank_models(measurements, installed[workload])
        ranking[workload] = [
            {
                "rank": item.rank,
                "modelId": item.model_id,
                "measured": item.measured,
                "correct": item.correct,
                "cases": item.cases,
                "rulesScore": item.rules_score,
                "secondsPerCase": item.seconds_per_case,
            }
            for item in ranked.ranked
        ]
        not_fit[workload] = [
            {"modelId": model_id, "reason": reason} for model_id, reason in ranked.not_fit
        ]
    return {"ranking": ranking, "notFit": not_fit}


__all__ = ["rank_runs"]
