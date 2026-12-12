"""Plan one workload's calibration from what this runtime has installed (OMNI-0706).

A plan names the corpus, its digest, the installed models the workload can
select, the render node the workload runs on and the GPU lease. It reads files
and nothing more: no model is opened here.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

from .benchmark import cases as case_files
from .calibration import CalibrationError, CalibrationModel, CalibrationPlan


class RuntimeCalibrationPlanner:
    """:class:`omnitensor.calibration.CalibrationPlanner` over the installed runtime."""

    def __init__(
        self,
        *,
        selectable_models: Callable[[str], Sequence[str]],
        model_file: Callable[[str], Path],
        render_node: Callable[[str], Path | None],
        lease: Callable[[Path], Path],
        case_root: Callable[[], Path] = case_files.case_root,
    ) -> None:
        self._selectable_models = selectable_models
        self._model_file = model_file
        self._render_node = render_node
        self._lease = lease
        self._case_root = case_root

    def plan(self, workload_id: str) -> CalibrationPlan:
        root = Path(self._case_root())
        corpus = root / f"{workload_id}.json"
        try:
            digest = hashlib.sha256(corpus.read_bytes()).hexdigest()
        except OSError as error:
            raise CalibrationError(
                "calibration-corpus-missing", f"{workload_id} has no evaluation corpus"
            ) from error
        try:
            cases = case_files.load(workload_id, root)
        except case_files.CaseError as error:
            raise CalibrationError("calibration-corpus-invalid", str(error)) from error
        models = []
        for model_id in self._selectable_models(workload_id):
            try:
                models.append(CalibrationModel(model_id, Path(self._model_file(model_id))))
            except (OSError, ValueError):
                continue  # not installed: there is nothing of it to measure
        if not models:
            raise CalibrationError(
                "calibration-no-model", f"{workload_id} has no installed model it can select"
            )
        node = self._render_node(workload_id)
        if node is None:
            raise CalibrationError("calibration-no-gpu", f"{workload_id} has no GPU to run on")
        return CalibrationPlan(
            workload_id, tuple(models), corpus, digest, len(cases), Path(node), self._lease(node)
        )


__all__ = ["RuntimeCalibrationPlanner"]
