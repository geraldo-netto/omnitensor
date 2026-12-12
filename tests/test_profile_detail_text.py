"""Profile detail text is a sentence for a person (OMNI-0683).

Clients draw `detail` as published, so "Serving on gpu", "Ready on gpu; no
model bundled" and "gpu: <reason>" reached the Workloads rows as written —
routing-table keys and implementation notes. These hold the wording each
status now publishes.
"""

from __future__ import annotations

import pytest
from conftest import sample_manifest

from omnitensor.executors.base import Availability, InferenceResult
from omnitensor.profile_selection import plugin_profile_status, profile_status
from omnitensor.registry import Workload
from omnitensor.state import PolicyState, ProfilePolicy

MODEL = {
    "id": "sample-model",
    "version": "1.0.0",
    "format": "ncnn",
    "sha256": "a" * 64,
}


class _Ready:
    backend = "gpu"
    model_formats = frozenset({"ncnn"})

    def availability(self):
        return Availability(True)

    def run(self, model_path, inputs):
        return InferenceResult(outputs=[], duration_ms=0.0)


def _workload(model=MODEL):
    manifest = sample_manifest(accelerator="gpu", acceleratorPreference=["gpu"], model=model)
    if model is None:
        manifest["plugin"]["artifacts"] = []
    return Workload(id=manifest["id"], manifest=manifest)


def _status(workload, running=0, **options):
    return profile_status(
        workload,
        {"gpu": _Ready()},
        {"queued": 0, "running": running},
        PolicyState(),
        **options,
    )


@pytest.mark.parametrize(
    ("running", "detail"), [(0, "Ready on the GPU"), (1, "Running on the GPU")]
)
def test_a_serving_profile_says_where_it_runs(running, detail):
    assert _status(_workload(), running)["detail"] == detail


def test_a_profile_without_a_model_says_so_plainly():
    entry = _status(_workload(model=None))

    assert entry["detail"] == "Ready, but no model is installed"
    assert entry["reason"] == "no-model"


def test_a_missing_artifact_says_it_cannot_run_and_why():
    entry = _status(_workload(), artifact_ready=lambda _workload: (False, "weights are missing"))

    assert entry["detail"] == "Cannot run on the GPU: weights are missing"


def test_a_degraded_lane_says_it_stopped_taking_work():
    entry = profile_status(
        _workload(),
        {"gpu": _Ready()},
        {"queued": 0, "running": 0},
        PolicyState(),
        degraded={"gpu": "ZeroDivisionError"},
    )

    assert entry["detail"] == "Stopped taking work on the GPU: ZeroDivisionError"


def test_a_plugin_profile_reads_as_a_sentence_idle_and_running():
    policy = PolicyState(profiles={"plugin": ProfilePolicy(enabled=True, weight=3)})

    idle = plugin_profile_status("plugin", {"queued": 0, "running": 0}, policy)
    busy = plugin_profile_status("plugin", {"queued": 2, "running": 1}, policy)

    assert idle["detail"] == "Ready; starts when asked"
    assert busy["detail"] == "Running; 2 more waiting at weight 3"


@pytest.mark.parametrize("backend", ["gpu", "npu", "tpu"])
def test_no_detail_carries_a_bare_routing_key(backend):
    from omnitensor.profile_selection import _accelerator

    assert _accelerator(backend) == f"the {backend.upper()}"
    assert _accelerator("fpga") == "fpga"
