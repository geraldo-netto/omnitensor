"""A benchmark run that fails must still give the card back.

The runtime holds VRAM and a cross-worker lease from `load()` until
`terminate()`. `measure()` treats one model failing as a result and moves on to
the next model, so any failure between the two — a device confirmation, an
unreadable case file, a case run that raises — used to leave the previous model
resident and the lease held while the next `load()` started.
"""

from __future__ import annotations

import os
import sys
import types

import pytest

from omnitensor.benchmark import bench_cli, harness, prompt_trial
from omnitensor.benchmark.vulkan_devices import DeviceError, VulkanDevice

DEVICE = VulkanDevice(
    index=1, name="AMD Radeon RX 6600 XT", integrated=False, device_id="gpu-renderD128"
)


class Report:
    accelerator_layers = 33
    total_model_layers = 33
    device = "AMD Radeon RX 6600 XT"


class FakeRuntime:
    """Records what a real `LlamaVulkanRuntime` would have held and released."""

    def __init__(self, store, lease_path):
        self.terminated: list[str] = []
        self.physical_device = DEVICE.name

    async def load(self, paths, lane):
        assert lane == "gpu"
        return Report()

    async def terminate(self, request_id: str) -> None:
        self.terminated.append(request_id)


@pytest.fixture
def provider(monkeypatch):
    """Stand in for the optional provider distribution, which is not installed."""
    built: list[FakeRuntime] = []

    def make(store, lease_path, **options):
        runtime = FakeRuntime(store, lease_path)
        runtime.prompting = options.get("prompting")
        runtime.card = options["card"]
        built.append(runtime)
        return runtime

    runtime_module = types.ModuleType("omnitensor_vulkan_runtime.runtime")
    runtime_module.MAX_RUNTIME_CONTEXT_TOKENS = 32_768
    runtime_module.LlamaVulkanRuntime = make
    package = types.ModuleType("omnitensor_vulkan_runtime")
    package.runtime = runtime_module
    package.workload_tasks = lambda: {"event-extraction": object, "selected-text-tools": object}
    package.workload_prompting = lambda workload: workload
    monkeypatch.setitem(sys.modules, "omnitensor_vulkan_runtime", package)
    monkeypatch.setitem(sys.modules, "omnitensor_vulkan_runtime.runtime", runtime_module)
    return built


def test_a_refused_device_confirmation_still_releases_the_model(provider, monkeypatch, tmp_path):

    def refuse(device, answered):
        raise DeviceError("asked for the integrated card, the discrete one answered")

    monkeypatch.setattr(harness, "confirm", refuse)

    with pytest.raises(DeviceError):
        bench_cli.run_model(
            "qwen3-8b-q4-k-m",
            tmp_path / "m.gguf",
            ("event-extraction",),
            case_root=tmp_path,
            device=DEVICE,
            lease_root=tmp_path / "leases",
            say=lambda _message: None,
        )

    assert [runtime.terminated for runtime in provider] == [["__startup__"]]


def test_unreadable_cases_still_release_the_model(provider, monkeypatch, tmp_path):
    monkeypatch.setattr(harness, "confirm", lambda device, answered: None)
    monkeypatch.setattr(bench_cli, "tasks", lambda: {"event-extraction": object})

    def unreadable(workload, root):
        raise OSError("cases are gone")

    monkeypatch.setattr(bench_cli.case_files, "load", unreadable)

    with pytest.raises(OSError, match="cases are gone"):
        bench_cli.run_model(
            "qwen3-8b-q4-k-m",
            tmp_path / "m.gguf",
            ("event-extraction",),
            case_root=tmp_path,
            device=DEVICE,
            lease_root=tmp_path / "leases",
            say=lambda _message: None,
        )

    assert [runtime.terminated for runtime in provider] == [["__startup__"]]


def test_a_prompt_trial_that_fails_still_releases_the_model(provider, monkeypatch, tmp_path):
    monkeypatch.setattr(
        prompt_trial, "model_path", lambda root, model_id, library: tmp_path / "m.gguf"
    )
    monkeypatch.setattr(harness, "confirm", lambda device, answered: None)

    def unreadable(workload, root):
        raise OSError("cases are gone")

    monkeypatch.setattr(prompt_trial.case_files, "load", unreadable)

    with pytest.raises(OSError, match="cases are gone"):
        prompt_trial.trial(
            "event-extraction",
            object(),
            model_id="qwen3-4b-q4-k-m",
            device=DEVICE,
            artifact_root=tmp_path,
            libraries=(),
            case_root=tmp_path,
            lease_root=tmp_path / "leases",
            answerable_only=False,
            say=lambda _message: None,
        )

    assert [runtime.terminated for runtime in provider] == [["__startup__"]]


def test_omni_0672_each_workload_runs_with_its_own_production_prompting(
    provider, monkeypatch, tmp_path
):
    monkeypatch.setattr(harness, "confirm", lambda *_args: None)
    monkeypatch.setattr(bench_cli.case_files, "load", lambda *_args: ())
    workloads = ("event-extraction", "selected-text-tools")
    bench_cli.run_model(
        "model",
        tmp_path / "model.gguf",
        workloads,
        case_root=tmp_path,
        device=DEVICE,
        lease_root=tmp_path,
        say=lambda _message: None,
    )
    assert [runtime.prompting for runtime in provider] == list(workloads)


def test_prompt_trial_runs_cases_with_the_selected_workload_policy(provider, monkeypatch, tmp_path):
    monkeypatch.setattr(prompt_trial, "model_path", lambda *_args: tmp_path / "model.gguf")
    monkeypatch.setattr(harness, "confirm", lambda *_args: None)
    monkeypatch.setattr(prompt_trial.case_files, "load", lambda *_args: ())
    run = prompt_trial.trial(
        "event-extraction",
        object(),
        model_id="model",
        device=DEVICE,
        artifact_root=tmp_path,
        libraries=(),
        case_root=tmp_path,
        lease_root=tmp_path,
        answerable_only=True,
        say=lambda _message: None,
    )
    assert run.outcomes == ()
    assert provider[0].prompting == "event-extraction"


def test_omni_0692_the_runtime_is_handed_the_card_the_benchmark_confirmed(
    provider, monkeypatch, tmp_path
):
    """The runtime loads on the card it is handed and refuses any other; the
    benchmark hands it its own, so `--gpu-device` is what the policy lookup
    inside a worker would otherwise have overridden."""
    monkeypatch.setattr(harness, "confirm", lambda *_args: None)
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "set-by-the-test")

    with harness.loaded_model(
        tmp_path / "model.gguf", DEVICE, lease=tmp_path / "card.lease", workload="event-extraction"
    ):
        pass

    assert provider[0].card() is DEVICE
    assert os.environ["GGML_VK_VISIBLE_DEVICES"] == str(DEVICE.index)
