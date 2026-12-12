"""Which card a generation model loads on with every card visible (OMNI-0692).

`LlamaVulkanRuntime` loaded with ``main_gpu=0``, an index into ggml's own
device list. Inside the sandbox the service mounts one render node, so that was
the workload's card there; anywhere every card is visible it was whichever card
Vulkan listed first, on this desk the Radeon 610M that drives the monitor. Now
the caller hands the runtime its card: a worker asks the policy (the workload's
pin, else the default a person chose from the client, else a card that drives
no display), the card is made the only one ggml sees, and a load that reports
another card is refused by name.

These fake ncnn, the render nodes, the policy file and llama.cpp; nothing here
opens Vulkan or loads a model.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from types import SimpleNamespace

import pytest
from omnitensor_vulkan_runtime import factories, runtime

from omnitensor import gpu_choice
from omnitensor.discovery import Device
from omnitensor.plugins.event_workload import MemoryFragmentStore
from omnitensor.plugins.generation import ProviderGenerationError

# Vulkan's own order on this desk: the integrated card, which drives the
# monitor, first. Fakes, so the names are test data rather than a choice.
MONITOR = ("AMD Radeon 610M (RADV RAPHAEL_MENDOCINO)", 1, 0x1002, 0x164E)
DISCRETE = ("AMD Radeon RX 6600 XT (RADV NAVI23)", 0, 0x1002, 0x73FF)
LISTED = (MONITOR, DISCRETE)


def _ncnn(cards):
    """A fake ncnn listing ``(name, kind, vendor, device)`` in Vulkan's order."""
    return SimpleNamespace(
        get_gpu_count=lambda: len(cards),
        get_gpu_info=lambda index: SimpleNamespace(
            device_name=lambda: cards[index][0],
            type=lambda: cards[index][1],
            vendor_id=lambda: cards[index][2],
            device_id=lambda: cards[index][3],
        ),
    )


def _node(node, card, *, drives_display):
    return Device(
        id=f"gpu-renderD{node}",
        backend="gpu",
        name="AMD GPU",
        kind="dri",
        vendor=f"0x{card[2]:04x}",
        hardware_id=f"0x{card[3]:04x}",
        drives_display=drives_display,
    )


@pytest.fixture
def desk(monkeypatch, tmp_path):
    """Both cards visible, and the policy file the client writes the default to.

    Returns a function storing a default device the way `set-default-device`
    leaves it there.
    """
    monkeypatch.setitem(sys.modules, "ncnn", _ncnn(LISTED))
    monkeypatch.setattr(
        gpu_choice,
        "detect_gpus",
        lambda _paths: (
            _node(128, DISCRETE, drives_display=False),
            _node(129, MONITOR, drives_display=True),
        ),
    )
    policy = tmp_path / "policy.json"
    monkeypatch.setattr(gpu_choice.paths, "POLICY_PATH", policy)
    monkeypatch.setenv(gpu_choice.GGML_VISIBLE_DEVICES, "set-by-the-test")

    def choose(device_id):
        policy.write_text(json.dumps({"defaultDevices": {"gpu": device_id}}), encoding="utf-8")

    return choose


def _llama(monkeypatch, *, reported=None):
    """A fake llama.cpp that obeys `GGML_VK_VISIBLE_DEVICES` unless told otherwise.

    ``reported`` is the list of device names the load claims instead, as a
    llama.cpp that ignored the variable, or split the model, would.
    """
    seen = {}
    callbacks = {}

    class NativeApi:
        GGML_TYPE_Q8_0 = 8

        @staticmethod
        def llama_log_callback(function):
            return function

        @staticmethod
        def llama_log_set(function, _data):
            callbacks["log"] = function

    class Llama:
        def __init__(self, **kwargs):
            seen["kwargs"] = kwargs
            seen["visible"] = os.environ[gpu_choice.GGML_VISIBLE_DEVICES]
            names = reported or (LISTED[int(seen["visible"])][0],)
            for index, name in enumerate(names):
                line = f"using device Vulkan{index} ({name}) (0000:0{index}:00.0)\n"
                callbacks["log"](0, line.encode(), None)
            callbacks["log"](0, b"offloaded 37/37 layers to GPU\n", None)

        def close(self):
            seen["closed"] = True

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=Llama, llama_cpp=NativeApi))
    return seen


def _worker_runtime(tmp_path):
    """A runtime wired the way the workload factories wire it."""
    lease = tmp_path / "generation.lock"
    lease.touch()
    model = tmp_path / "model.gguf"
    model.touch()
    adapter = runtime.LlamaVulkanRuntime(
        MemoryFragmentStore(), lease, card=gpu_choice.ggml_workload_device
    )
    return adapter, model


def _load(adapter, model):
    return asyncio.run(adapter.load((model,), "gpu"))


def test_with_two_cards_visible_the_load_goes_to_the_policys_card_not_index_0(
    desk, monkeypatch, tmp_path
):
    """No default stored: the runtime's own pick, the card that drives no
    display, which Vulkan lists second. Never device 0 because it is first."""
    seen = _llama(monkeypatch)
    adapter, model = _worker_runtime(tmp_path)

    report = _load(adapter, model)

    assert seen["visible"] == "1"
    assert "main_gpu" not in seen["kwargs"]
    assert adapter.physical_device == DISCRETE[0]
    assert (report.accelerator_layers, report.total_model_layers) == (37, 37)
    asyncio.run(adapter.terminate("__startup__"))


def test_a_changed_default_moves_the_load(desk, monkeypatch, tmp_path):
    """The person picks the other card from the client; the next load follows."""
    desk("gpu-renderD128")
    seen_first = _llama(monkeypatch)
    first, model = _worker_runtime(tmp_path)
    _load(first, model)
    asyncio.run(first.terminate("__startup__"))

    desk("gpu-renderD129")
    seen_second = _llama(monkeypatch)
    second, model = _worker_runtime(tmp_path)
    _load(second, model)
    asyncio.run(second.terminate("__startup__"))

    assert (seen_first["visible"], seen_second["visible"]) == ("1", "0")
    assert second.physical_device == MONITOR[0]


def test_a_load_on_a_card_nobody_chose_is_refused_by_name(desk, monkeypatch, tmp_path):
    """ggml reads the variable once per process: a choice that changed after
    that cannot move a load, and the card that answered is refused."""
    desk("gpu-renderD128")
    seen = _llama(monkeypatch, reported=(MONITOR[0],))
    adapter, model = _worker_runtime(tmp_path)

    with pytest.raises(ProviderGenerationError) as refusal:
        _load(adapter, model)

    assert refusal.value.code == "model-load-failed"
    assert "did not load on the workload's card" in refusal.value.detail
    assert repr(MONITOR[0]) in refusal.value.detail
    assert seen["closed"] is True
    assert adapter._llama is None
    assert adapter._lease is None


def test_a_load_split_onto_another_card_as_well_is_refused(desk, monkeypatch, tmp_path):
    seen = _llama(monkeypatch, reported=(DISCRETE[0], MONITOR[0]))
    adapter, model = _worker_runtime(tmp_path)

    with pytest.raises(ProviderGenerationError, match="did not load on the workload's card"):
        _load(adapter, model)

    assert seen["closed"] is True


def test_a_stored_default_that_is_gone_is_refused_before_the_lease_or_any_load(
    desk, monkeypatch, tmp_path
):
    desk("gpu-renderD140")
    seen = _llama(monkeypatch)
    adapter, model = _worker_runtime(tmp_path)

    with pytest.raises(ProviderGenerationError) as refusal:
        _load(adapter, model)

    assert refusal.value.code == "model-load-failed"
    assert "gpu-renderD140 was stored as the default" in refusal.value.detail
    assert seen == {}
    assert adapter._lease is None


def test_without_ncnn_the_card_cannot_be_found_and_nothing_loads(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "ncnn", None)
    seen = _llama(monkeypatch)
    adapter, model = _worker_runtime(tmp_path)

    with pytest.raises(ProviderGenerationError, match="ncnn is needed"):
        _load(adapter, model)

    assert seen == {}


def test_every_workload_runtime_asks_the_policy_for_its_card(tmp_path, monkeypatch):
    """The factories hand both the Qwen and the DictaLM runtime the policy's
    lookup, never a card of their own."""
    lease = tmp_path / "generation.lock"
    lease.touch()
    bootstrap = SimpleNamespace(
        accelerator_lease_path=lease,
        require_artifact=lambda artifact_id: SimpleNamespace(
            id=artifact_id,
            version="1.0.0",
            sha256="a" * 64,
            path=tmp_path / f"{artifact_id}.gguf",
            source_uri="https://example.invalid/model.gguf",
            license_spdx="Apache-2.0",
        ),
    )
    bootstrap.chosen_or = bootstrap.require_artifact
    monkeypatch.setattr(factories, "current_plugin_bootstrap", lambda _plugin_id: bootstrap)
    monkeypatch.setattr(factories, "load_qualification", lambda *_args: _covers_nothing())
    monkeypatch.setattr(factories, "load_model_qualification", lambda *_args: _covers_nothing())

    _bootstrap, store, qwen, *_rest = factories.generation_context("file-organizer")
    _router, hebrew, *_hebrew_rest = factories.hebrew_route(bootstrap, store)

    assert qwen._card is gpu_choice.ggml_workload_device
    assert hebrew._card is gpu_choice.ggml_workload_device


def _covers_nothing():
    return SimpleNamespace(covers=(), device="")
