"""Which card Whisper and Qwen load on with every card visible (OMNI-0686).

They loaded with ``gpu_device: 0`` and ``main_gpu=0``. Inside the sandbox the
service mounts one render node, so device 0 was the workload's card there;
run anywhere every card is visible — the measurement script, a test, an
unsandboxed worker — it was whichever card Vulkan listed first, on this desk
the Radeon 610M that drives the monitor. Now the card is the policy's: the
default a person chose from the client, else the runtime's own pick, made the
only one ggml can see, and a load that reports another card is refused.

These fake ncnn, the render nodes, and the two native runtimes; nothing here
opens Vulkan.
"""

from __future__ import annotations

import json
import os
import sys
import types
from types import SimpleNamespace

import omnitensor_media_transcription.errors as errors
import omnitensor_media_transcription.models as models
import pytest

from omnitensor import gpu_choice
from omnitensor.discovery import Device

# Vulkan's own order on this desk: the integrated card first.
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
    """Both cards visible, and a policy file the client writes the default to.

    Returns a function that stores a default device the way
    `set-default-device` leaves it in the policy file.
    """
    monkeypatch.setitem(sys.modules, "ncnn", _ncnn(LISTED))
    monkeypatch.setattr(
        gpu_choice,
        "detect_gpus",
        lambda _paths: (
            _node(128, DISCRETE, drives_display=False),
            _node(129, MONITOR, drives_display=False),
        ),
    )
    policy = tmp_path / "policy.json"
    monkeypatch.setattr(gpu_choice.paths, "POLICY_PATH", policy)
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "set-by-the-test")

    def choose(device_id):
        policy.write_text(json.dumps({"defaultDevices": {"gpu": device_id}}), encoding="utf-8")

    return choose


def _ggml_name(reported=None):
    """The card ggml would name: the one `GGML_VK_VISIBLE_DEVICES` leaves it."""
    if reported is not None:
        return reported
    return LISTED[int(os.environ["GGML_VK_VISIBLE_DEVICES"])][0]


class _Lease:
    def __init__(self):
        self.released = []

    def acquire(self):
        return "stream"

    def release(self, stream):
        self.released.append(stream)


def _qwen(tmp_path, *, reported=None):
    """A Qwen transcriber over a fake llama.cpp that obeys the visible-device list."""
    seen = {}
    native = SimpleNamespace(callback=None)
    native.llama_log_callback = lambda callback: callback
    native.llama_log_set = lambda callback, _data: setattr(native, "callback", callback)

    class Handler:
        def __init__(self, *_args, **_kwargs):
            self._exit_stack = SimpleNamespace(close=lambda: None)

    class Llama:
        def __init__(self, **kwargs):
            seen["kwargs"] = kwargs
            seen["visible"] = os.environ["GGML_VK_VISIBLE_DEVICES"]
            self.closed = False
            name = _ggml_name(reported)
            native.callback(1, f"using device Vulkan0 ({name}) (0000:03:00.0)\n".encode(), None)
            native.callback(1, b"offloaded 33/33 layers to GPU\n", None)

        def close(self):
            self.closed = True
            seen["closed"] = True

    lease = _Lease()
    transcriber = models.QwenVulkanVisualTranscriber(
        tmp_path / "vision.gguf", tmp_path / "mmproj.gguf", lease
    )
    transcriber._runtime = lambda: (Llama, native, Handler)
    return transcriber, seen, lease


def _whisper(monkeypatch, tmp_path, *, reported=None):
    """A Whisper transcriber over a fake whisper.cpp that obeys the list too."""
    seen = {}
    native = types.ModuleType("_pywhispercpp")
    native.callback = None
    native.freed = []
    native.whisper_log_set = lambda callback: setattr(native, "callback", callback)
    native.whisper_free = native.freed.append
    monkeypatch.setitem(sys.modules, "_pywhispercpp", native)
    model_module = types.ModuleType("pywhispercpp.model")

    class Model:
        def __init__(self, *_args, **kwargs):
            seen["kwargs"] = kwargs
            seen["visible"] = os.environ["GGML_VK_VISIBLE_DEVICES"]
            self._ctx = object()
            name = _ggml_name(reported)
            native.callback(1, f"ggml_vulkan: 0 = {name} (radv) | uma: 0 | fp16: 1\n")
            native.callback(1, "whisper_backend_init_gpu: using Vulkan0 backend\n")

    model_module.Model = Model
    monkeypatch.setitem(sys.modules, "pywhispercpp.model", model_module)
    transcriber = models.WhisperVulkanTranscriber(tmp_path / "whisper.bin", object(), _Lease())
    return transcriber, seen, native


def test_with_two_cards_visible_qwen_loads_on_the_policys_card_not_index_0(desk, tmp_path):
    """No default stored: the runtime's own pick, the card that drives no
    display, which Vulkan lists second. Never device 0 because it is first."""
    transcriber, seen, _lease = _qwen(tmp_path)

    transcriber._ensure_loaded()

    assert seen["visible"] == "1"
    assert "main_gpu" not in seen["kwargs"]
    transcriber._release_sync()


def test_with_two_cards_visible_whisper_loads_on_the_policys_card_not_index_0(
    desk, monkeypatch, tmp_path
):
    desk("gpu-renderD128")
    transcriber, seen, native = _whisper(monkeypatch, tmp_path)

    model, _logs = transcriber._load()

    assert seen["visible"] == "1"
    assert "gpu_device" not in seen["kwargs"]["context_params"]
    assert transcriber._ggml_devices == {"0": DISCRETE[0]}
    models._close_whisper(model)


def test_a_changed_default_changes_the_card(desk, monkeypatch, tmp_path):
    """The person picks the other card from the client; the next load follows."""
    desk("gpu-renderD128")
    first, seen_first, _lease = _qwen(tmp_path)
    first._ensure_loaded()
    first._release_sync()

    desk("gpu-renderD129")
    second, seen_second, _lease = _qwen(tmp_path)
    second._ensure_loaded()
    second._release_sync()

    assert (seen_first["visible"], seen_second["visible"]) == ("1", "0")


def test_a_default_whisper_load_follows_a_changed_default(desk, monkeypatch, tmp_path):
    desk("gpu-renderD129")
    transcriber, seen, _native = _whisper(monkeypatch, tmp_path)

    model, _logs = transcriber._load()

    assert seen["visible"] == "0"
    assert transcriber._ggml_devices == {"0": MONITOR[0]}
    models._close_whisper(model)


def test_qwen_on_a_card_nobody_chose_is_refused_by_name(desk, tmp_path):
    """ggml initialises once per process: a default changed after that cannot
    move a load, and the card that answered is refused rather than used."""
    desk("gpu-renderD128")
    transcriber, seen, lease = _qwen(tmp_path, reported=MONITOR[0])

    with pytest.raises(errors.MediaGpuError, match="did not load on the workload's card"):
        transcriber._ensure_loaded()

    assert seen["closed"] is True
    assert lease.released == ["stream"]
    assert transcriber._llama is None


def test_whisper_on_a_card_nobody_chose_is_refused_by_name(desk, monkeypatch, tmp_path):
    desk("gpu-renderD128")
    transcriber, _seen, native = _whisper(monkeypatch, tmp_path, reported=MONITOR[0])

    with pytest.raises(errors.MediaGpuError, match="did not load on the workload's card"):
        transcriber._load()

    assert len(native.freed) == 1


def test_a_stored_default_that_is_gone_is_refused_before_any_load(desk, tmp_path):
    desk("gpu-renderD140")
    transcriber, seen, lease = _qwen(tmp_path)

    with pytest.raises(errors.MediaGpuError, match="gpu-renderD140 was stored as the default"):
        transcriber._ensure_loaded()

    assert seen == {}
    assert lease.released == []


def test_without_ncnn_the_card_cannot_be_found_and_nothing_loads(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "ncnn", None)
    transcriber, seen, _lease = _qwen(tmp_path)

    with pytest.raises(errors.MediaGpuError, match="ncnn is needed"):
        transcriber._ensure_loaded()

    assert seen == {}
