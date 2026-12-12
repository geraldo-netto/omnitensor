"""The OCR enrichment measurement owns what it opens, on the card it leased.

OMNI-0651: `scripts/measure-ocr-enrichment.py` took a lease file from
`mkstemp` and threw the descriptor away, released the models only on the happy
path, and removed the lease file only after a run that raised nothing.

OMNI-0693: that lease was a file of its own, so nothing stopped the run sharing
a card with a benchmark or a job holding that card's real lease, and nothing
refused the card that drives the monitors. It now takes the policy's card the
way `omnitensor.benchmark.ocr_check` does, refuses a display card, and holds
that card's per-card lease for the whole run.

The native components, ncnn's listing and the render nodes are replaced, so
these run the script's real `main` without a GPU.
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from test_scripts import load

from omnitensor.benchmark import ocr_check
from omnitensor.discovery import Device
from omnitensor.executors.vulkan import VulkanDevice
from omnitensor.gpu_choice import GGML_VISIBLE_DEVICES
from omnitensor.plugins import ocr_extraction
from omnitensor.plugins.media_transcription import VisualTranscript

# Fakes: the card the policy names, and the Vulkan device that is that card.
CARD = Device(
    id="gpu-renderD128",
    backend="gpu",
    name="AMD GPU",
    kind="dri",
    vendor="0x1002",
    hardware_id="0x73ff",
    drives_display=False,
)
DEVICE = VulkanDevice(1, "Quiet card", 0, 0x1002, 0x73FF)
LEASE = "accelerator-gpu-renderD128.lease"


class Recorder:
    def __init__(self, failure: BaseException | None = None) -> None:
        self.failure = failure
        self.events: list[str] = []
        self.leaked_descriptors: set[str] = set()
        self.lease: Path | None = None
        self.held_while_loaded: list[bool] = []
        self.ocr_device = None
        # The Vulkan index the fake vision model "loads" on, as ggml would be told.
        self.loads_on = str(DEVICE.index)


def _taken_by_someone(lease: Path) -> bool:
    """Whether another holder has the lease: a second lock on it would wait."""
    with lease.open("a+b") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        return False


class FakeQwen:
    recorder: Recorder

    def __init__(self, _model, _projector, lease) -> None:
        self.recorder.events.append("qwen")
        self._lease = lease

    async def transcribe(self, frame, _cancellation):
        # A load takes the lease it was given, as the real model does.
        self._lease.release(self._lease.acquire())
        os.environ[GGML_VISIBLE_DEVICES] = self.recorder.loads_on
        self.recorder.held_while_loaded.append(_taken_by_someone(self.recorder.lease))
        if self.recorder.failure is not None:
            raise self.recorder.failure
        return VisualTranscript(frame.timestamp_ms, "VISIBLE", "a page")

    async def release(self) -> None:
        self.recorder.events.append("qwen-released")


class FakeOcr:
    recorder: Recorder

    def __init__(self, *_paths, device=None) -> None:
        self.recorder.events.append("ocr")
        self.recorder.ocr_device = device

    def close(self) -> None:
        self.recorder.events.append("ocr-closed")


class FakeEnriched:
    def __init__(self, ocr, vision) -> None:
        self._ocr = ocr
        self._vision = vision
        self.last_refusal = None

    async def transcribe(self, frame, cancellation):
        return await self._vision.transcribe(frame, cancellation)

    async def release(self) -> None:
        await asyncio.to_thread(self._ocr.close)
        await self._vision.release()


def _install_fakes(monkeypatch, recorder: Recorder, *, card: Device = CARD) -> None:
    monkeypatch.setattr(FakeQwen, "recorder", recorder, raising=False)
    monkeypatch.setattr(FakeOcr, "recorder", recorder, raising=False)
    monkeypatch.setenv(GGML_VISIBLE_DEVICES, "set-by-the-test")
    # The real `placed`, over a fake policy answer and a fake ncnn listing.
    monkeypatch.setattr(ocr_check, "chosen_gpu", lambda **_options: card)
    monkeypatch.setattr(ocr_check, "select_vulkan_device", lambda _runtime, _request: DEVICE)
    monkeypatch.setattr(ocr_check, "_ncnn", lambda: object())
    monkeypatch.setattr(ocr_extraction, "engine_pin", lambda device: ("pin", device.index))
    modules = {
        "omnitensor_media_transcription": ModuleType("omnitensor_media_transcription"),
        "omnitensor_media_transcription.enrichment": SimpleNamespace(
            EnrichedVisualTranscriber=FakeEnriched
        ),
        "omnitensor_media_transcription.models": SimpleNamespace(
            QwenVulkanVisualTranscriber=FakeQwen,
        ),
        "omnitensor_media_transcription.ocr": SimpleNamespace(OcrRefusal=object, VulkanOcr=FakeOcr),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def _open_descriptors() -> set[str]:
    return set(os.listdir("/proc/self/fd"))


def _arguments(tmp_path: Path, *images: str) -> list[str]:
    return [
        "measure-ocr-enrichment.py",
        "--vision-model",
        str(tmp_path / "model.gguf"),
        "--vision-projector",
        str(tmp_path / "mmproj.gguf"),
        "--ocr-models",
        str(tmp_path),
        "--lease-root",
        str(tmp_path / "leases"),
        *images,
    ]


def _run(monkeypatch, tmp_path: Path, recorder: Recorder, *, card: Device = CARD):
    script = load("measure-ocr-enrichment.py")
    _install_fakes(monkeypatch, recorder, card=card)
    recorder.lease = tmp_path / "leases" / LEASE
    image = tmp_path / "page.png"
    image.write_bytes(b"not decoded by the fakes")
    monkeypatch.setattr(sys, "argv", _arguments(tmp_path, str(image)))
    before = _open_descriptors()
    try:
        return script.main()
    finally:
        recorder.leaked_descriptors = _open_descriptors() - before


def _assert_cleaned_up(recorder: Recorder) -> None:
    assert recorder.leaked_descriptors == set()
    # The per-card lease stays where every benchmark finds it, and is free.
    assert recorder.lease.is_file()
    assert _taken_by_someone(recorder.lease) is False
    assert recorder.events[-2:] == ["ocr-closed", "qwen-released"]


def test_successful_measurement_closes_the_lease_descriptor(monkeypatch, tmp_path, capsys):
    recorder = Recorder()
    assert _run(monkeypatch, tmp_path, recorder) == 0
    _assert_cleaned_up(recorder)
    assert "model answer unchanged by the lane: True" in capsys.readouterr().out


def test_the_run_holds_the_policys_card_lease_while_the_models_load(monkeypatch, tmp_path, capsys):
    """OMNI-0693: the lease a benchmark or a job on that card takes, not a
    temporary file of the run's own, and held while the model loads."""
    recorder = Recorder()

    assert _run(monkeypatch, tmp_path, recorder) == 0

    assert recorder.held_while_loaded == [True, True]
    assert [path.name for path in (tmp_path / "leases").iterdir()] == [LEASE]
    assert recorder.ocr_device == ("pin", DEVICE.index)
    assert "measuring on gpu-renderD128 (AMD GPU, drives no display)" in capsys.readouterr().out


def test_a_benchmark_holding_the_card_is_waited_for_not_shared(monkeypatch, tmp_path, capsys):
    """The run says it waits, and loads nothing until the holder lets go."""
    recorder = Recorder()
    leases = tmp_path / "leases"
    leases.mkdir()
    holder = (leases / LEASE).open("a+b")
    fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
    real_flock = fcntl.flock

    def benchmark_finishes(fd, operation):
        # The blocking wait: the benchmark is done by now, and gives it back.
        if operation == fcntl.LOCK_EX and not holder.closed:
            real_flock(holder.fileno(), fcntl.LOCK_UN)
            holder.close()
            recorder.events.append("benchmark-done")
        return real_flock(fd, operation)

    monkeypatch.setattr(ocr_check.fcntl, "flock", benchmark_finishes)

    assert _run(monkeypatch, tmp_path, recorder) == 0

    assert recorder.events[:2] == ["benchmark-done", "qwen"]
    assert "another job holds this card" in capsys.readouterr().out


def test_the_card_that_drives_the_monitors_is_refused_before_anything_loads(
    monkeypatch, tmp_path, capsys
):
    recorder = Recorder()
    monitor = Device(
        id="gpu-renderD129",
        backend="gpu",
        name="AMD GPU",
        kind="dri",
        vendor="0x1002",
        hardware_id="0x164e",
        drives_display=True,
    )

    assert _run(monkeypatch, tmp_path, recorder, card=monitor) == 1

    assert recorder.events == []
    assert not (tmp_path / "leases").exists()
    assert "no model runs on the card that drives the monitors" in capsys.readouterr().out


def test_a_vision_model_on_another_card_than_the_leased_one_is_refused(monkeypatch, tmp_path):
    """The model asks the policy itself when it loads; a default changed
    since the run chose its card would put it on a card nobody leased."""
    recorder = Recorder()
    recorder.loads_on = "0"

    with pytest.raises(RuntimeError, match="not the leased card 'Quiet card' at index 1"):
        _run(monkeypatch, tmp_path, recorder)

    _assert_cleaned_up(recorder)


def test_failed_measurement_still_releases_models_and_lease(monkeypatch, tmp_path):
    recorder = Recorder(RuntimeError("visual-invalid"))
    with pytest.raises(RuntimeError, match="visual-invalid"):
        _run(monkeypatch, tmp_path, recorder)
    _assert_cleaned_up(recorder)


def test_interrupted_measurement_still_releases_models_and_lease(monkeypatch, tmp_path):
    recorder = Recorder(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        _run(monkeypatch, tmp_path, recorder)
    _assert_cleaned_up(recorder)


def test_ocr_construction_failure_releases_the_vision_model(monkeypatch, tmp_path):
    recorder = Recorder()
    _install_fakes(monkeypatch, recorder)

    class Refuses:
        def __init__(self, *_paths, device) -> None:
            raise OSError("ocr models are missing")

    monkeypatch.setattr(sys.modules["omnitensor_media_transcription.ocr"], "VulkanOcr", Refuses)
    script = load("measure-ocr-enrichment.py")
    monkeypatch.setattr(sys, "argv", _arguments(tmp_path, "image.png"))
    before = _open_descriptors()
    with pytest.raises(OSError, match="ocr models are missing"):
        script.main()
    assert _open_descriptors() - before == set()
    assert _taken_by_someone(tmp_path / "leases" / LEASE) is False
    assert recorder.events[-1] == "qwen-released"


def test_report_prints_the_whole_text_read(monkeypatch, tmp_path, capsys):
    """OMNI-0661: the measurement showed only the first 120 characters of
    what the OCR lane and the vision model read, a ceiling on what a person
    is told back. Both texts are printed whole, however long."""
    recorder = Recorder()
    _install_fakes(monkeypatch, recorder)
    script = load("measure-ocr-enrichment.py")
    model_text = "model " + "m" * 400 + " model-end"
    ocr_words = ["ocr-start", "o" * 300, "ocr-end"]

    class LongQwen:
        async def transcribe(self, frame, _cancellation):
            return VisualTranscript(frame.timestamp_ms, model_text, "a page")

    class LongEnriched:
        last_refusal = None

        async def transcribe(self, frame, _cancellation):
            lines = tuple(SimpleNamespace(text=word) for word in ocr_words)
            return VisualTranscript(frame.timestamp_ms, model_text, "a page", ocr_lines=lines)

    asyncio.run(
        script._report([tmp_path / "page.png"], LongQwen(), LongEnriched(), loaded=lambda: None)
    )
    out = capsys.readouterr().out
    assert f"ocr text:  {' '.join(ocr_words)}\n" in out
    assert f"model text: {model_text}\n" in out
