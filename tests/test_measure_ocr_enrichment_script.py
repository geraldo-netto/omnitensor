"""OMNI-0651: the OCR enrichment measurement owns what it opens.

`scripts/measure-ocr-enrichment.py` took a lease file from `mkstemp` and threw
the descriptor away, released the models only on the happy path, and removed
the lease file only after a run that raised nothing. A failed or interrupted
measurement therefore left an open descriptor, a loaded GPU model and a stray
file in the temporary directory.

The native components are replaced in `sys.modules`, so these regressions run
the script's real `main` without a GPU, and they depend on nothing but its
command line.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from test_scripts import load

from omnitensor.plugins.media_transcription import VisualTranscript


class Recorder:
    def __init__(self, failure: BaseException | None = None) -> None:
        self.failure = failure
        self.events: list[str] = []
        self.leaked_descriptors: set[str] = set()
        self.leftover_leases: list[str] = []


class FakeLease:
    def __init__(self, path: Path) -> None:
        assert path.is_file()


class FakeQwen:
    recorder: Recorder

    def __init__(self, _model, _projector, _lease) -> None:
        self.recorder.events.append("qwen")

    async def transcribe(self, frame, _cancellation):
        if self.recorder.failure is not None:
            raise self.recorder.failure
        return VisualTranscript(frame.timestamp_ms, "VISIBLE", "a page")

    async def release(self) -> None:
        self.recorder.events.append("qwen-released")


class FakeOcr:
    recorder: Recorder

    def __init__(self, *_paths) -> None:
        self.recorder.events.append("ocr")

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


def _install_fakes(monkeypatch, recorder: Recorder) -> None:
    monkeypatch.setattr(FakeQwen, "recorder", recorder, raising=False)
    monkeypatch.setattr(FakeOcr, "recorder", recorder, raising=False)
    modules = {
        "omnitensor_media_transcription": ModuleType("omnitensor_media_transcription"),
        "omnitensor_media_transcription.enrichment": SimpleNamespace(
            EnrichedVisualTranscriber=FakeEnriched
        ),
        "omnitensor_media_transcription.models": SimpleNamespace(
            QwenVulkanVisualTranscriber=FakeQwen,
            VulkanLease=FakeLease,
        ),
        "omnitensor_media_transcription.ocr": SimpleNamespace(OcrRefusal=object, VulkanOcr=FakeOcr),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def _open_descriptors() -> set[str]:
    return set(os.listdir("/proc/self/fd"))


def _run(monkeypatch, tmp_path: Path, recorder: Recorder):
    script = load("measure-ocr-enrichment.py")
    _install_fakes(monkeypatch, recorder)
    leases = tmp_path / "leases"
    leases.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(leases))
    image = tmp_path / "page.png"
    image.write_bytes(b"not decoded by the fakes")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "measure-ocr-enrichment.py",
            "--vision-model",
            str(tmp_path / "model.gguf"),
            "--vision-projector",
            str(tmp_path / "mmproj.gguf"),
            "--ocr-models",
            str(tmp_path),
            str(image),
        ],
    )
    before = _open_descriptors()
    try:
        return script.main()
    finally:
        recorder.leaked_descriptors = _open_descriptors() - before
        recorder.leftover_leases = sorted(path.name for path in leases.iterdir())


def _assert_cleaned_up(recorder: Recorder) -> None:
    assert recorder.leaked_descriptors == set()
    assert recorder.leftover_leases == []
    assert recorder.events[-2:] == ["ocr-closed", "qwen-released"]


def test_successful_measurement_closes_the_lease_descriptor(monkeypatch, tmp_path, capsys):
    recorder = Recorder()
    assert _run(monkeypatch, tmp_path, recorder) == 0
    _assert_cleaned_up(recorder)
    assert "model answer unchanged by the lane: True" in capsys.readouterr().out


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
        def __init__(self, *_paths) -> None:
            raise OSError("ocr models are missing")

    monkeypatch.setattr(sys.modules["omnitensor_media_transcription.ocr"], "VulkanOcr", Refuses)
    script = load("measure-ocr-enrichment.py")
    leases = tmp_path / "leases"
    leases.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(leases))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "measure-ocr-enrichment.py",
            "--vision-model",
            "m",
            "--vision-projector",
            "p",
            "--ocr-models",
            str(tmp_path),
            "image.png",
        ],
    )
    before = _open_descriptors()
    with pytest.raises(OSError, match="ocr models are missing"):
        script.main()
    assert _open_descriptors() - before == set()
    assert list(leases.iterdir()) == []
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

    asyncio.run(script._report([tmp_path / "page.png"], LongQwen(), LongEnriched()))
    out = capsys.readouterr().out
    assert f"ocr text:  {' '.join(ocr_words)}\n" in out
    assert f"model text: {model_text}\n" in out
