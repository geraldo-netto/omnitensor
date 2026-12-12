"""The read-text lane: OCR alone, never the vision model (OMNI-0508)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import omnitensor_media_transcription.models as models
import omnitensor_media_transcription.provider as provider
import pytest
from omnitensor_media_transcription import documents
from omnitensor_media_transcription.ocr import OcrRefusal
from omnitensor_media_transcription.presentations import PresentationArchiveTranscriber
from omnitensor_media_transcription.reading import OcrTextReader
from test_provider import _complex_pdf

from omnitensor.plugins.media_transcription import (
    MediaTranscriptionError,
    RecognisedLine,
    VisualFrame,
)
from omnitensor.sdk import BootstrapArtifact, CancellationController, PluginBootstrap


@pytest.fixture(autouse=True)
def _no_engine(monkeypatch):
    """Nothing here may reach the real ncnn, which opens Vulkan on the host."""
    monkeypatch.setitem(sys.modules, "ncnn", None)


def _line(text, **overrides):
    values = dict(
        text=text,
        confidence=0.97,
        box_score=0.9,
        center_x=12.0,
        center_y=30.0,
        thickness=14.0,
        length=80.0,
        angle=0.0,
        vertical=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class Ocr:
    def __init__(self, answer):
        self.answer = answer
        self.paths = []

    def read(self, path):
        self.paths.append(path)
        return self.answer


def _read(reader, frame):
    return asyncio.run(reader.transcribe(frame, CancellationController()))


def test_a_read_is_the_lines_ocr_found_and_where_each_sits():
    ocr = Ocr(SimpleNamespace(lines=(_line("Invoice 7"), _line(""), _line("Total 42"))))
    reader = OcrTextReader(ocr)

    transcript = _read(reader, VisualFrame(Path("/frame.png"), 2000))

    assert ocr.paths == [Path("/frame.png")]
    assert transcript.timestamp_ms == 2000
    assert transcript.visible_text == "Invoice 7\nTotal 42"
    assert transcript.description == ""
    assert transcript.ocr_lines == (
        RecognisedLine("Invoice 7", 0.97, 0.9, 12.0, 30.0, 14.0, 80.0, 0.0, False),
        RecognisedLine("Total 42", 0.97, 0.9, 12.0, 30.0, 14.0, 80.0, 0.0, False),
    )
    assert asyncio.run(reader.release()) is None


def test_a_rendered_svgs_own_text_comes_first():
    reader = OcrTextReader(Ocr(SimpleNamespace(lines=(_line("Label"),))))

    transcript = _read(reader, VisualFrame(Path("/frame.png"), None, "Chart title"))

    assert transcript.visible_text == "Chart title\nLabel"


def test_a_refused_read_fails_rather_than_reading_nothing():
    reader = OcrTextReader(Ocr(OcrRefusal("ocr-artifacts-unmounted", "/private/path missing")))

    with pytest.raises(MediaTranscriptionError) as refused:
        _read(reader, VisualFrame(Path("/frame.png"), None))

    assert refused.value.code == "ocr-artifacts-unmounted"
    assert "/private" not in str(refused.value)


def test_a_cancelled_read_never_reaches_the_engine():
    ocr = Ocr(SimpleNamespace(lines=()))
    cancellation = CancellationController()
    cancellation.cancel()

    with pytest.raises(BaseException):  # noqa: B017, PT011 - the token's own type
        asyncio.run(OcrTextReader(ocr).transcribe(VisualFrame(Path("/f.png"), None), cancellation))

    assert ocr.paths == []


@pytest.mark.asyncio
async def test_a_rendered_page_keeps_where_each_line_sits(tmp_path):
    source = _complex_pdf(tmp_path / "complex.pdf")
    reader = OcrTextReader(Ocr(SimpleNamespace(lines=(_line("Quarterly"),))))

    pages = await documents.DocumentPageTranscriber(reader).transcribe(
        source, CancellationController()
    )

    assert [page.page_number for page in pages] == [1, 2]
    assert all(page.ocr_lines[0].text == "Quarterly" for page in pages)
    assert all("Quarterly" in page.visible_text for page in pages)


def test_the_worker_wires_read_text_to_ocr_and_never_to_the_vision_model(monkeypatch, tmp_path):
    vision_path = tmp_path / "model.gguf"
    projector_path = tmp_path / provider.VISION_PROJECTOR
    speech_path = tmp_path / "model.bin"
    lease_path = tmp_path / "lease"
    for path in (vision_path, projector_path, speech_path, lease_path):
        path.touch()
    bootstrap = PluginBootstrap(
        provider.PLUGIN_ID,
        (
            BootstrapArtifact(
                provider.VISION_ARTIFACT_ID,
                "1.0.0",
                "gguf",
                "vision",
                vision_path,
                ((provider.VISION_PROJECTOR, "projector"),),
            ),
            BootstrapArtifact(
                provider.SPEECH_ARTIFACT_ID, "1.0.0", "ggml-whisper", "speech", speech_path
            ),
        ),
        None,
        lease_path,
    )
    monkeypatch.setattr(provider, "current_plugin_bootstrap", lambda _plugin_id: bootstrap)

    def forbidden(*_arguments, **_keywords):
        raise AssertionError("a text read touched the vision model")

    plugin = provider.create()
    monkeypatch.setattr(models.QwenVulkanVisualTranscriber, "transcribe", forbidden)
    reading = plugin._reading

    assert isinstance(reading.frames, OcrTextReader)
    assert reading.documents._vision is reading.frames
    assert isinstance(reading.presentations, PresentationArchiveTranscriber)
    assert reading.presentations._vision is reading.frames
    assert plugin._vision is not reading.frames
    # No OCR pair is installed here, so the read is refused by the engine
    # with its own code — and never handed to the vision model instead.
    with pytest.raises(MediaTranscriptionError) as refused:
        asyncio.run(
            reading.frames.transcribe(
                VisualFrame(tmp_path / "x.png", None), CancellationController()
            )
        )
    assert refused.value.code.startswith("ocr-")
