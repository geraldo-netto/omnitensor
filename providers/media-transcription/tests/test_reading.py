"""The read-text lane: OCR alone, never the vision model (OMNI-0508)."""

from __future__ import annotations

import asyncio
import io
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import omnitensor_media_transcription.models as models
import omnitensor_media_transcription.provider as provider
import pytest
from omnitensor_media_transcription import documents
from omnitensor_media_transcription.ocr import OcrRefusal
from omnitensor_media_transcription.presentations import PresentationTextReader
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
    assert isinstance(reading.presentations, PresentationTextReader)
    assert reading.presentations._reader is reading.frames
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


def _png(width, height):
    from PIL import Image  # noqa: PLC0415 - the provider's image dependency

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def _deck(path, images):
    """Slide 1 with its own text and ``images`` embedded; slide 2 blank."""
    relationships = "".join(
        f'<Relationship Id="rId{index}" Target="../media/image{index}.png" Type="image"/>'
        for index in range(1, len(images) + 1)
    )
    blips = "".join(f'<a:blip r:embed="rId{index}"/>' for index in range(1, len(images) + 1))
    namespaces = (
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    )
    package = 'xmlns="http://schemas.openxmlformats.org/package/2006/relationships"'
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "ppt/presentation.xml",
            f'<p:presentation {namespaces}><p:sldIdLst><p:sldId id="256" r:id="rId1"/>'
            '<p:sldId id="257" r:id="rId2"/></p:sldIdLst></p:presentation>',
        )
        archive.writestr(
            "ppt/_rels/presentation.xml.rels",
            f'<Relationships {package}><Relationship Id="rId1" Target="slides/slide1.xml"'
            ' Type="slide"/><Relationship Id="rId2" Target="slides/slide2.xml" Type="slide"/>'
            "</Relationships>",
        )
        archive.writestr(
            "ppt/slides/slide1.xml",
            f"<p:sld {namespaces}><p:cSld><a:t>Agenda</a:t>{blips}</p:cSld></p:sld>",
        )
        archive.writestr("ppt/slides/slide2.xml", f"<p:sld {namespaces}><p:cSld/></p:sld>")
        archive.writestr(
            "ppt/slides/_rels/slide1.xml.rels",
            f"<Relationships {package}>{relationships}</Relationships>",
        )
        for index, image in enumerate(images, 1):
            archive.writestr(f"ppt/media/image{index}.png", image)
    return path


class PerImageOcr:
    """Reads each image as its own pixel size, so a test can tell them apart."""

    def __init__(self):
        self.paths = []

    def read(self, path):
        from PIL import Image  # noqa: PLC0415 - the provider's image dependency

        self.paths.append(path)
        with Image.open(path) as image:
            width, height = image.size
        return SimpleNamespace(
            lines=(_line(f"{width}x{height}", center_x=width / 2, center_y=height / 2),)
        )


@pytest.mark.asyncio
async def test_each_slide_image_is_its_own_reading_in_its_own_pixels(tmp_path):
    """OMNI-0710: a slide joined its images' text into one entry and dropped
    every region, because each image has its own pixel frame. Now the slide's
    own text comes first, then one reading per image with its lines."""
    source = _deck(tmp_path / "deck.pptx", [_png(200, 100), _png(40, 600)])
    ocr = PerImageOcr()
    parts = []

    async def observed(done, total):
        parts.append((done, total))

    readings = await PresentationTextReader(OcrTextReader(ocr)).transcribe(
        source, CancellationController(), observed
    )

    assert [(item.slide_number, item.image_number) for item in readings] == [
        (1, None),
        (1, 1),
        (1, 2),
        (2, None),
    ]
    own, first, second, blank = readings
    assert (own.visible_text, own.ocr_lines) == ("Agenda", ())
    assert first.visible_text == "200x100"
    assert (first.ocr_lines[0].center_x, first.ocr_lines[0].center_y) == (100.0, 50.0)
    assert second.visible_text == "40x600"
    assert (second.ocr_lines[0].center_x, second.ocr_lines[0].center_y) == (20.0, 300.0)
    assert (blank.visible_text, blank.ocr_lines) == ("", ())
    assert all(item.description == "" for item in readings)
    assert len(ocr.paths) == 2
    assert parts == [(1, 2), (2, 2)]
    # The extracted images are gone once the deck has been read.
    assert not any(path.exists() for path in ocr.paths)


@pytest.mark.asyncio
async def test_a_cancelled_deck_read_stops_and_removes_its_images(tmp_path):
    source = _deck(tmp_path / "deck.pptx", [_png(20, 20)])
    ocr = PerImageOcr()
    cancellation = CancellationController()
    cancellation.cancel()

    with pytest.raises(BaseException):  # noqa: B017, PT011 - the token's own type
        await PresentationTextReader(OcrTextReader(ocr)).transcribe(source, cancellation)

    assert ocr.paths == []
