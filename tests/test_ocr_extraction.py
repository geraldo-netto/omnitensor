"""Selected pixels become verbatim, citable page text (OMNI-0615)."""

from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from omnitensor import gpu_choice
from omnitensor.discovery import Device
from omnitensor.plugins import ocr_extraction
from omnitensor.plugins.event_workload import EventWorkloadError
from omnitensor.plugins.extraction import AdapterKind
from omnitensor.plugins.ocr_extraction import VulkanOcrExtractionAdapter

WORKLOAD_CARD = "the workload's card"
# Taken before the autouse stub below replaces it in every other test.
real_workload_device = ocr_extraction.workload_device


def _no_real_ncnn(name):
    if name.startswith("__"):
        # Introspection (hypothesis, pytest) asks modules for dunders.
        raise AttributeError(name)
    raise AssertionError(f"ncnn.{name}: no test here may reach the real ncnn, which opens Vulkan")


@pytest.fixture(autouse=True)
def _workload_card(monkeypatch):
    """No test in this file can reach a GPU (OMNI-0691).

    The live reads that loaded the OCR models from inside pytest — outside
    the per-card lease, never confirming the card — are
    `omnitensor.benchmark.ocr_check` now. Here the workload's card is a
    stand-in, and the real ncnn is replaced by one that fails any test that
    reaches for it; a test that needs a Vulkan listing installs its own fake.
    """
    poisoned = types.ModuleType("ncnn")
    poisoned.__getattr__ = _no_real_ncnn
    monkeypatch.setitem(sys.modules, "ncnn", poisoned)
    monkeypatch.setattr(ocr_extraction, "workload_device", lambda: WORKLOAD_CARD)


def _adapter(tmp_path) -> VulkanOcrExtractionAdapter:
    for name in ("det.param", "det.bin", "rec.param", "rec.bin"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "keys.txt").write_text("a\nb\n")
    return VulkanOcrExtractionAdapter(
        tmp_path / "det.param", tmp_path / "rec.param", tmp_path / "keys.txt"
    )


def _ingested(path: Path):
    return SimpleNamespace(path=str(path), suffix=path.suffix.lower(), size_bytes=1)


def _collect(adapter, item):
    async def run():
        return [page async for page in adapter.pages(item)]

    return asyncio.run(run())


def test_the_adapter_declares_the_ocr_kind(tmp_path):
    assert _adapter(tmp_path).kind is AdapterKind.OCR


def test_omni_0630_image_returns_verbatim_text_and_original_pixel_regions(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    import vulkanocr.engine as engine_module

    class Engine:
        def __init__(self, models, **_kwargs):
            self.models = models

        def read(self, _rgb):
            return SimpleNamespace(
                lines=(
                    SimpleNamespace(text="first line", bounding_box=lambda: (-1.25, 0.1, 7.3, 2.8)),
                    SimpleNamespace(text="second line", bounding_box=lambda: (1.7, 5, 6.1, 20.25)),
                )
            )

        def __enter__(self):
            return self

        def __exit__(self, *_exception):
            return None

    monkeypatch.setattr(engine_module, "OcrEngine", Engine)
    image = tmp_path / "shot.png"
    cv2.imwrite(str(image), np.full((8, 8, 3), 255, dtype=np.uint8))
    pages = _collect(_adapter(tmp_path), _ingested(image))
    assert [(page.page_number, page.text) for page in pages] == [(1, "first line\nsecond line")]
    assert pages[0].read_as == "ocr"
    assert [(b.text, b.x, b.y, b.width, b.height) for b in pages[0].blocks] == [
        ("first line", 0, 0, 8, 3),
        ("second line", 1, 5, 6, 3),
    ]


def test_an_unreadable_image_is_a_named_refusal(tmp_path):
    broken = tmp_path / "torn.png"
    broken.write_bytes(b"not a png")
    with pytest.raises(EventWorkloadError) as error:
        _collect(_adapter(tmp_path), _ingested(broken))
    assert "cannot read an image" in str(error.value)


def test_a_pdf_keeps_its_text_layer_and_reads_only_the_scans(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")

    document = pymupdf.open()
    with_text = document.new_page()
    with_text.insert_text((72, 72), "typed page")
    document.new_page()  # a scan: no text layer
    source = tmp_path / "mixed.pdf"
    document.save(str(source))
    document.close()

    read = []
    monkeypatch.setattr(
        VulkanOcrExtractionAdapter,
        "_read_array",
        lambda self, rgb: (read.append(rgb.shape), "scanned words")[1],
    )
    pages = _collect(_adapter(tmp_path), _ingested(source))
    assert pages[0].page_number == 1 and "typed page" in pages[0].text
    assert (pages[1].page_number, pages[1].text) == (2, "scanned words")
    assert [page.read_as for page in pages] == ["text", "ocr"]
    # Only the page without a text layer was rendered and read.
    assert len(read) == 1


def test_one_engine_serves_every_page_and_close_gives_it_back(tmp_path, monkeypatch):
    """Per-request, not per-page (OMNI-0621): a twenty-page scan used to
    pay twenty model loads."""
    import vulkanocr.engine as engine_module

    built = []

    class Engine:
        def __init__(self, _models, **kwargs):
            self.closed = False
            self.device = kwargs.get("device")
            built.append(self)

        def read(self, _rgb):
            return SimpleNamespace(lines=(SimpleNamespace(text="line"),))

        def close(self):
            self.closed = True

    monkeypatch.setattr(engine_module, "OcrEngine", Engine)
    adapter = _adapter(tmp_path)
    assert adapter._read_array("page-one") == "line"
    assert adapter._read_array("page-two") == "line"
    assert len(built) == 1
    assert built[0].device == WORKLOAD_CARD, "the engine was left to pick a card by rank"
    adapter.close()
    assert built[0].closed is True
    # Reopened on the next request's first page.
    assert adapter._read_array("next-request") == "line"
    assert len(built) == 2


def test_engine_refusals_cross_in_the_adapters_vocabulary(tmp_path, monkeypatch):
    """An OcrEngineError must not escape raw into the workload (OMNI-0621)."""

    class Breaking:
        def read(self, _rgb):
            from vulkanocr.engine import OcrEngineError

            raise OcrEngineError("image-invalid", "expected uint8 pixels")

        def close(self):
            return None

    adapter = _adapter(tmp_path)
    adapter._engine = Breaking()
    with pytest.raises(EventWorkloadError) as caught:
        adapter._read_array("page")
    assert caught.value.code == "image-invalid"


class _BlockingEngine:
    """An engine whose read holds the native side until the test lets it go."""

    def __init__(self, order, reading, release):
        self._order = order
        self._reading = reading
        self._release = release

    def read(self, _rgb):
        self._reading.set()
        self._release.wait()
        self._order.append("read-returned")
        return SimpleNamespace(
            lines=(SimpleNamespace(text="a line of the scan", bounding_box=lambda: (1, 1, 4, 4)),)
        )

    def close(self):
        self._order.append("engine-closed")


class _RecordingDocument:
    """A PDF handle watched for the close its reader has to outlive."""

    def __init__(self, inner, order):
        self._inner = inner
        self._order = order

    @property
    def page_count(self):
        return self._inner.page_count

    def __getitem__(self, index):
        return self._inner[index]

    def close(self):
        self._order.append("document-closed")
        self._inner.close()


async def _cancel_while_reading(adapter, item, reading, release):
    """Cancel an extraction with the worker thread still inside the engine."""

    async def extract():
        return [page async for page in adapter.pages(item)]

    task = asyncio.ensure_future(extract())
    try:
        await asyncio.to_thread(reading.wait)
        task.cancel()
        # The cancelled await used to come back here, with the worker thread
        # still reading through the handles the cleanup then frees.
        await asyncio.sleep(0)
        waited = not task.done()
    finally:
        # Released whatever was asserted: a reading thread left blocked holds
        # the interpreter open at exit.
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    adapter.close()
    return waited


def test_cancellation_waits_for_the_thread_before_the_engine_is_given_back(tmp_path):
    """OMNI-0646: close() must not free ncnn memory under a reading thread."""
    import threading

    import cv2
    import numpy as np

    order: list[str] = []
    reading, release = threading.Event(), threading.Event()
    adapter = _adapter(tmp_path)
    adapter._engine = _BlockingEngine(order, reading, release)  # noqa: SLF001
    image = tmp_path / "shot.png"
    cv2.imwrite(str(image), np.full((8, 8, 3), 255, dtype=np.uint8))

    waited = asyncio.run(_cancel_while_reading(adapter, _ingested(image), reading, release))

    assert waited is True
    assert order == ["read-returned", "engine-closed"]


def test_a_cancelled_pdf_closes_its_document_only_after_the_page_is_read(tmp_path, monkeypatch):
    """OMNI-0646: PyMuPDF frees page structures a reader may still be walking."""
    import threading

    pymupdf = pytest.importorskip("pymupdf")

    document = pymupdf.open()
    document.new_page()  # a scan: no text layer, so it is rendered and read
    source = tmp_path / "scan.pdf"
    document.save(str(source))
    document.close()

    order: list[str] = []
    reading, release = threading.Event(), threading.Event()
    opened = pymupdf.open
    monkeypatch.setattr(pymupdf, "open", lambda path: _RecordingDocument(opened(path), order))
    adapter = _adapter(tmp_path)
    adapter._engine = _BlockingEngine(order, reading, release)  # noqa: SLF001

    waited = asyncio.run(_cancel_while_reading(adapter, _ingested(source), reading, release))

    assert waited is True
    # The document is given back only once the render and read that walk its
    # pages have come back out of the worker thread.
    assert order == ["read-returned", "document-closed", "engine-closed"]


@pytest.mark.parametrize(
    "edges",
    [
        (float("nan"), 0, 3, 5),
        (0, 1, float("inf"), 5),
        (-10, 0, -2, 5),
        (12, 0, 13, 2),
        (1.8, 2, 1.3, 4),
        (1.5, 2, 1.5, 4),
        (0, 2.5, 3, 2.5),
        (0, 2.8, 3, 2.4),
    ],
)
def test_omni_0630_invalid_native_regions_cannot_be_indexed(edges):
    from omnitensor.plugins.ocr_extraction import _image_block

    with pytest.raises(EventWorkloadError) as failure:
        _image_block(SimpleNamespace(text="word", bounding_box=lambda: edges), 8, 8)
    assert failure.value.code == "ocr-failed"


@given(
    x=st.integers(0, 7), y=st.integers(0, 7), width=st.integers(1, 16), height=st.integers(1, 16)
)
def test_omni_0630_native_regions_stay_within_the_original_image(x, y, width, height):
    from omnitensor.plugins.ocr_extraction import _image_block

    edges = (x + 0.1, y + 0.25, x + width, y + height)
    region = _image_block(SimpleNamespace(text="exact", bounding_box=lambda: edges), 8, 8)
    assert (region.x, region.y) == (x, y)
    assert (region.width, region.height) == (min(width, 8 - x), min(height, 8 - y))
    assert region.text == "exact"


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [None, b"", b"invalid image"])
async def test_omni_0630_encoded_image_rejects_unreadable_selection(tmp_path, data):
    with pytest.raises(EventWorkloadError) as failure:
        await _adapter(tmp_path).image_page(data)
    assert failure.value.code == "source-invalid"


@pytest.mark.asyncio
async def test_omni_0630_native_decoder_error_is_a_named_source_refusal(tmp_path, monkeypatch):
    from unittest.mock import Mock

    import cv2

    monkeypatch.setattr(cv2, "imdecode", Mock(side_effect=cv2.error("decoder refused")))
    with pytest.raises(EventWorkloadError) as failure:
        await _adapter(tmp_path).image_page(b"selected")
    assert failure.value.code == "source-invalid"


INTEGRATED = (0x1002, 0x164E)
DISCRETE = (0x1002, 0x73FF)


def _ncnn(cards):
    return SimpleNamespace(
        get_gpu_count=lambda: len(cards),
        get_gpu_info=lambda index: SimpleNamespace(
            device_name=lambda: cards[index][0],
            type=lambda: cards[index][1],
            vendor_id=lambda: cards[index][2][0],
            device_id=lambda: cards[index][2][1],
        ),
    )


def test_two_visible_cards_pin_the_engine_to_the_workloads_card(monkeypatch):
    """OMNI-0685: left without a device, vulkanocr took the most capable card it
    could see. With both cards visible the pin is the chosen card, by identity."""
    monkeypatch.setitem(
        sys.modules,
        "ncnn",
        _ncnn((("AMD Radeon 610M", 1, INTEGRATED), ("AMD Radeon RX 6600 XT", 0, DISCRETE))),
    )
    quiet = Device(
        id="gpu-renderD128",
        backend="gpu",
        name="AMD GPU",
        kind="dri",
        vendor="0x1002",
        hardware_id="0x73ff",
        drives_display=False,
    )
    monkeypatch.setattr(gpu_choice, "chosen_gpu", lambda: quiet)

    pin = real_workload_device()

    assert (pin.index, pin.name, pin.device_id) == (1, "AMD Radeon RX 6600 XT", DISCRETE[1])


def test_no_card_for_the_workload_is_a_named_refusal(monkeypatch):
    monkeypatch.setitem(sys.modules, "ncnn", _ncnn(()))

    with pytest.raises(EventWorkloadError) as error:
        real_workload_device()

    assert error.value.code == "ocr-no-device"


def test_a_given_pin_is_the_engines_and_its_card_is_read_before_any_page(tmp_path, monkeypatch):
    """The OCR check hands the adapter the card it holds the lease for, and
    reads which card the engine loaded on before it reads anything."""
    import vulkanocr.engine as engine_module

    built = []

    class Engine:
        def __init__(self, _models, **kwargs):
            self.device_name = kwargs["device"].name
            self.reads = 0
            built.append(self)

        def close(self):
            return None

    monkeypatch.setattr(engine_module, "OcrEngine", Engine)
    monkeypatch.setattr(ocr_extraction, "workload_device", pytest.fail)
    pin = SimpleNamespace(name="AMD Radeon RX 6600 XT")
    adapter = VulkanOcrExtractionAdapter(
        tmp_path / "det.param", tmp_path / "rec.param", tmp_path / "keys.txt", device=lambda: pin
    )

    assert adapter.device_name() == "AMD Radeon RX 6600 XT"
    assert adapter.device_name() == "AMD Radeon RX 6600 XT"
    assert len(built) == 1 and built[0].reads == 0


def test_the_engine_pin_carries_the_cards_identity():
    pin = ocr_extraction.engine_pin(
        gpu_choice.VulkanDevice(1, "AMD Radeon RX 6600 XT", 0, *DISCRETE)
    )

    assert (pin.index, pin.name, pin.kind, pin.vendor_id, pin.device_id) == (
        1,
        "AMD Radeon RX 6600 XT",
        0,
        *DISCRETE,
    )


def test_without_vulkanocr_there_is_no_pin(monkeypatch):
    monkeypatch.setitem(sys.modules, "vulkanocr.device", None)

    with pytest.raises(EventWorkloadError) as error:
        ocr_extraction.engine_pin(gpu_choice.VulkanDevice(0, "card", 0))

    assert error.value.code == "adapter-unavailable"


class _Bootstrap:
    """Finds the OCR artifacts it holds, and nothing else."""

    def __init__(self, tmp_path, *held):
        self._held = {
            identifier: SimpleNamespace(path=tmp_path / identifier / "model.param")
            for identifier in held
        }

    def find_artifact(self, identifier):
        return self._held.get(identifier)


def test_the_pinned_pair_is_one_reader_for_every_ocr_suffix(tmp_path):
    """OMNI-0680: the one assembly every workload that reads scans uses."""
    bootstrap = _Bootstrap(
        tmp_path, ocr_extraction.OCR_DET_ARTIFACT_ID, ocr_extraction.OCR_REC_ARTIFACT_ID
    )

    adapters = ocr_extraction.pinned_ocr_adapters(bootstrap)

    assert tuple(adapters) == (".pdf", ".png", ".jpg", ".jpeg", ".webp")
    (reader,) = set(adapters.values())
    assert isinstance(reader, VulkanOcrExtractionAdapter)
    rec = tmp_path / ocr_extraction.OCR_REC_ARTIFACT_ID
    assert reader._det_param == tmp_path / ocr_extraction.OCR_DET_ARTIFACT_ID / "model.param"
    assert reader._rec_param == rec / "model.param"
    assert reader._dictionary == rec / "labels.txt"
    # Built, not loaded: the engine comes up on the first page it reads.
    assert reader._engine is None


@pytest.mark.parametrize(
    "held",
    [(), (ocr_extraction.OCR_DET_ARTIFACT_ID,), (ocr_extraction.OCR_REC_ARTIFACT_ID,)],
)
def test_without_the_whole_pair_there_is_no_reader(tmp_path, held):
    """Found rather than required: half a pair is no reader, and the worker
    still starts on its text-layer adapters."""
    assert ocr_extraction.pinned_ocr_adapters(_Bootstrap(tmp_path, *held)) is None
