"""Verbatim OCR extraction for selected images and scanned pages.

The ask workload's grounding store must hold source text, not a model's
claim about it — so this adapter reads pixels through the VulkanOCR engine
(deterministic, verbatim, the same PP-OCRv6 pair the media lane pins) and
never through a vision model, whose reading would give hallucinated quotes
citations (OMNI-0615, owner direction 2026-08-22).

A selected image is read directly. A PDF page keeps its text layer when it
has one; a page without one — a scan — is rendered and read the same way.
The previous image path went through PyMuPDF's Tesseract binding: CPU OCR,
which the isolated worker does not carry either, so a selected screenshot
failed with "OCR is unavailable in the isolated worker". That binding is gone
(OMNI-0680); every workload that reads selected images or scans does it here.
"""

from __future__ import annotations

import asyncio
import math
import threading
from collections.abc import AsyncIterator, Callable
from pathlib import Path

from ..executors.vulkan import VulkanDevice
from ..gpu_choice import GpuChoiceError, worker_vulkan_device
from .event_workload import EventWorkloadError
from .extraction import AdapterKind, BlockKind, LayoutBlock, PageContent
from .ingestion import IngestedFile

# Rendered resolution for a page with no text layer: matches the media
# pipeline's render bound; the engine's own detector letterboxes further.
_SCAN_RENDER_DPI = 200

# The pinned PP-OCRv6 pair, as a workload's manifest declares it: fixed-role
# artifacts beside its model, mounted from the same store the media lane
# installs them into.
OCR_DET_ARTIFACT_ID = "ppocrv6-medium-det"
OCR_REC_ARTIFACT_ID = "ppocrv6-medium-rec"
# What the adapter reads: a PDF (its scanned pages) and the image formats.
OCR_SUFFIXES = (".pdf", ".png", ".jpg", ".jpeg", ".webp")


def _image_block(line, width: int, height: int) -> LayoutBlock:
    """Enclose the native line in whole original-image pixels."""
    edges = line.bounding_box()
    if not all(math.isfinite(edge) for edge in edges):
        raise EventWorkloadError("ocr-failed", "OCR returned nonfinite image coordinates")
    left, top, right, bottom = edges
    if right <= left or bottom <= top:
        raise EventWorkloadError("ocr-failed", "OCR returned an empty image region")
    x, y = max(0, math.floor(left)), max(0, math.floor(top))
    end_x, end_y = min(width, math.ceil(right)), min(height, math.ceil(bottom))
    if end_x <= x or end_y <= y:
        raise EventWorkloadError("ocr-failed", "OCR returned an empty image region")
    return LayoutBlock(BlockKind.OTHER, x, y, end_x - x, end_y - y, line.text)


class VulkanOcrExtractionAdapter:
    """Images and scanned PDF pages as verbatim, citable page text."""

    kind = AdapterKind.OCR

    def __init__(
        self,
        det_param: Path,
        rec_param: Path,
        dictionary: Path,
        *,
        device: Callable[[], object] | None = None,
    ) -> None:
        """``device`` gives the engine's pin; None asks :func:`workload_device`.

        A worker leaves it out. The OCR check passes the card it took the
        lease for, so the lease and the load are about the same card.
        """
        self._det_param = Path(det_param)
        self._rec_param = Path(rec_param)
        self._dictionary = Path(dictionary)
        # One engine serves however many sources and pages a request
        # extracts (OMNI-0621): it was being rebuilt per page, which priced
        # a twenty-page scan at twenty model loads. The workload closes it
        # after its extraction phase, so the ~700 MiB never lingers into
        # embedding or generation.
        self._engine = None
        self._device = device
        # Held by whichever thread is inside the engine, and by close() before
        # it frees one: ncnn allocations released under a reading thread are a
        # native crash rather than an exception (OMNI-0646).
        self._engine_lock = threading.Lock()

    async def pages(self, item: IngestedFile) -> AsyncIterator[PageContent]:
        path = Path(item.path)
        if path.suffix.lower() == ".pdf":
            async for page in self._pdf_pages(path):
                yield page
            return
        yield await self._in_thread(self._read_image_file, path)

    async def _pdf_pages(self, path: Path) -> AsyncIterator[PageContent]:
        try:
            import pymupdf  # type: ignore[import-not-found]  # noqa: PLC0415 - deferred: an optional or heavy dependency
        except ImportError as error:
            raise EventWorkloadError(
                "adapter-unavailable", "install the documents extra for PDF extraction"
            ) from error
        document = await self._in_thread(pymupdf.open, path)
        try:
            for index in range(document.page_count):
                page = document[index]
                text = await self._in_thread(page.get_text, "text")
                read_as = "text"
                if not text.strip():
                    # A scan: no text layer to quote, so the rendered page is
                    # read the same way a selected image is.
                    text = await self._in_thread(self._read_rendered_page, page)
                    read_as = "ocr"
                yield PageContent(index + 1, text, read_as=read_as)
        finally:
            # Reached on cancellation too, and by then no thread is left
            # inside the document: PyMuPDF frees the page structures this
            # close() releases, and a reader still walking them crashes the
            # worker rather than raising in it.
            await self._in_thread(document.close)

    async def _in_thread(self, function, *arguments):
        """Blocking engine work that cancellation does not abandon.

        `asyncio.to_thread()` answers a cancelled await immediately while its
        worker thread stays inside ncnn and PyMuPDF, and the cleanup that
        follows a cancelled extraction closes exactly those handles
        (`document_qa._extract_spans`, `file_operations`), so the native
        resources were being freed under a thread still reading through them.

        The call is shielded and, when the await is cancelled, waited for
        before the cancellation continues: one side owns the handles at a
        time, and the wait is bounded by the page already being read rather
        than by the rest of the request.
        """
        pending = asyncio.ensure_future(asyncio.to_thread(function, *arguments))
        try:
            return await asyncio.shield(pending)
        except asyncio.CancelledError:
            await asyncio.wait((pending,))
            # Retrieved so a failure inside the abandoned call is not reported
            # by asyncio as an unhandled error at collection time; the
            # cancellation is what the caller is being told about.
            if not pending.cancelled():
                pending.exception()
            raise

    def _read_rendered_page(self, page) -> str:
        import numpy  # noqa: PLC0415 - deferred: arrives with the engine

        pixmap = page.get_pixmap(dpi=_SCAN_RENDER_DPI, alpha=False)
        image = numpy.frombuffer(pixmap.samples, dtype=numpy.uint8).reshape(
            pixmap.height, pixmap.width, pixmap.n
        )
        if pixmap.n != 3:
            image = numpy.ascontiguousarray(image[:, :, :3])
        return self._read_array(numpy.ascontiguousarray(image))

    async def image_page(self, encoded: bytes) -> PageContent:
        """Read the exact immutable image bytes supplied by the visual index caller."""
        return await self._in_thread(self._decode_page, encoded)

    def _decode_page(self, encoded: bytes) -> PageContent:
        import cv2  # noqa: PLC0415
        import numpy  # noqa: PLC0415

        if not isinstance(encoded, bytes) or not encoded:
            raise EventWorkloadError("source-invalid", "OCR requires non-empty image bytes")
        try:
            image = cv2.imdecode(numpy.frombuffer(encoded, dtype=numpy.uint8), cv2.IMREAD_COLOR)
        except cv2.error as error:
            raise EventWorkloadError(
                "source-invalid", "cannot decode the selected image"
            ) from error
        if image is None:
            raise EventWorkloadError("source-invalid", "cannot decode the selected image")
        return self._image_page(image)

    def _read_image_file(self, path: Path) -> PageContent:
        import cv2  # noqa: PLC0415 - deferred: arrives with the engine

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise EventWorkloadError("source-invalid", f"cannot read an image from {path.name}")
        return self._image_page(image)

    def _image_page(self, image) -> PageContent:
        import numpy  # noqa: PLC0415

        lines = self._read_lines(numpy.ascontiguousarray(image[:, :, ::-1]))
        height, width = image.shape[:2]
        blocks = tuple(_image_block(line, width, height) for line in lines)
        return PageContent(1, "\n".join(line.text for line in lines), blocks, read_as="ocr")

    def _read_array(self, rgb) -> str:
        return "\n".join(line.text for line in self._read_lines(rgb))

    def _read_lines(self, rgb):
        """Return the engine's immutable Python text and geometry after the native read."""
        try:
            with self._engine_lock:
                result = self._ensure_engine().read(rgb)
        except EventWorkloadError:
            raise
        except BaseException as error:  # noqa: BLE001 - mapped into the adapter's vocabulary
            # The engine's own refusals carry stable codes; they cross into
            # this adapter's error domain instead of escaping raw (OMNI-0621).
            code = getattr(error, "code", "") or "ocr-failed"
            raise EventWorkloadError(str(code), str(error)) from error
        return result.lines

    def _ensure_engine(self):
        if self._engine is not None:
            return self._engine
        try:
            from vulkanocr import models_for_port  # noqa: PLC0415 - optional lane
            from vulkanocr.engine import OcrEngine  # noqa: PLC0415
        except ImportError as error:
            raise EventWorkloadError(
                "adapter-unavailable", "the vulkanocr engine is not installed"
            ) from error
        # The port is named, not restated (OMNI-0622/VOCR-0061).
        models = models_for_port("avafly-v6", self._det_param, self._rec_param, self._dictionary)
        self._engine = OcrEngine(models, device=(self._device or workload_device)())
        return self._engine

    def device_name(self) -> str:
        """The card the engine is loaded on, loading it first if need be.

        Read before any page, so a check can refuse a card nobody chose
        before it has done any work on it.
        """
        with self._engine_lock:
            return self._ensure_engine().device_name

    def close(self) -> None:
        """Give the engine back; the workload calls this after extraction.

        The lock is what makes this safe next to a reading thread: a caller
        closing while a page is still being read waits for that page instead
        of freeing the engine underneath it.
        """
        with self._engine_lock:
            engine, self._engine = self._engine, None
            if engine is not None:
                engine.close()


def workload_device():
    """The card this workload was given, as the OCR engine's pin (OMNI-0685).

    Never left to the engine: given no device, vulkanocr takes the most
    capable card it can see, which is a ranking, not the workload's card.
    The pin carries the card's identity with its index, so the engine refuses
    rather than load on a different card under that index.
    """
    try:
        import ncnn  # noqa: PLC0415 - arrives with the engine
    except ImportError as error:
        raise EventWorkloadError(
            "adapter-unavailable", "the vulkanocr engine is not installed"
        ) from error
    try:
        chosen = worker_vulkan_device(ncnn)
    except GpuChoiceError as error:
        raise EventWorkloadError("ocr-no-device", str(error)) from error
    return engine_pin(chosen)


def engine_pin(chosen: VulkanDevice):
    """The vulkanocr pin for a chosen card: its index and its identity.

    The identity is what makes the engine refuse, before it loads a net, a
    card that is not this one under the same index.
    """
    try:
        from vulkanocr.device import VulkanDevice as Pin  # noqa: PLC0415 - optional lane
    except ImportError as error:
        raise EventWorkloadError(
            "adapter-unavailable", "the vulkanocr engine is not installed"
        ) from error
    return Pin(chosen.index, chosen.name, chosen.kind, chosen.vendor_id, chosen.device_id)


def pinned_ocr_adapters(bootstrap) -> dict[str, VulkanOcrExtractionAdapter] | None:
    """One VulkanOCR reader for every OCR suffix, when the pinned pair is here.

    Found rather than required: a workload whose OCR pair is not installed
    still starts, reads text layers, and refuses a page with none — the
    worker does not fail to start over a scan nobody has selected.
    """
    det = bootstrap.find_artifact(OCR_DET_ARTIFACT_ID)
    rec = bootstrap.find_artifact(OCR_REC_ARTIFACT_ID)
    if det is None or rec is None:
        return None
    reader = VulkanOcrExtractionAdapter(det.path, rec.path, rec.path.parent / "labels.txt")
    return dict.fromkeys(OCR_SUFFIXES, reader)


__all__ = [
    "OCR_DET_ARTIFACT_ID",
    "OCR_REC_ARTIFACT_ID",
    "OCR_SUFFIXES",
    "VulkanOcrExtractionAdapter",
    "engine_pin",
    "pinned_ocr_adapters",
]
