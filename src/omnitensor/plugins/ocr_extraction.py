"""Verbatim OCR extraction for selected images and scanned pages.

The ask workload's grounding store must hold source text, not a model's
claim about it — so this adapter reads pixels through the VulkanOCR engine
(deterministic, verbatim, the same PP-OCRv6 pair the media lane pins) and
never through a vision model, whose reading would give hallucinated quotes
citations (OMNI-0615, owner direction 2026-08-22).

A selected image is read directly. A PDF page keeps its text layer when it
has one; a page without one — a scan — is rendered and read the same way.
The previous image path went through PyMuPDF's Tesseract binding, which the
isolated worker does not carry, so a selected screenshot failed with
"OCR is unavailable in the isolated worker"; this adapter is why it now
answers.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from pathlib import Path

from .event_workload import EventWorkloadError, PageContent
from .extraction import AdapterKind
from .ingestion import IngestedFile

# Rendered resolution for a page with no text layer: matches the media
# pipeline's render bound; the engine's own detector letterboxes further.
_SCAN_RENDER_DPI = 200


class VulkanOcrExtractionAdapter:
    """Images and scanned PDF pages as verbatim, citable page text."""

    kind = AdapterKind.OCR

    def __init__(self, det_param: Path, rec_param: Path, dictionary: Path) -> None:
        self._det_param = Path(det_param)
        self._rec_param = Path(rec_param)
        self._dictionary = Path(dictionary)
        # One engine serves however many sources and pages a request
        # extracts (OMNI-0621): it was being rebuilt per page, which priced
        # a twenty-page scan at twenty model loads. The workload closes it
        # after its extraction phase, so the ~700 MiB never lingers into
        # embedding or generation.
        self._engine = None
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
        text = await self._in_thread(self._read_image_file, path)
        yield PageContent(1, text)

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
                if not text.strip():
                    # A scan: no text layer to quote, so the rendered page is
                    # read the same way a selected image is.
                    text = await self._in_thread(self._read_rendered_page, page)
                yield PageContent(index + 1, text)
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

    def _read_image_file(self, path: Path) -> str:
        import cv2  # noqa: PLC0415 - deferred: arrives with the engine
        import numpy  # noqa: PLC0415

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise EventWorkloadError("source-invalid", f"cannot read an image from {path.name}")
        return self._read_array(numpy.ascontiguousarray(image[:, :, ::-1]))

    def _read_array(self, rgb) -> str:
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
        return "\n".join(line.text for line in result.lines)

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
        self._engine = OcrEngine(models)
        return self._engine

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


__all__ = ["VulkanOcrExtractionAdapter"]
