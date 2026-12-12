"""The read-text entry point's lane: the OCR engine and nothing else.

Owner decision (2026-12-12, OMNI-0508): reading the text a file shows runs
OCR only and never loads the vision model. The guarantee is structural, as
the merge seam's always-runs rule is: :class:`OcrTextReader` is built from the
OCR engine alone, so no code path of a text read can reach the model. A
refused read fails the job with the engine's own code rather than answering
an empty page, because "no text" and "could not read" must not read the same.
"""

from __future__ import annotations

import asyncio

from omnitensor.plugins.media_transcription import (
    MediaTranscriptionError,
    RecognisedLine,
    VisualFrame,
    VisualTranscript,
)
from omnitensor.plugins.protocol import CancellationToken

from .ocr import OcrRefusal, VulkanOcr
from .text import joined_visible_text


class OcrTextReader:
    """A VisualTranscriber whose answer is what OCR read, and where."""

    def __init__(self, ocr: VulkanOcr) -> None:
        self._ocr = ocr

    async def transcribe(
        self, frame: VisualFrame, cancellation: CancellationToken
    ) -> VisualTranscript:
        cancellation.raise_if_cancelled()
        reading = await asyncio.to_thread(self._ocr.read, frame.path)
        cancellation.raise_if_cancelled()
        if isinstance(reading, OcrRefusal):
            # The engine's detail can name a file; the code says enough.
            raise MediaTranscriptionError(reading.code, "the OCR engine could not read this")
        lines = tuple(_recognised(line) for line in reading.lines if line.text)
        # A rendered SVG's own <text> nodes are exact source data, so they
        # come first, as they do in the vision transcriber.
        text = joined_visible_text((frame.structured_text, "\n".join(line.text for line in lines)))
        return VisualTranscript(frame.timestamp_ms, text, "", ocr_lines=lines)

    async def release(self) -> None:
        # The OCR engine is given back after every frame (OMNI-0685), so
        # there is nothing held here.
        return None


def _recognised(line) -> RecognisedLine:
    return RecognisedLine(
        text=line.text,
        confidence=line.confidence,
        box_score=line.box_score,
        center_x=line.center_x,
        center_y=line.center_y,
        thickness=line.thickness,
        length=line.length,
        angle=line.angle,
        vertical=line.vertical,
    )


__all__ = ["OcrTextReader"]
