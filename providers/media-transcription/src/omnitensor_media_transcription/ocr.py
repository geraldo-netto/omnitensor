"""Best-effort OCR enrichment: exact glyphs with coordinates, never a gate.

The VulkanOCR engine reads a rendered frame in ~100 ms and answers with the
one thing the vision model structurally cannot: pixel coordinates per line.
It is an enricher by owner decision (2026-08-22, OMNI-0609): nothing it
finds, and nothing that goes wrong with it, may gate, replace, or delay the
vision model. That contract is enforced here once — no code path in this
module raises into a job. Every failure becomes an :class:`OcrRefusal`
carrying a stable code the receipt can name.

Placement and lifetime: the engine runs on the one card the workload was
given — the render node the service mounted into this worker, or, run
outside the sandbox, the card `omnitensor.gpu_choice` names — and on no other.
It is built per frame inside the worker that already holds the lease and
given back, so its ~700 MiB never sits beside a loaded 9B. A resident lane on
the second-ranked device used to run whenever two cards were visible
(OMNI-0610); rank put it on the card driving the monitor, and it is gone
(OMNI-0685).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from omnitensor.gpu_choice import GpuChoiceError, worker_vulkan_device


@dataclass(frozen=True, slots=True)
class OcrRefusal:
    """Why enrichment is not available, said once and carried in receipts."""

    code: str
    detail: str


@dataclass(frozen=True, slots=True)
class OcrReading:
    """What the lane found on one frame; the merge seam reads ``lines``."""

    lines: tuple


class _RefusalError(RuntimeError):
    """A refusal with its own code, carried to `read` as itself."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.refusal = OcrRefusal(code, detail)


def _code_for(error: BaseException) -> str:
    code = getattr(error, "code", "")
    if isinstance(code, str) and code:
        return f"ocr-{code}"
    if isinstance(error, ImportError):
        return "ocr-runtime-missing"
    return "ocr-failed"


def _load_image(image_path: Path):
    import cv2  # noqa: PLC0415 - arrives with the vulkanocr dependency
    import numpy  # noqa: PLC0415

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read an image from {image_path}")
    return numpy.ascontiguousarray(image[:, :, ::-1])


def _build_engine(det_param: Path, rec_param: Path, dictionary: Path, device):
    from vulkanocr import models_for_port  # noqa: PLC0415 - optional lane
    from vulkanocr.engine import OcrEngine  # noqa: PLC0415

    # The port is named, not restated: its blob names and blank convention
    # come from vulkanocr's own registry (OMNI-0622/VOCR-0061).
    models = models_for_port("avafly-v6", det_param, rec_param, dictionary)
    return OcrEngine(models, device=device)


def workload_device():
    """The card this workload was given, as the engine's pin.

    Never left to the engine: given no device, vulkanocr takes the
    most capable it can see, which is a ranking, not the workload's card.
    The pin carries the card's identity as well as its index, so the
    engine refuses rather than load on a different card under that index.
    """
    import ncnn  # noqa: PLC0415 - optional lane
    from vulkanocr.device import VulkanDevice  # noqa: PLC0415

    try:
        chosen = worker_vulkan_device(ncnn)
    except GpuChoiceError as error:
        raise _RefusalError("ocr-no-device", str(error)) from error
    return VulkanDevice(chosen.index, chosen.name, chosen.kind, chosen.vendor_id, chosen.device_id)


class VulkanOcr:
    """The enrichment lane over vulkanocr\'s engine, built to refuse politely.

    ``det_param``/``rec_param``/``dictionary`` are the mounted artifact
    paths, or ``None`` when the artifacts are not installed — absence is the
    common state on an existing deployment and is a refusal, not an error.
    Everything is built lazily on the first read, so a worker whose machine
    cannot serve OCR pays nothing for the attempt after the first.
    """

    def __init__(
        self,
        det_param: Path | None,
        rec_param: Path | None,
        dictionary: Path | None,
        *,
        device=None,
    ) -> None:
        """``device`` is the engine's pin; None asks :func:`workload_device`
        on the first read. The OCR check passes the card it holds the lease
        for, so the lease and the load are about the same card."""
        self._det_param = det_param
        self._rec_param = rec_param
        self._dictionary = dictionary
        # The workload's card, found on the first read and kept: which card
        # a worker was given does not change under it.
        self._device = device
        self._refusal: OcrRefusal | None = None
        if det_param is None or rec_param is None or dictionary is None:
            self._refusal = OcrRefusal(
                "ocr-artifacts-unmounted",
                "the PP-OCRv6 artifacts are not installed; visual answers are model-only",
            )

    def read(self, image_path: Path):
        """Every text line on one rendered frame, or why there is none.

        Returns :class:`OcrReading` on success and :class:`OcrRefusal`
        otherwise. A refusal to even start is remembered: once no card can be
        found for the engine, later reads answer immediately instead of
        retrying a broken stack. A single failed frame refuses alone.
        """
        if self._refusal is not None:
            return self._refusal
        try:
            self._place()
        except BaseException as error:  # noqa: BLE001 - the refusal is the report
            self._refusal = _refusal_for(error)
            return self._refusal
        try:
            return self._shared_read(image_path)
        except BaseException as error:  # noqa: BLE001 - the refusal is the report
            return _refusal_for(error)

    def _place(self) -> None:
        if self._device is None:
            self._device = workload_device()

    def _shared_read(self, image_path: Path):
        """Build on the workload's card, read, give back — never held beside the 9B."""
        engine = _build_engine(self._det_param, self._rec_param, self._dictionary, self._device)
        try:
            return OcrReading(tuple(engine.read(_load_image(image_path)).lines))
        finally:
            engine.close()


def _refusal_for(error: BaseException) -> OcrRefusal:
    return getattr(error, "refusal", None) or OcrRefusal(_code_for(error), str(error))


__all__ = ["OcrReading", "OcrRefusal", "VulkanOcr"]
