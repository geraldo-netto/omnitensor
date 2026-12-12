"""Measure the OCR-enriched visual pipeline end to end (OMNI-0612).

Drives the real EnrichedVisualTranscriber — the Qwen vision model, and the
VulkanOCR lane on the card `omnitensor.gpu_choice` names — over
a set of images, and reports what the enrichment costs and what it adds:

- wall clock per frame: vision model alone vs enriched (the difference is
  the lane's true cost on that card);
- the always-runs rule observed live: the model's answer is byte-identical
  with and without the lane;
- what the lane adds: line count with coordinates, and its text against the
  model's reading.

The card is the policy's, chosen as `python -m omnitensor.benchmark.ocr_check`
chooses it (the default a person chose from the client, else a card that
drives no display) and refused if it drives a display. That card's per-card
lease, the one every benchmark and job takes, is held for the whole run, so
this never shares a card with another measurement (OMNI-0693); the OCR engine
is pinned to the card, and the vision model must load on it too.

Usage (paths are this machine's; every artifact is somebody's choice):
  .venv/bin/python scripts/measure-ocr-enrichment.py \
      --vision-model /backups/disk2/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf \
      --vision-projector /backups/disk2/models/qwen3.5-9b/mmproj-F16.gguf \
      --ocr-models /backups/disk2/projects/cinnamon/vulkanocr/PaddleOCR-ncnn-CPP/models \
      IMAGE [IMAGE ...]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

from omnitensor import paths


def main() -> int:
    from omnitensor.benchmark import ocr_check
    from omnitensor.card_lease import card_lease_path
    from omnitensor.gpu_choice import describe

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision-model", type=Path, required=True)
    parser.add_argument("--vision-projector", type=Path, required=True)
    parser.add_argument("--ocr-models", type=Path, required=True)
    parser.add_argument(
        "--lease-root",
        type=Path,
        default=Path(paths.ACCELERATOR_LEASE_ROOT).expanduser(),
        help="where the per-card GPU lease is taken",
    )
    parser.add_argument("images", nargs="+", type=Path)
    arguments = parser.parse_args()

    try:
        # Asked of discovery and ncnn's listing only: nothing loads here.
        card, device = ocr_check.placed()
    except ocr_check.CheckError as refusal:
        print(f"refused: {refusal}", flush=True)
        return 1
    print(f"measuring on {describe(card)}: {device.name}, Vulkan index {device.index}", flush=True)
    # The card's own lease, held from before the first load until the last
    # model is given back: the lease a benchmark or a job on this card holds.
    with ocr_check.held(card_lease_path(arguments.lease_root, card.id), _say):
        asyncio.run(_measure(arguments, device))
    return 0


def _say(message: str) -> None:
    print(message, flush=True)


class _HeldByThisRun:
    """The per-card lease, lent to the vision model while this run holds it.

    The model takes its lease per load. Locking the same file again from this
    process would wait on this run's own lock, and a lease of its own is what
    let it share the card with a benchmark; it is held already, so taking it
    is nothing and so is giving it back.
    """

    def acquire(self) -> None:
        return None

    def release(self, _stream) -> None:
        return None


async def _measure(arguments: argparse.Namespace, device) -> None:
    from omnitensor_media_transcription.enrichment import EnrichedVisualTranscriber
    from omnitensor_media_transcription.models import QwenVulkanVisualTranscriber
    from omnitensor_media_transcription.ocr import VulkanOcr

    from omnitensor.plugins import ocr_extraction

    qwen = QwenVulkanVisualTranscriber(
        arguments.vision_model, arguments.vision_projector, _HeldByThisRun()
    )
    try:
        ocr = VulkanOcr(
            arguments.ocr_models / "PP_OCRv6_medium_det.param",
            arguments.ocr_models / "PP_OCRv6_medium_rec.param",
            arguments.ocr_models / "ppocr_keys_v6.txt",
            # Pinned to the leased card: the engine refuses any other before
            # it loads a net.
            device=ocr_extraction.engine_pin(device),
        )
    except BaseException:
        await qwen.release()
        raise
    enriched = EnrichedVisualTranscriber(ocr, qwen)
    try:
        await _report(arguments.images, qwen, enriched, loaded=lambda: _on_the_leased_card(device))
    finally:
        # Every exit -- an answer, a refusal, Ctrl-C -- gives back the GPU
        # model; the OCR engine is given back after every frame.
        await enriched.release()


def _on_the_leased_card(device) -> None:
    """Refuse a vision model that loaded on a card other than the leased one.

    The model asks the policy for its card when it loads, as a worker does;
    a default changed since this run chose its card would put it on a card
    whose lease nobody here holds.
    """
    from omnitensor.gpu_choice import GGML_VISIBLE_DEVICES

    visible = os.environ.get(GGML_VISIBLE_DEVICES)
    if visible != str(device.index):
        raise RuntimeError(
            f"the vision model loaded on Vulkan index {visible}, not the leased card "
            f"{device.name!r} at index {device.index}; nothing measured is reported"
        )


async def _report(images, qwen, enriched, *, loaded: Callable[[], None]) -> None:
    from omnitensor_media_transcription.ocr import OcrRefusal

    from omnitensor.plugins.media_transcription import VisualFrame

    cancellation = SimpleNamespace(raise_if_cancelled=lambda: None, cancelled=False)
    model_ms: list[float] = []
    both_ms: list[float] = []
    for image in images:
        frame = VisualFrame(image, None)
        started = time.perf_counter()
        alone = await qwen.transcribe(frame, cancellation)
        model_ms.append((time.perf_counter() - started) * 1000)
        loaded()

        started = time.perf_counter()
        merged = await enriched.transcribe(frame, cancellation)
        both_ms.append((time.perf_counter() - started) * 1000)

        identical = (alone.visible_text, alone.description) == (
            merged.visible_text,
            merged.description,
        )
        print(f"\n== {image.name}")
        print(f"  model alone {model_ms[-1]:7.0f} ms; enriched {both_ms[-1]:7.0f} ms")
        print(f"  model answer unchanged by the lane: {identical}")
        if enriched.last_refusal is not None:
            refusal: OcrRefusal = enriched.last_refusal
            print(f"  ocr refused: {refusal.code}: {refusal.detail}")
        else:
            text = " ".join(line.text for line in merged.ocr_lines)
            print(f"  ocr lines: {len(merged.ocr_lines)}")
            print(f"  ocr text:  {text}")
        print(f"  model text: {merged.visible_text}")
    print(
        f"\nmedian: model alone {statistics.median(model_ms):.0f} ms, "
        f"enriched {statistics.median(both_ms):.0f} ms, "
        f"lane cost {statistics.median(both_ms) - statistics.median(model_ms):+.0f} ms"
    )


if __name__ == "__main__":
    raise SystemExit(main())
