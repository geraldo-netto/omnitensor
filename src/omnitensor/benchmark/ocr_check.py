"""Read one printed line through the OCR lanes on the policy's card, under its lease.

    python -m omnitensor.benchmark.ocr_check --models DIR

``DIR`` holds the PP-OCRv6 pair and its dictionary
(``PP_OCRv6_medium_det.param``/``.bin``, ``PP_OCRv6_medium_rec.param``/``.bin``,
``ppocr_keys_v6.txt``).

These reads were pytest tests (OMNI-0691). A plain ``pytest`` of their files
loaded the models on a GPU, outside the per-card lease every benchmark takes,
without confirming which card answered; run by mistake beside a benchmark on
the same card, each run died in native code. So the live read is here, with
the harness's discipline:

1. the card is the policy's — the default a person chose from the client,
   else a card that drives no display — and never one that drives a display;
2. its per-card lease (the one the benchmarks take) is held before anything
   loads, and a run waits for it rather than share the card;
3. the engine is pinned to that card's Vulkan identity, refuses another
   before it loads a net, and the card it loaded on is compared with the
   chosen one before any page is read.

Changes nothing: no policy, no receipt, no installed artifact.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from .. import paths
from ..card_lease import card_lease_path
from ..discovery import Device, DiscoveryPaths
from ..executors.vulkan import VulkanDevice, VulkanSelectionError, select_vulkan_device
from ..gpu_choice import GpuChoiceError, chosen_gpu, describe, vulkan_request

TEXT = "Vulkan 1234"
DETECTOR = "PP_OCRv6_medium_det.param"
RECOGNISER = "PP_OCRv6_medium_rec.param"
DICTIONARY = "ppocr_keys_v6.txt"


class CheckError(RuntimeError):
    """The check refused to start, or a lane answered wrongly."""


def placed(
    *,
    runtime=None,
    discovery: DiscoveryPaths | None = None,
    policy_path: Path | str | None = None,
) -> tuple[Device, VulkanDevice]:
    """The policy's card, and the Vulkan device that is that card.

    Asked of discovery and ncnn's enumeration only: nothing is loaded here.
    """
    try:
        card = chosen_gpu(discovery=discovery, policy_path=policy_path)
    except GpuChoiceError as refusal:
        raise CheckError(str(refusal)) from refusal
    if card.drives_display:
        raise CheckError(
            f"{describe(card)}: no model runs on the card that drives the monitors; "
            "choose another default GPU from the client"
        )
    try:
        device = select_vulkan_device(runtime or _ncnn(), vulkan_request(card))
    except VulkanSelectionError as refusal:
        raise CheckError(str(refusal)) from refusal
    return card, device


def _ncnn():
    try:
        import ncnn  # noqa: PLC0415 - optional: the [gpu] extra
    except ImportError as error:
        raise CheckError("ncnn is needed to find the card's Vulkan device") from error
    return ncnn


@contextmanager
def held(lease: Path, say: Callable[[str], None]) -> Iterator[None]:
    """Hold the card's lease for the whole block, waiting for it if it is taken."""
    with lease.open("a+b") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            say(f"waiting for {lease}: another job holds this card")
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def sample(directory: Path) -> Path:
    """A white strip with :data:`TEXT` printed on it, as a PNG."""
    import cv2  # noqa: PLC0415 - arrives with the OCR engine
    import numpy as np  # noqa: PLC0415

    image = np.full((80, 640, 3), 255, dtype=np.uint8)
    cv2.putText(image, TEXT, (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    shot = directory / "shot.png"
    cv2.imwrite(str(shot), image)
    return shot


def _confirm(device: VulkanDevice, loaded: str, lane: str) -> None:
    if loaded.strip().casefold() != device.name.strip().casefold():
        raise CheckError(f"{lane}: chose {device.name!r} but the engine loaded on {loaded!r}")


def read_extraction(models: Path, device: VulkanDevice, shot: Path) -> list[str]:
    """The event-extraction and ask-selected-files reader, on ``device`` only."""
    from ..plugins.ingestion import IngestedFile  # noqa: PLC0415
    from ..plugins.ocr_extraction import (  # noqa: PLC0415
        VulkanOcrExtractionAdapter,
        engine_pin,
    )

    pin = engine_pin(device)
    adapter = VulkanOcrExtractionAdapter(
        models / DETECTOR, models / RECOGNISER, models / DICTIONARY, device=lambda: pin
    )
    try:
        _confirm(device, adapter.device_name(), "extraction")
        item = IngestedFile(str(shot), shot.stat().st_size, 0, shot.suffix.lower(), "")

        async def read() -> list[str]:
            pages = [page async for page in adapter.pages(item)]
            again = await adapter.image_page(shot.read_bytes())
            return [page.text for page in pages] + [again.text]

        return asyncio.run(read())
    except CheckError:
        raise
    except Exception as error:  # noqa: BLE001 - every refusal is reported, by its lane
        raise CheckError(f"extraction: {error}") from error
    finally:
        adapter.close()


def read_media(models: Path, device: VulkanDevice, shot: Path) -> list[str] | None:
    """The media lane's reader on ``device``, or None when it is not installed.

    That reader builds its engine per frame, so the pin is the confirmation:
    the engine refuses any other card before it loads a net.
    """
    try:
        from omnitensor_media_transcription.ocr import (  # noqa: PLC0415 - provider is optional
            OcrReading,
            VulkanOcr,
        )
    except ImportError:
        return None
    from ..plugins.ocr_extraction import engine_pin  # noqa: PLC0415

    reader = VulkanOcr(
        models / DETECTOR, models / RECOGNISER, models / DICTIONARY, device=engine_pin(device)
    )
    result = reader.read(shot)
    if not isinstance(result, OcrReading):
        raise CheckError(f"media: {result.code}: {result.detail}")
    return [line.text for line in result.lines]


def check(
    models: Path,
    *,
    lease_root: Path,
    say: Callable[[str], None],
    runtime=None,
    discovery: DiscoveryPaths | None = None,
    policy_path: Path | str | None = None,
) -> dict[str, list[str] | None]:
    """Read :data:`TEXT` through every installed OCR lane; refuse any wrong answer."""
    card, device = placed(runtime=runtime, discovery=discovery, policy_path=policy_path)
    say(f"reading on {describe(card)}: {device.name}, Vulkan index {device.index}")
    with tempfile.TemporaryDirectory(prefix="omnitensor-ocr-check-") as temporary:
        shot = sample(Path(temporary))
        with held(card_lease_path(lease_root, card.id), say):
            answers = {
                "extraction": read_extraction(models, device, shot),
                "media": read_media(models, device, shot),
            }
    for lane, lines in answers.items():
        if lines is None:
            say(f"{lane}: not installed here; not read")
        elif not lines or any(line != TEXT for line in lines):
            raise CheckError(f"{lane}: read {lines!r}, expected {TEXT!r}")
        else:
            say(f"{lane}: read {TEXT!r} exactly")
    return answers


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnitensor-ocr-check",
        description="Read one printed line through the OCR lanes on the policy's card.",
    )
    parser.add_argument("--models", type=Path, required=True, help="the PP-OCRv6 pair's directory")
    parser.add_argument(
        "--lease-root",
        type=Path,
        default=Path(paths.ACCELERATOR_LEASE_ROOT).expanduser(),
        help="where the per-card GPU lease is taken",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parser().parse_args(argv)

    def say(message: str) -> None:
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)

    try:
        check(arguments.models, lease_root=arguments.lease_root, say=say)
    except CheckError as refusal:
        say(str(refusal))
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    sys.exit(main())
