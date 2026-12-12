"""Composition root that wires the qualified multimedia transcription adapters."""

from __future__ import annotations

import asyncio

from omnitensor.plugins.media_transcription import (
    MediaProviderIdentity,
    MediaTranscriptionPlugin,
    TextReadingPorts,
)
from omnitensor.sdk import current_plugin_bootstrap

from .documents import DocumentPageTranscriber
from .enrichment import EnrichedVisualTranscriber
from .errors import MediaGpuError
from .formats import AvMediaAdapter
from .models import QwenVulkanVisualTranscriber, VulkanLease, WhisperVulkanTranscriber
from .ocr import VulkanOcr
from .presentations import PresentationArchiveTranscriber, PresentationTextReader
from .reading import OcrTextReader

PLUGIN_ID = "media-transcription"
PROVIDER_ID = "media-transcription-vulkan"
# The default vision model. Qwen3.5-9B by owner decision (2026-08-21,
# OMNI-0588): measured the more robust reader on the benchmark corpus and the
# only local model that reads Hebrew nearly perfectly. The 7B stays declared
# and selectable, so switching back is one set-profile-model away.
VISION_ARTIFACT_ID = "qwen3-5-9b-q4-k-m"
SPEECH_ARTIFACT_ID = "whisper-small-multilingual"
VISION_PROJECTOR = "mmproj.gguf"
OCR_DET_ARTIFACT_ID = "ppocrv6-medium-det"
OCR_REC_ARTIFACT_ID = "ppocrv6-medium-rec"


def create() -> MediaTranscriptionPlugin:
    """Wire the plugin from what is installed on this machine.

    This used to begin by reading a receipt frozen on one desk in August 2026
    and refusing the whole plugin unless the recorded date, this
    distribution's version, the installed `llama-cpp-python` and
    `pywhispercpp` versions, the three artifact digests and the sha256 of a
    benchmark report all still matched it. Every one of those is expected to
    change — the models above all — so the receipt turned an upgrade into a
    workload that stopped working, with a message about qualification rather
    than about anything a person did. What the runtime already guarantees is
    kept: the artifacts are resolved and verified by the service that
    installed them, and each model still has to prove it loaded onto a Vulkan
    device before it answers.
    """
    bootstrap = current_plugin_bootstrap(PLUGIN_ID)
    if bootstrap.accelerator_lease_path is None:
        raise MediaGpuError("GPU accelerator grant is unavailable")
    # The workload-specific choice mounts its pinned projector beside the weights.
    # An unavailable explicit choice is reported by the bootstrap.
    vision = bootstrap.chosen_or(VISION_ARTIFACT_ID)
    speech = bootstrap.require_artifact(SPEECH_ARTIFACT_ID)
    projector = vision.path.parent / VISION_PROJECTOR
    if not projector.is_file():
        raise MediaGpuError("the visual projector is unavailable")
    lease = VulkanLease(bootstrap.accelerator_lease_path)
    adapter = AvMediaAdapter()
    whisper = WhisperVulkanTranscriber(speech.path, adapter, lease)
    qwen = QwenVulkanVisualTranscriber(vision.path, projector, lease)
    # The OCR enrichment lane (OMNI-0608/0609): found rather than required —
    # an uninstalled pair is a refusal the receipts name, never a worker
    # that will not start. Every visual surface — frames, slides, pages —
    # goes through the same enriched seam, so the always-runs rule holds
    # everywhere a frame is read.
    ocr_det = bootstrap.find_artifact(OCR_DET_ARTIFACT_ID)
    ocr_rec = bootstrap.find_artifact(OCR_REC_ARTIFACT_ID)
    ocr = VulkanOcr(
        ocr_det.path if ocr_det is not None else None,
        ocr_rec.path if ocr_rec is not None else None,
        ocr_rec.path.parent / "labels.txt" if ocr_rec is not None else None,
    )
    visual = EnrichedVisualTranscriber(ocr, qwen)
    # The read-text entry point (OMNI-0508) gets the OCR engine alone, so a
    # text read never loads the vision model.
    reader = OcrTextReader(ocr)

    async def preflight() -> None:
        await asyncio.to_thread(qwen._runtime)
        await whisper.preflight()
        await qwen.preflight()

    return MediaTranscriptionPlugin(
        identity=MediaProviderIdentity(PROVIDER_ID, "gpu"),
        probe=adapter,
        speech=whisper,
        frames=adapter,
        vision=visual,
        presentations=PresentationArchiveTranscriber(visual),
        documents=DocumentPageTranscriber(visual),
        reading=TextReadingPorts(
            frames=reader,
            presentations=PresentationTextReader(reader),
            documents=DocumentPageTranscriber(reader),
        ),
        preflight=preflight,
    )


__all__ = [
    "OCR_DET_ARTIFACT_ID",
    "OCR_REC_ARTIFACT_ID",
    "PLUGIN_ID",
    "PROVIDER_ID",
    "SPEECH_ARTIFACT_ID",
    "VISION_ARTIFACT_ID",
    "VISION_PROJECTOR",
    "create",
]
