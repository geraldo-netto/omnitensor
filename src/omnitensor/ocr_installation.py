"""The PP-OCRv6 pair, pinned once for every installer that installs it.

The VulkanOCR lane (OMNI-0607) reads scanned pages and images for media
transcription, and since OMNI-0615 and OMNI-0680 for `ask-selected-files`
and `event-extraction` too. Only the media installer installed the pair, so a
host with the generation workloads and no media transcription refused every
scan with `ocr-unavailable` (OMNI-0690). Both installers install it now, from
these pins: one copy of each digest and size, never two that can drift.

PP-OCRv6 medium det+rec are the Avafly v0.3.0 ncnn ports of PaddleOCR's
Apache-2.0 weights, MIT. The CTC dictionary rides as the recognition model's
labels companion — exactly the drift the optional slot exists to pin: a keys
file that drifts from its weights renames every decoded character.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from .plugins.artifact_installation import ArtifactInstallation, ArtifactInstaller
from .plugins.artifacts import ArtifactReference

OCR_LICENSE = "MIT"
OCR_DET_SIZE_BYTES = 23_194
OCR_DET_BIN_SIZE_BYTES = 31_034_096
OCR_REC_SIZE_BYTES = 14_876
OCR_REC_BIN_SIZE_BYTES = 38_293_100
OCR_DICTIONARY_SIZE_BYTES = 74_949
OCR_DET_REFERENCE = ArtifactReference(
    "ppocrv6-medium-det",
    "1.0.0",
    "ncnn",
    "cb793ea8234616c9c1469ac4ea4232d0da484eb88bc6c964f9a48a87d5478a74",
    (("model.bin", "cd94affa5d099a21fe709c7ab258b2bcf98463d4a6b502bf4678a0d25d1324f9"),),
)
OCR_REC_REFERENCE = ArtifactReference(
    "ppocrv6-medium-rec",
    "1.0.0",
    "ncnn",
    "bf7c1cf8492af152754716dbc61bd58682a9e161c06479ca7d4e0522e3a6b2d5",
    (
        ("labels.txt", "e07ed91571983f5ee096df61ad7cb585eb79411715553ff14f5882b6052b24e0"),
        ("model.bin", "8245e47e944c0dff7d4583b2c8c11d362d99d7f144777439e2435e2e6b116b96"),
    ),
)


@dataclass(frozen=True, slots=True)
class OcrArtifactSources:
    det_param: Path
    det_bin: Path
    rec_param: Path
    rec_bin: Path
    dictionary: Path


def expected_ocr_sources(sources: OcrArtifactSources) -> tuple[tuple[Path, str, int], ...]:
    """Every OCR source with the digest and exact size its pin states."""
    return (
        (sources.det_param, OCR_DET_REFERENCE.sha256, OCR_DET_SIZE_BYTES),
        (
            sources.det_bin,
            OCR_DET_REFERENCE.declared_companions["model.bin"],
            OCR_DET_BIN_SIZE_BYTES,
        ),
        (sources.rec_param, OCR_REC_REFERENCE.sha256, OCR_REC_SIZE_BYTES),
        (
            sources.rec_bin,
            OCR_REC_REFERENCE.declared_companions["model.bin"],
            OCR_REC_BIN_SIZE_BYTES,
        ),
        (
            sources.dictionary,
            OCR_REC_REFERENCE.declared_companions["labels.txt"],
            OCR_DICTIONARY_SIZE_BYTES,
        ),
    )


def install_ocr_pair(
    installer: ArtifactInstaller, sources: OcrArtifactSources
) -> tuple[ArtifactInstallation, ArtifactInstallation]:
    """Install both halves, each with its companions; identical bytes are a no-op.

    Called after every source an installer takes has been verified, so a bad
    OCR file refuses the whole installation before the store changes.
    """
    det = installer.install(
        OCR_DET_REFERENCE, sources.det_param, companions={"model.bin": sources.det_bin}
    )
    rec = installer.install(
        OCR_REC_REFERENCE,
        sources.rec_param,
        companions={"model.bin": sources.rec_bin, "labels.txt": sources.dictionary},
    )
    return det, rec


def add_ocr_arguments(parser: argparse.ArgumentParser) -> None:
    """The five OCR paths, required, named the same on every installer."""
    for option in ("det-param", "det-bin", "rec-param", "rec-bin", "dictionary"):
        parser.add_argument(f"--ocr-{option}", type=Path, required=True)


def ocr_sources(arguments: argparse.Namespace) -> OcrArtifactSources:
    return OcrArtifactSources(
        arguments.ocr_det_param,
        arguments.ocr_det_bin,
        arguments.ocr_rec_param,
        arguments.ocr_rec_bin,
        arguments.ocr_dictionary,
    )


__all__ = [
    "OCR_DET_REFERENCE",
    "OCR_LICENSE",
    "OCR_REC_REFERENCE",
    "OcrArtifactSources",
    "add_ocr_arguments",
    "expected_ocr_sources",
    "install_ocr_pair",
    "ocr_sources",
]
