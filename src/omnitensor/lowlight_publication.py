"""Run one low-light enhancement and publish it to the folder chosen for this run.

Owner decision 2026-12-12 (OMNI-0104): an enhanced image is written to a folder
the person picks *for each run*, never overwriting an existing file. The input
folder is still the configured one; the output folder is an argument, is
validated disjoint from it every time, and a name that already exists in it is
refused (``output-exists``), never replaced and never silently renamed.

This module joins the stages that already exist, each behind its own port: the
Vulkan-only execution and RGB reconstruction (:mod:`.lowlight_pipeline`) and the
atomic no-overwrite publisher (:mod:`.lowlight`). Encoding is injected: which
codec an enhanced image is written in is a product decision still to be taken.

Cancellation and failure leave nothing of this run behind. Nothing is written
until the encoded bytes exist, publication goes through a synced staging file in
the output folder that is removed on any failure, and an existing file is never
touched, so there is no partial output of this run to clean beyond that.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .lowlight import (
    LowLightWorkspaceError,
    publish_low_light_output,
    validate_low_light_workspace,
)
from .lowlight_image import PreparedLowLightInput
from .lowlight_pipeline import (
    LowLightNcnnExecutor,
    ReconstructedLowLightImage,
    execute_low_light_pipeline,
)

STAGES = ("enhancing", "encoding", "publishing")


@dataclass(frozen=True, slots=True)
class EncodedImage:
    """An enhanced image as bytes in some codec, and the extension that names it."""

    data: bytes
    extension: str


@dataclass(frozen=True, slots=True)
class LowLightProgress:
    """Which stage of ``steps`` the run has reached."""

    stage: str
    step: int
    steps: int


@dataclass(frozen=True, slots=True)
class EnhancedImage:
    """What was written, and the evidence of how it was made."""

    path: Path
    evidence: dict

    def document(self) -> dict:
        return {"outputPath": str(self.path), **self.evidence}


def enhance_to_folder(
    *,
    executor: LowLightNcnnExecutor,
    model_path: Path | str,
    prepared: PreparedLowLightInput,
    input_folder: Path | str,
    output_folder: Path | str,
    encode: Callable[[ReconstructedLowLightImage], EncodedImage],
    progress: Callable[[LowLightProgress], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> EnhancedImage:
    """Enhance one prepared image and publish it into ``output_folder``.

    ``cancelled`` is asked before each stage; a cancelled run raises
    ``LowLightWorkspaceError("cancelled", ...)`` having written nothing.
    """
    # Disjointness is checked first, so a run pointed at its own input folder
    # is refused before the GPU is touched.
    workspace = validate_low_light_workspace(input_folder, output_folder)

    def reach(stage: str) -> None:
        if cancelled is not None and cancelled():
            raise LowLightWorkspaceError("cancelled", f"the run was cancelled before {stage}")
        if progress is not None:
            progress(LowLightProgress(stage, STAGES.index(stage) + 1, len(STAGES)))

    reach("enhancing")
    reconstructed = execute_low_light_pipeline(executor, model_path, prepared)
    reach("encoding")
    encoded = encode(reconstructed)
    if not isinstance(encoded, EncodedImage):
        raise LowLightWorkspaceError("output-invalid", "the encoder returned no encoded image")
    reach("publishing")
    destination = publish_low_light_output(
        workspace,
        prepared.source,
        encoded.data,
        output_name=_name_for(prepared.source, encoded.extension),
    )
    return EnhancedImage(
        destination, {**reconstructed.evidence(), "encodedBytes": len(encoded.data)}
    )


def _name_for(source: Path | str, extension: str) -> str:
    if not isinstance(extension, str) or not extension.startswith(".") or len(extension) < 2:
        raise LowLightWorkspaceError("output-invalid", "the encoder named no file extension")
    return f"{Path(source).stem}{extension}"
