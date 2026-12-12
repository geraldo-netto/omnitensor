"""Bounded orchestration for accelerator-only media transcription."""

from __future__ import annotations

import contextlib
import hashlib
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol, runtime_checkable

from ..registry import validate_document
from ..sdk import (
    ManagedPlugin,
    PluginHealth,
    PluginHealthStatus,
    PluginProgress,
    SDKContractError,
    succeeded_result,
    workload_result,
)
from ..stable_error import StableError
from .protocol import CancellationToken, PluginRequest, PluginResult, ProgressReporter

PLUGIN_ID = "media-transcription"
READ_PERMISSION = "files:read-selected"
# What a person may set about the speech in their own recordings. `auto` is
# the default and the old behaviour; any other value is a language code the
# transcriber is told rather than left to guess. Not an enumeration of the
# languages this service approves of — whisper's own set is large and is not
# this repository's to narrow.
SPEECH_LANGUAGE_SETTING = "speechLanguage"
AUTOMATIC_LANGUAGE = "auto"
# The entry point that reads the text a file shows with OCR alone (OMNI-0508):
# declared in this plugin's manifest, answered by this worker, and never a
# reason to load the vision model.
READ_TEXT_ENTRY_POINT = "read-text"
TEXT_READING_SCHEMA = "media-text-reading-result.schema.json"
# A bound on what a person selected, which is legitimate; there are
# deliberately no bounds on how much of it they are told back. A ten-minute
# ceiling on a recording, or sixty-four pages on a deck, refused the eleventh
# minute and the sixty-fifth page outright.
MAX_SOURCE_BYTES = 128 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000
MAX_LANGUAGE_CHARACTERS = 35
_LANGUAGE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")


class MediaModality(StrEnum):
    AUDIO = "audio"
    DOCUMENT = "document"
    IMAGE = "image"
    VIDEO = "video"
    PRESENTATION = "presentation"


@dataclass(frozen=True, slots=True)
class MediaInfo:
    modality: MediaModality
    duration_ms: int | None
    width: int | None
    height: int | None
    has_audio: bool
    slide_count: int | None = None
    page_count: int | None = None


@dataclass(frozen=True, slots=True)
class SpeechSegment:
    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True, slots=True)
class SpeechTranscript:
    language: str | None
    segments: tuple[SpeechSegment, ...]


@dataclass(frozen=True, slots=True)
class VisualFrame:
    path: Path
    timestamp_ms: int | None
    structured_text: str = ""


@dataclass(frozen=True, slots=True)
class RecognisedLine:
    """One text line a detector located, in original-image coordinates.

    The OCR enrichment lane's answer (OMNI-0609): exact glyphs with pixel
    coordinates, the one thing a vision model structurally cannot give. The
    oriented box is named for what it is — ``thickness`` is the
    stroke-to-stroke height, ``length`` the reading-direction extent.
    """

    text: str
    confidence: float
    box_score: float
    center_x: float
    center_y: float
    thickness: float
    length: float
    angle: float
    vertical: bool
    # The vision model's verdict on this line (OMNI-0618): "confirmed" when
    # its reading contains the line, "disputed" when it read that region
    # differently, "ocr-only" when it did not mention it. Empty when no
    # validation ran.
    verdict: str = ""


@dataclass(frozen=True, slots=True)
class VisualTranscript:
    timestamp_ms: int | None
    visible_text: str
    description: str
    slide_number: int | None = None
    page_number: int | None = None
    # Enrichment, never a gate: empty when the OCR lane refused or found
    # nothing, and the vision model's fields above stand either way.
    ocr_lines: tuple[RecognisedLine, ...] = ()
    # What the model read that no OCR line corroborates (OMNI-0618) —
    # out-of-dictionary scripts, regions the detector missed. Empty when
    # everything was corroborated or no validation ran.
    model_only_text: str = ""
    # Which embedded image of a slide this reading is of, from 1 in the
    # slide's order (OMNI-0710). A text read answers each image on its own,
    # because each has its own pixel frame and ``ocr_lines`` are in it. None
    # for a slide's own text and for anything that is not a slide image.
    image_number: int | None = None


@dataclass(frozen=True, slots=True)
class MediaProviderIdentity:
    provider_id: str
    accelerator: str


class MediaTranscriptionError(StableError, ValueError):
    """Stable refusal that contains no selected content or absolute path."""


@runtime_checkable
class MediaProbe(Protocol):
    async def inspect(self, source: Path) -> MediaInfo: ...


@runtime_checkable
class SpeechTranscriber(Protocol):
    async def transcribe(
        self, source: Path, cancellation: CancellationToken
    ) -> SpeechTranscript: ...


@runtime_checkable
class FrameSampler(Protocol):
    async def sample(
        self, source: Path, media: MediaInfo, cancellation: CancellationToken
    ) -> tuple[VisualFrame, ...]: ...

    async def discard(self, frames: Sequence[VisualFrame]) -> None: ...


@runtime_checkable
class VisualTranscriber(Protocol):
    async def transcribe(
        self, frame: VisualFrame, cancellation: CancellationToken
    ) -> VisualTranscript: ...

    async def release(self) -> None: ...


# Told how far through a multi-part source the work is: (finished, total).
# Awaited between parts, so a transcriber that reports is also a transcriber
# that can be timed out for going quiet — which is what the flow controller
# and the worker budget now measure.
PartObserver = Callable[[int, int], Awaitable[None]]


@runtime_checkable
class PresentationTranscriber(Protocol):
    async def transcribe(
        self,
        source: Path,
        cancellation: CancellationToken,
        on_part: PartObserver | None = None,
    ) -> tuple[VisualTranscript, ...]: ...


@runtime_checkable
class DocumentTranscriber(Protocol):
    async def transcribe(
        self,
        source: Path,
        cancellation: CancellationToken,
        on_part: PartObserver | None = None,
    ) -> tuple[VisualTranscript, ...]: ...


@dataclass(frozen=True, slots=True)
class TextReadingPorts:
    """What the read-text entry point runs on: OCR alone (OMNI-0508).

    Separate ports rather than a flag on the host's, so that no code path of
    a text read can reach the vision model: ``frames`` reads one image or
    video frame, and ``presentations`` and ``documents`` read every slide and
    page through it. Each answers ``VisualTranscript`` values whose
    ``ocr_lines`` are the regions and whose ``visible_text`` is the text, and
    a refused OCR read raises rather than answering nothing.
    """

    frames: VisualTranscriber
    presentations: PresentationTranscriber
    documents: DocumentTranscriber


def _require_reading(candidate: object) -> TextReadingPorts:
    if not isinstance(candidate, TextReadingPorts):
        raise TypeError("Text reading port is required")
    _require_port(candidate.frames, VisualTranscriber, "Text reading frame")
    _require_port(candidate.presentations, PresentationTranscriber, "Text reading slide")
    _require_port(candidate.documents, DocumentTranscriber, "Text reading page")
    return candidate


def _require_port(candidate: object, protocol: type[Protocol], label: str):
    if not isinstance(candidate, protocol):
        raise TypeError(f"{label} port is required")
    return candidate


def _validate_identity(identity: MediaProviderIdentity) -> MediaProviderIdentity:
    if (
        not isinstance(identity, MediaProviderIdentity)
        or re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", identity.provider_id) is None
        or identity.accelerator not in {"gpu", "npu"}
    ):
        raise MediaTranscriptionError("provider-invalid", "provider identity is invalid")
    return identity


@runtime_checkable
class LanguageDirectedTranscriber(Protocol):
    """A speech transcriber that can be told what language to expect.

    A Protocol rather than a required method: a transcriber that only detects
    is one this plugin drives exactly as it did before the setting existed.
    """

    def prefer_language(self, language: str | None) -> None: ...


class MediaTranscriptionPlugin(ManagedPlugin):
    """One selected media file in; one immutable text representation out."""

    plugin_id = PLUGIN_ID

    def __init__(
        self,
        *,
        identity: MediaProviderIdentity,
        probe: MediaProbe,
        speech: SpeechTranscriber,
        frames: FrameSampler,
        vision: VisualTranscriber,
        presentations: PresentationTranscriber,
        documents: DocumentTranscriber,
        reading: TextReadingPorts,
        preflight: Callable[[], object] | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        super().__init__()
        self._identity = _validate_identity(identity)
        self._probe = _require_port(probe, MediaProbe, "Media probe")
        self._speech = _require_port(speech, SpeechTranscriber, "Speech transcription")
        self._frames = _require_port(frames, FrameSampler, "Frame sampler")
        self._vision = _require_port(vision, VisualTranscriber, "Visual transcription")
        self._presentations = _require_port(
            presentations, PresentationTranscriber, "Presentation transcription"
        )
        self._documents = _require_port(documents, DocumentTranscriber, "Document transcription")
        self._reading = _require_reading(reading)
        if preflight is not None and not callable(preflight):
            raise TypeError("Media provider preflight must be callable")
        if clock_ms is not None and not callable(clock_ms):
            raise TypeError("Media transcription clock must be callable")
        self._preflight = preflight or (lambda: None)
        self._clock_ms = clock_ms or (lambda: time.time_ns() // 1_000_000)

    async def on_start(self) -> None:
        self.permissions.require(READ_PERMISSION)
        # What language the speech in a recording is in, when the person knows
        # and the detector need not guess. Auto-detection reads the first
        # window that carries audio, and a window of noise, music or one
        # borrowed English word is where it picks the wrong one — after which
        # the whole recording is transcribed as that language. Absent, and for
        # `auto`, nothing changes: the detector answers as it always did.
        chosen = self.configuration.optional(SPEECH_LANGUAGE_SETTING, str, AUTOMATIC_LANGUAGE)
        if isinstance(self._speech, LanguageDirectedTranscriber):
            self._speech.prefer_language(None if chosen == AUTOMATIC_LANGUAGE else chosen)
        outcome = self._preflight()
        if hasattr(outcome, "__await__"):
            await outcome

    async def on_health(self) -> PluginHealth:
        return PluginHealth(
            PluginHealthStatus.READY,
            "ready; audio, image, video, presentation, and page transcription",
            self._clock_ms(),
        )

    async def execute(
        self,
        request: PluginRequest,
        cancellation: CancellationToken,
        progress: ProgressReporter,
    ) -> PluginResult:
        return await workload_result(
            request,
            lambda: self._answer(request, cancellation, progress),
            completed_at_ms=self._clock_ms,
            cancelled_detail="media transcription cancelled",
            # Exception last and deliberately: a decoder or a model may raise
            # anything, and one media file failing is a result, not a dead
            # worker. The code is kept when the error carries one.
            failures=(MediaTranscriptionError, SDKContractError, Exception),
            detail_of=lambda error: str(getattr(error, "code", "media-transcription-failed")),
        )

    async def _answer(
        self,
        request: PluginRequest,
        cancellation: CancellationToken,
        progress: ProgressReporter,
    ) -> PluginResult:
        """The product the job addressed: the transcription, or one entry point."""
        entry_point = getattr(request, "entry_point", None)
        if entry_point is None:
            return await self._transcribe(request, cancellation, progress)
        if entry_point == READ_TEXT_ENTRY_POINT:
            return await self._read_text(request, cancellation, progress)
        raise MediaTranscriptionError("entry-point-unknown", "this worker answers no such entry")

    async def _read_text(
        self,
        request: PluginRequest,
        cancellation: CancellationToken,
        progress: ProgressReporter,
    ) -> PluginResult:
        """The text the file shows and where it sits, read by OCR alone.

        No speech and no vision model: every image, frame, page and slide goes
        through the reading ports, which hold the OCR engine and nothing else
        (OMNI-0508). A recording has no text to read and is refused.
        """
        frames: tuple[VisualFrame, ...] = ()
        reader = self._reading
        try:
            source = self._selected_source(request)
            await self._report(request, progress, "inspect", 0.05)
            media = _validated_media(await self._probe.inspect(source))
            cancellation.raise_if_cancelled()
            if media.modality is MediaModality.AUDIO:
                raise MediaTranscriptionError(
                    "modality-unsupported", "a recording shows no text to read"
                )
            if media.modality is MediaModality.PRESENTATION:
                await self._report(request, progress, "slides", 0.1)
                readings = await reader.presentations.transcribe(
                    source, cancellation, self._part_observer(request, progress, "slides")
                )
            elif media.modality is MediaModality.DOCUMENT:
                await self._report(request, progress, "pages", 0.1)
                readings = await reader.documents.transcribe(
                    source, cancellation, self._part_observer(request, progress, "pages")
                )
            else:
                await self._report(request, progress, "frames", 0.1)
                frames = await self._frames.sample(source, media, cancellation)
                readings = await self._transcribe_frames(
                    request, frames, cancellation, progress, reader.frames, "ocr", described=False
                )
            visuals = _validated_visuals(
                tuple(_validated_visual(item, described=False) for item in readings),
                media,
                images_apart=True,
            )
            output = text_reading_result(request.job_id, source, media, self._identity, visuals)
            await self._report(request, progress, "terminal", 1.0)
            return succeeded_result(
                request,
                output,
                completed_at_ms=self._clock_ms(),
                detail="text reading ready",
            )
        finally:
            with contextlib.suppress(Exception):
                await self._frames.discard(frames)
            with contextlib.suppress(Exception):
                await reader.frames.release()

    async def _transcribe(
        self,
        request: PluginRequest,
        cancellation: CancellationToken,
        progress: ProgressReporter,
    ) -> PluginResult:
        """Inspect the file, transcribe whatever it holds, and publish it."""
        frames: tuple[VisualFrame, ...] = ()
        try:
            source = self._selected_source(request)
            await self._report(request, progress, "inspect", 0.05)
            media = _validated_media(await self._probe.inspect(source))
            cancellation.raise_if_cancelled()
            speech = SpeechTranscript(None, ())
            if media.modality is MediaModality.AUDIO or media.has_audio:
                await self._report(request, progress, "speech", 0.15)
                speech = _validated_speech(
                    await self._speech.transcribe(source, cancellation), media
                )
            visuals: tuple[VisualTranscript, ...] = ()
            if media.modality is MediaModality.PRESENTATION:
                await self._report(request, progress, "slides", 0.55)
                visuals = tuple(
                    _validated_visual(item)
                    for item in await self._presentations.transcribe(
                        source, cancellation, self._part_observer(request, progress, "slides")
                    )
                )
            elif media.modality is MediaModality.DOCUMENT:
                await self._report(request, progress, "pages", 0.55)
                visuals = tuple(
                    _validated_visual(item)
                    for item in await self._documents.transcribe(
                        source, cancellation, self._part_observer(request, progress, "pages")
                    )
                )
            elif media.modality is not MediaModality.AUDIO:
                await self._report(request, progress, "frames", 0.55)
                frames = await self._frames.sample(source, media, cancellation)
                visuals = await self._transcribe_frames(
                    request, frames, cancellation, progress, self._vision, "vision", described=True
                )
            visuals = _validated_visuals(visuals, media)
            output = media_result(
                request.job_id,
                source,
                media,
                self._identity,
                speech,
                visuals,
            )
            await self._report(request, progress, "terminal", 1.0)
            return succeeded_result(
                request,
                output,
                completed_at_ms=self._clock_ms(),
                detail="media transcription ready",
            )
        finally:
            with contextlib.suppress(Exception):
                await self._frames.discard(frames)
            with contextlib.suppress(Exception):
                await self._vision.release()

    def _selected_source(self, request: PluginRequest) -> Path:
        if not isinstance(request, PluginRequest) or request.plugin_id != PLUGIN_ID:
            raise MediaTranscriptionError("request-invalid", "request names another plugin")
        if request.trigger != "manual":
            raise MediaTranscriptionError("request-invalid", "media transcription is manual only")
        self.permissions.require(READ_PERMISSION)
        sources = request.payload.get("sources")
        if not isinstance(sources, list) or len(sources) != 1 or not isinstance(sources[0], str):
            raise MediaTranscriptionError("source-invalid", "select exactly one media file")
        source = Path(sources[0])
        try:
            size = source.stat().st_size
        except OSError as error:
            raise MediaTranscriptionError(
                "source-unavailable", "selected media is unavailable"
            ) from error
        if not source.is_absolute() or not source.is_file() or not 0 < size <= MAX_SOURCE_BYTES:
            raise MediaTranscriptionError(
                "source-invalid", "selected media must be one bounded regular file"
            )
        return source

    async def _transcribe_frames(
        self,
        request: PluginRequest,
        frames: tuple[VisualFrame, ...],
        cancellation: CancellationToken,
        progress: ProgressReporter,
        transcriber: VisualTranscriber,
        stage: str,
        *,
        described: bool,
    ) -> tuple[VisualTranscript, ...]:
        # No ceiling on the sample count. The frame count is the sampling
        # cadence applied to the video's length; capping it at twelve dropped
        # every frame past 2m45s and described a long video from its opening.
        if not frames:
            raise MediaTranscriptionError("frames-invalid", "visual sample count is invalid")
        result = []
        for index, frame in enumerate(frames):
            cancellation.raise_if_cancelled()
            visual = await transcriber.transcribe(frame, cancellation)
            result.append(_validated_visual(visual, described=described))
            await self._report(
                request,
                progress,
                stage,
                0.6 + (0.35 * (index + 1) / len(frames)),
            )
        return tuple(result)

    def _part_observer(
        self,
        request: PluginRequest,
        progress: ProgressReporter,
        stage: str,
    ) -> PartObserver:
        """Report each finished page or slide, the way frames already are.

        A document used to say `pages` once and then nothing until it
        finished, so a long one sat at the same percentage for minutes — and,
        since the call deadline became a measure of silence rather than of
        work, went quiet for long enough to be cut off. The one that needed
        the deadline lifted was the one that never lifted it.
        """

        async def observe(finished: int, total: int) -> None:
            fraction = 0.55 + (0.4 * finished / total) if total > 0 else 0.55
            await self._report(request, progress, stage, fraction)

        return observe

    async def _report(
        self,
        request: PluginRequest,
        progress: ProgressReporter,
        stage: str,
        fraction: float,
    ) -> None:
        await progress.report(PluginProgress(request.job_id, stage, fraction, "", self._clock_ms()))


def _validated_media(media: object) -> MediaInfo:
    if not isinstance(media, MediaInfo):
        raise MediaTranscriptionError("media-invalid", "media probe returned an invalid result")
    _validate_media_duration(media)
    _validate_position_metadata(media)
    if media.modality is MediaModality.IMAGE:
        _validate_image_media(media)
    elif media.modality is MediaModality.PRESENTATION:
        _validate_presentation_media(media)
    elif media.modality is MediaModality.DOCUMENT:
        _validate_document_media(media)
    elif media.duration_ms is None:
        raise MediaTranscriptionError("media-invalid", "timed media requires a duration")
    if media.modality is MediaModality.AUDIO and not media.has_audio:
        raise MediaTranscriptionError("media-invalid", "audio stream is missing")
    return media


def _validate_position_metadata(media: MediaInfo) -> None:
    if media.modality is not MediaModality.PRESENTATION and media.slide_count is not None:
        raise MediaTranscriptionError("media-invalid", "slide metadata is inconsistent")
    if media.modality is not MediaModality.DOCUMENT and media.page_count is not None:
        raise MediaTranscriptionError("media-invalid", "page metadata is inconsistent")


def _validate_media_duration(media: MediaInfo) -> None:
    duration = media.duration_ms
    if duration is not None and (
        isinstance(duration, bool) or not isinstance(duration, int) or duration < 1
    ):
        raise MediaTranscriptionError("media-invalid", "media duration is invalid")
    if media.modality is MediaModality.VIDEO and duration is None:
        raise MediaTranscriptionError("media-invalid", "video duration is missing")


def _validate_image_media(media: MediaInfo) -> None:
    _validate_image_dimensions(media.width, media.height)
    if media.duration_ms is not None or media.has_audio:
        raise MediaTranscriptionError("media-invalid", "image media metadata is inconsistent")


def _validate_presentation_media(media: MediaInfo) -> None:
    slide_count = media.slide_count
    if (
        media.duration_ms is not None
        or media.has_audio
        or media.width is not None
        or media.height is not None
        or isinstance(slide_count, bool)
        or not isinstance(slide_count, int)
        or slide_count < 1
    ):
        raise MediaTranscriptionError(
            "presentation-invalid", "presentation metadata is inconsistent"
        )


def _validate_document_media(media: MediaInfo) -> None:
    """A document either has pages to count or has none at all.

    `None` is the second case rather than a missing number: a Word file or a
    plain text file is paginated by whatever opens it, and a runtime that lays
    out neither cannot say where the breaks fall. Everything else about a
    document is unchanged — no duration, no audio, no dimensions.
    """
    page_count = media.page_count
    paged = not isinstance(page_count, bool) and isinstance(page_count, int) and page_count >= 1
    if (
        media.duration_ms is not None
        or media.has_audio
        or media.width is not None
        or media.height is not None
        or not (paged or page_count is None)
    ):
        raise MediaTranscriptionError("document-invalid", "document metadata is inconsistent")


def _validate_image_dimensions(width: object, height: object) -> None:
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width < 1
        or height < 1
        or width * height > MAX_IMAGE_PIXELS
    ):
        raise MediaTranscriptionError("image-invalid", "image dimensions are invalid")


def _bounded_content(value: object, *, required: bool) -> str:
    # Only the lower bound is ours to set. A dense slide carries more than
    # 16,384 characters of visible text and a monologue more than 4,096 in one
    # segment; ceilings there failed the whole job as "transcript-invalid"
    # rather than telling anybody what was said.
    if not isinstance(value, str):
        raise MediaTranscriptionError("transcript-invalid", "transcript content must be text")
    text = value.strip()
    if len(text) < (1 if required else 0) or "\x00" in text:
        raise MediaTranscriptionError("transcript-invalid", "transcript content is invalid")
    return text


def _validated_speech(value: object, media: MediaInfo) -> SpeechTranscript:
    # No segment ceiling. A three-hour recording has more than 2,048 segments,
    # and calling its transcript "invalid" discards everything said after about
    # forty minutes.
    if not isinstance(value, SpeechTranscript):
        raise MediaTranscriptionError("speech-invalid", "speech transcript is invalid")
    language = value.language
    if language is not None and (
        not isinstance(language, str)
        or len(language) > MAX_LANGUAGE_CHARACTERS
        or _LANGUAGE.fullmatch(language) is None
    ):
        raise MediaTranscriptionError("speech-invalid", "speech language is invalid")
    duration = media.duration_ms or 0
    segments = []
    previous_end = 0
    for segment in value.segments:
        if (
            not isinstance(segment, SpeechSegment)
            or isinstance(segment.start_ms, bool)
            or isinstance(segment.end_ms, bool)
            or not isinstance(segment.start_ms, int)
            or not isinstance(segment.end_ms, int)
            or segment.start_ms < previous_end
            or not segment.start_ms < segment.end_ms <= duration
        ):
            raise MediaTranscriptionError("speech-invalid", "speech segment timing is invalid")
        segments.append(
            SpeechSegment(
                segment.start_ms,
                segment.end_ms,
                _bounded_content(segment.text, required=True),
            )
        )
        previous_end = segment.end_ms
    return SpeechTranscript(language, tuple(segments))


def _validated_visual(value: object, *, described: bool = True) -> VisualTranscript:
    """One visual answer, checked. ``described`` is False for a text read,
    which has no vision model and so nothing that describes the picture."""
    if not isinstance(value, VisualTranscript) or (
        value.timestamp_ms is not None
        and (
            isinstance(value.timestamp_ms, bool)
            or not isinstance(value.timestamp_ms, int)
            or value.timestamp_ms < 0
        )
        or (
            value.slide_number is not None
            and (
                isinstance(value.slide_number, bool)
                or not isinstance(value.slide_number, int)
                or value.slide_number < 1
            )
        )
        or (
            value.page_number is not None
            and (
                isinstance(value.page_number, bool)
                or not isinstance(value.page_number, int)
                or value.page_number < 1
            )
        )
        or (
            value.image_number is not None
            and (
                isinstance(value.image_number, bool)
                or not isinstance(value.image_number, int)
                or value.image_number < 1
            )
        )
    ):
        raise MediaTranscriptionError("visual-invalid", "visual transcript is invalid")
    lines = tuple(value.ocr_lines or ())
    if any(
        not isinstance(line, RecognisedLine) or not isinstance(line.text, str) or not line.text
        for line in lines
    ):
        raise MediaTranscriptionError("visual-invalid", "visual transcript is invalid")
    return VisualTranscript(
        value.timestamp_ms,
        _bounded_content(value.visible_text, required=False),
        _bounded_content(value.description, required=described),
        value.slide_number,
        value.page_number,
        lines,
        value.model_only_text if isinstance(value.model_only_text, str) else "",
        value.image_number,
    )


def _validated_visuals(
    visuals: Sequence[VisualTranscript], media: MediaInfo, *, images_apart: bool = False
) -> tuple[VisualTranscript, ...]:
    """Every visual answer for one file, checked against what the file holds.

    ``images_apart`` is a text read's presentation shape (OMNI-0710): each
    slide's own text, then one reading per embedded image. Everywhere else a
    reading names no image.
    """
    items = tuple(visuals)
    slide_images = images_apart and media.modality is MediaModality.PRESENTATION
    if not slide_images and any(item.image_number is not None for item in items):
        raise MediaTranscriptionError("visual-invalid", "only a slide image has an image number")
    if media.modality is MediaModality.AUDIO and items:
        raise MediaTranscriptionError("visual-invalid", "audio cannot contain visual results")
    if media.modality is MediaModality.IMAGE and (
        len(items) != 1
        or items[0].timestamp_ms is not None
        or items[0].slide_number is not None
        or items[0].page_number is not None
    ):
        raise MediaTranscriptionError("visual-invalid", "image visual result is invalid")
    if media.modality is MediaModality.VIDEO and not _valid_video_visuals(items):
        raise MediaTranscriptionError("visual-invalid", "video visual results are invalid")
    if slide_images and not _valid_slide_image_readings(items, media.slide_count):
        raise MediaTranscriptionError("visual-invalid", "presentation readings are invalid")
    if (
        media.modality is MediaModality.PRESENTATION
        and not slide_images
        and not _valid_presentation_visuals(items, media.slide_count)
    ):
        raise MediaTranscriptionError("visual-invalid", "presentation visual results are invalid")
    if media.modality is MediaModality.DOCUMENT and not _valid_document_visuals(
        items, media.page_count
    ):
        raise MediaTranscriptionError("visual-invalid", "document visual results are invalid")
    return items


def _valid_video_visuals(items: tuple[VisualTranscript, ...]) -> bool:
    timestamps = [item.timestamp_ms for item in items]
    return (
        len(items) >= 1
        and all(item.slide_number is None for item in items)
        and all(item.page_number is None for item in items)
        and all(timestamp is not None for timestamp in timestamps)
        and timestamps == sorted(timestamps)
    )


def _valid_presentation_visuals(
    items: tuple[VisualTranscript, ...], slide_count: int | None
) -> bool:
    return (
        len(items) == slide_count
        and len(items) >= 1
        and all(item.timestamp_ms is None for item in items)
        and all(item.page_number is None for item in items)
        and [item.slide_number for item in items] == list(range(1, len(items) + 1))
    )


def _valid_slide_image_readings(
    items: tuple[VisualTranscript, ...], slide_count: int | None
) -> bool:
    """Each slide in order: its own text first, then its images from 1."""
    if not items or any(
        item.timestamp_ms is not None or item.page_number is not None for item in items
    ):
        return False
    expected_slide = 0
    expected_image = None
    for item in items:
        if item.image_number is None:
            expected_slide += 1
            if item.slide_number != expected_slide:
                return False
            expected_image = 1
        elif item.slide_number != expected_slide or item.image_number != expected_image:
            return False
        else:
            expected_image += 1
    return expected_slide == slide_count


def _valid_document_visuals(items: tuple[VisualTranscript, ...], page_count: int | None) -> bool:
    """Pages numbered from one, or one entry that claims no page at all."""
    if not items or any(item.timestamp_ms is not None for item in items):
        return False
    if any(item.slide_number is not None for item in items):
        return False
    if page_count is None:
        return len(items) == 1 and items[0].page_number is None
    return len(items) == page_count and [item.page_number for item in items] == list(
        range(1, len(items) + 1)
    )


def _source_document(source: Path, media: MediaInfo) -> dict:
    """Which file was answered, by name and digest, never by path."""
    try:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
    except OSError as error:
        raise MediaTranscriptionError(
            "source-unavailable", "selected media became unavailable"
        ) from error
    return {
        "fileName": source.name,
        "sourceSha256": digest,
        "modality": str(media.modality),
        "durationMs": media.duration_ms,
    }


def text_reading_result(
    request_id: str,
    source: Path,
    media: MediaInfo,
    identity: MediaProviderIdentity,
    readings: Sequence[VisualTranscript],
) -> dict:
    """Build and schema-validate the read-text entry point's answer (OMNI-0508)."""
    document = {
        "version": 1,
        "requestId": request_id,
        "providerId": identity.provider_id,
        "accelerator": identity.accelerator,
        "source": _source_document(source, media),
        "readings": [
            {
                "timestampMs": item.timestamp_ms,
                "slideNumber": item.slide_number,
                "imageNumber": item.image_number,
                "pageNumber": item.page_number,
                "text": item.visible_text,
                "regions": [_region_document(line) for line in item.ocr_lines],
            }
            for item in readings
        ],
    }
    violations = validate_document(TEXT_READING_SCHEMA, document)
    if violations:
        raise MediaTranscriptionError("result-invalid", violations[0])
    return document


def media_result(
    request_id: str,
    source: Path,
    media: MediaInfo,
    identity: MediaProviderIdentity,
    speech: SpeechTranscript,
    visuals: Sequence[VisualTranscript],
) -> dict:
    """Build and schema-validate the transcription's public result shape."""
    document = {
        "version": 1,
        "requestId": request_id,
        "providerId": identity.provider_id,
        "accelerator": identity.accelerator,
        "source": _source_document(source, media),
        "speech": {
            "language": speech.language,
            "segments": [
                {"startMs": item.start_ms, "endMs": item.end_ms, "text": item.text}
                for item in speech.segments
            ],
        },
        "visuals": [_visual_document(item) for item in visuals],
    }
    violations = validate_document("media-transcription-result.schema.json", document)
    if violations:
        raise MediaTranscriptionError("result-invalid", violations[0])
    return document


def _visual_document(item: VisualTranscript) -> dict:
    document = {
        "timestampMs": item.timestamp_ms,
        "visibleText": item.visible_text,
        "description": item.description,
        "slideNumber": item.slide_number,
        "pageNumber": item.page_number,
    }
    if item.ocr_lines:
        # Emitted only when the lane answered: absent and empty read the
        # same to a consumer, and old documents stay byte-identical.
        document["ocrLines"] = [_region_document(line) for line in item.ocr_lines]
        for entry, line in zip(document["ocrLines"], item.ocr_lines, strict=True):
            if line.verdict:
                entry["verdict"] = line.verdict
        if item.model_only_text:
            document["modelOnlyText"] = item.model_only_text
    return document


def _region_document(line: RecognisedLine) -> dict:
    """Where one OCR line sits, in the shape both result schemas share."""
    return {
        "text": line.text,
        # Clamped at the schema boundary (OMNI-0623): the engine's
        # confidence is a probability for the pinned models, but no
        # contract guarantees a future port's head stays one — and a
        # single 1.0000001 must not fail the whole job as
        # result-invalid after the work was done.
        "confidence": min(1.0, max(0.0, line.confidence)),
        "boxScore": min(1.0, max(0.0, line.box_score)),
        "centerX": line.center_x,
        "centerY": line.center_y,
        "thickness": line.thickness,
        "length": line.length,
        "angle": line.angle,
        "vertical": line.vertical,
    }


__all__ = [
    "AUTOMATIC_LANGUAGE",
    "DocumentTranscriber",
    "FrameSampler",
    "RecognisedLine",
    "MAX_IMAGE_PIXELS",
    "MAX_SOURCE_BYTES",
    "MediaInfo",
    "MediaModality",
    "MediaProbe",
    "LanguageDirectedTranscriber",
    "MediaProviderIdentity",
    "MediaTranscriptionError",
    "MediaTranscriptionPlugin",
    "PresentationTranscriber",
    "READ_TEXT_ENTRY_POINT",
    "TEXT_READING_SCHEMA",
    "SPEECH_LANGUAGE_SETTING",
    "SpeechSegment",
    "SpeechTranscript",
    "SpeechTranscriber",
    "VisualFrame",
    "VisualTranscript",
    "TextReadingPorts",
    "VisualTranscriber",
    "media_result",
    "text_reading_result",
]
