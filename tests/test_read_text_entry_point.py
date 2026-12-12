"""The read-text entry point (OMNI-0508), from manifest to worker and back.

An entry point is declared in its host plugin's manifest, published in the
inventory, addressed by a job as host workload plus entry point, told to the
worker in the execute frame, and answered in its own result schema, which the
runtime checks. It counts against the host: same queue, worker, permissions.
Nothing here loads a model or opens a device: every port is a fake.
"""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import pytest
from conftest import sample_plugin_manifest
from hypothesis import given
from hypothesis import strategies as st
from test_media_transcription import (
    Documents,
    Frames,
    Presentations,
    Probe,
    Progress,
    Speech,
    Vision,
    request,
    running,
)

from omnitensor import registry
from omnitensor.dispatch import _refuse_entry_point
from omnitensor.dispatch_routing import PluginAwareDispatcher, admit_plugin_job
from omnitensor.inspection import plugin_inventory_entry
from omnitensor.job_lifecycle import (
    JobSubmissionService,
    PredicateJobAuthorizer,
    UnavailableJobDispatcher,
)
from omnitensor.job_ports import JobDispatchError
from omnitensor.plugins import (
    ArtifactResolution,
    InstalledPluginRuntime,
    InstalledPluginSnapshot,
    IPCFrame,
    IPCProtocolError,
    PluginCatalog,
    PluginRequest,
    PluginResult,
    PluginResultStatus,
    PluginSource,
    PluginWorkerError,
    ResolvedPlugin,
    WorkerMessageType,
    WorkerState,
    WorkerStatus,
    decode_frame,
    encode_frame,
    execute_frame,
)
from omnitensor.plugins.ipc import parse_execute
from omnitensor.plugins.media_transcription import (
    READ_TEXT_ENTRY_POINT,
    TEXT_READING_SCHEMA,
    MediaInfo,
    MediaModality,
    MediaProviderIdentity,
    MediaTranscriptionError,
    RecognisedLine,
    TextReadingPorts,
    VisualTranscript,
    text_reading_result,
)
from omnitensor.plugins.orchestration import RunnerBackedDispatcher, RunnerSet
from omnitensor.registry import validate_document, validate_workload_document
from omnitensor.sdk import CancellationController

ROOT = Path(__file__).parents[1]
MANIFEST = ROOT / "plugin-manifests" / "media-transcription.json"
HOST = "external-example"
ENTRY = {
    "id": "read-text",
    "title": "Read text",
    "icon": "insert-text-symbolic",
    "description": "The exact text a file shows",
    "resultSchema": TEXT_READING_SCHEMA,
}
LINE = RecognisedLine("Total 42", 0.98, 0.91, 120.5, 40.0, 18.0, 96.0, 0.0, False)


def _shipped() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _host_manifest(entry_points=(ENTRY,)) -> dict:
    manifest = sample_plugin_manifest(HOST)
    manifest["plugin"]["protocol"] = {
        "minimum": 1,
        "maximum": 1,
        "capabilities": ["cancel", "execute", "health", "progress"],
    }
    if entry_points is not None:
        manifest["plugin"]["entryPoints"] = [dict(entry) for entry in entry_points]
    return manifest


def _resolved(manifest: dict, tmp_path: Path) -> ResolvedPlugin:
    return ResolvedPlugin(
        HOST,
        "1.0.0",
        PluginSource.EXTERNAL,
        "external-dist",
        "1.0.0",
        HOST,
        "external_package:Plugin",
        tmp_path / "omnitensor-plugin.json",
        manifest,
    )


def _reading(text: str = "Total 42", regions=(LINE,)) -> dict:
    return {
        "version": 1,
        "requestId": "job-1",
        "providerId": "media-vulkan",
        "accelerator": "gpu",
        "source": {
            "fileName": "receipt.png",
            "sourceSha256": "a" * 64,
            "modality": "image",
            "durationMs": None,
        },
        "readings": [
            {
                "timestampMs": None,
                "slideNumber": None,
                "imageNumber": None,
                "pageNumber": None,
                "text": text,
                "regions": [
                    {
                        "text": line.text,
                        "confidence": line.confidence,
                        "boxScore": line.box_score,
                        "centerX": line.center_x,
                        "centerY": line.center_y,
                        "thickness": line.thickness,
                        "length": line.length,
                        "angle": line.angle,
                        "vertical": line.vertical,
                    }
                    for line in regions
                ],
            }
        ],
    }


# -- declaration ------------------------------------------------------------


def test_the_shipped_manifest_declares_read_text_on_media_transcription():
    manifest = _shipped()

    assert validate_workload_document(manifest) == []
    assert manifest["plugin"]["entryPoints"] == [
        {
            "id": READ_TEXT_ENTRY_POINT,
            "title": "Read text",
            "icon": "insert-text-symbolic",
            "description": manifest["plugin"]["entryPoints"][0]["description"],
            "resultSchema": TEXT_READING_SCHEMA,
        }
    ]
    assert TEXT_READING_SCHEMA in registry.schema_names()


def test_two_entry_points_with_one_id_make_an_ambiguous_address():
    manifest = _shipped()
    manifest["plugin"]["entryPoints"].append(
        dict(manifest["plugin"]["entryPoints"][0], title="Read it again")
    )

    assert validate_workload_document(manifest) == [
        "plugin.entryPoints: read-text declared more than once"
    ]


def test_an_entry_point_naming_a_schema_this_build_lacks_is_refused():
    manifest = _shipped()
    manifest["plugin"]["entryPoints"][0]["resultSchema"] = "no-such-answer.schema.json"

    assert validate_workload_document(manifest) == [
        "plugin.entryPoints: no canonical schema named no-such-answer.schema.json"
    ]


def test_a_plugin_without_entry_points_declares_none():
    manifest = _shipped()
    del manifest["plugin"]["entryPoints"]

    assert validate_workload_document(manifest) == []
    assert registry.entry_points_error(manifest) is None


def test_an_entry_point_carries_exactly_its_five_fields():
    manifest = _shipped()
    manifest["plugin"]["entryPoints"][0]["gpu"] = "gpu-1"

    assert validate_workload_document(manifest)


# -- publication ------------------------------------------------------------


def _ready(_artifact_id):
    return ArtifactResolution(False, None, "not installed", 0)


def test_the_inventory_publishes_each_entry_point_verbatim(tmp_path):
    plugin = _resolved(_host_manifest(), tmp_path)

    entry = plugin_inventory_entry(plugin, resolve_artifact=_ready)

    assert entry["entryPoints"] == [ENTRY]
    entry["entryPoints"][0]["title"] = "edited"
    assert plugin.manifest["plugin"]["entryPoints"][0]["title"] == "Read text"
    document = {"version": 1, "generatedAt": 1, "plugins": [dict(entry, workerState=None)]}
    assert validate_document("plugin-inventory.schema.json", document) == []


def test_a_plugin_with_no_entry_points_publishes_an_empty_list(tmp_path):
    entry = plugin_inventory_entry(
        _resolved(_host_manifest(None), tmp_path), resolve_artifact=_ready
    )

    assert entry["entryPoints"] == []
    del entry["entryPoints"]
    document = {"version": 1, "generatedAt": 1, "plugins": [entry]}
    assert validate_document("plugin-inventory.schema.json", document) != []


# -- addressing -------------------------------------------------------------


def _submit(entry_point=None, workload="media-transcription"):
    document = {
        "version": 1,
        "requestId": "request-1",
        "workloadId": workload,
        "payload": {"sources": ["/tmp/receipt.png"]},
    }
    if entry_point is not None:
        document["entryPointId"] = entry_point
    return json.dumps(document)


class RecordingDispatcher:
    def __init__(self):
        self.calls = []

    def dispatch(self, job_id, workload_id, payload, entry_point):
        self.calls.append((workload_id, payload, entry_point))

        async def operation():
            return {}

        return operation()


class RecordingAdmission:
    def __init__(self):
        self.calls = []

    def admit(self, workload_id, payload, entry_point):
        self.calls.append((workload_id, entry_point))


def _service(dispatcher, admission, allowed=lambda _action, _workload: True):
    return JobSubmissionService(
        dispatcher, PredicateJobAuthorizer(allowed), admission=admission, id_factory=lambda: "job-1"
    )


def test_a_job_addresses_the_host_workload_and_its_entry_point():
    dispatcher, admission = RecordingDispatcher(), RecordingAdmission()

    async def scenario():
        service = _service(dispatcher, admission)
        reply = json.loads(await service.submit_job_text(_submit("read-text")))
        await asyncio.sleep(0)
        return reply

    reply = asyncio.run(scenario())

    assert reply["status"] == "accepted"
    assert admission.calls == [("media-transcription", "read-text")]
    assert dispatcher.calls == [
        ("media-transcription", {"sources": ["/tmp/receipt.png"]}, "read-text")
    ]


def test_a_job_without_an_entry_point_asks_for_the_hosts_own_answer():
    dispatcher, admission = RecordingDispatcher(), RecordingAdmission()

    async def scenario():
        return json.loads(await _service(dispatcher, admission).submit_job_text(_submit()))

    assert asyncio.run(scenario())["status"] == "accepted"
    assert admission.calls == [("media-transcription", None)]
    assert dispatcher.calls[0][2] is None


def test_authorization_is_the_host_workloads():
    """The entry point has no permission of its own to grant."""
    asked = []
    dispatcher, admission = RecordingDispatcher(), RecordingAdmission()

    async def scenario():
        service = _service(
            dispatcher, admission, lambda action, workload: asked.append(workload) or False
        )
        return json.loads(await service.submit_job_text(_submit("read-text")))

    assert asyncio.run(scenario())["code"] == "not-authorized"
    assert asked == ["media-transcription"]
    assert admission.calls == dispatcher.calls == []


@pytest.mark.parametrize("entry_point", ["", "Read-Text", "read_text", "a" * 81, "-read"])
def test_the_submission_contract_refuses_a_malformed_entry_point(entry_point):
    document = json.loads(_submit())
    document["entryPointId"] = entry_point

    assert validate_document("runtime-job-submit.schema.json", document) != []


@given(st.from_regex(r"[a-z0-9]{1,10}(-[a-z0-9]{1,10}){0,3}", fullmatch=True))
def test_every_well_formed_entry_point_id_is_a_valid_address(entry_point):
    document = json.loads(_submit(entry_point))

    assert validate_document("runtime-job-submit.schema.json", document) == []
    request = PluginRequest("job-1", "media-transcription", "manual", {}, 1, None, entry_point)
    assert parse_execute(decode_frame(encode_frame(execute_frame(request)))) == request


def test_a_model_profile_publishes_no_entry_point():
    with pytest.raises(JobDispatchError) as refused:
        _refuse_entry_point("visual-library", "read-text")

    assert refused.value.code == "entry-point-unknown"
    assert _refuse_entry_point("visual-library", None) is None
    with pytest.raises(JobDispatchError, match="No verified inference dispatcher"):
        UnavailableJobDispatcher().admit("visual-library", {}, "read-text")
    with pytest.raises(JobDispatchError, match="No verified inference dispatcher"):
        UnavailableJobDispatcher().dispatch("job-1", "visual-library", {}, "read-text")


class _Inference:
    def __init__(self):
        self.admitted = []
        self.dispatched = []

    def admit(self, workload_id, payload, entry_point=None):
        self.admitted.append((workload_id, entry_point))

    def dispatch(self, job_id, workload_id, payload, entry_point=None):
        self.dispatched.append((workload_id, entry_point))
        return "inference"


class _Plugins:
    def __init__(self):
        self.admitted = []
        self.dispatched = []

    def plugin_ids(self):
        return frozenset({"media-transcription"})

    def admit(self, workload_id, payload, entry_point=None):
        self.admitted.append((workload_id, entry_point))

    def dispatch(self, job_id, workload_id, payload, entry_point=None):
        self.dispatched.append((workload_id, entry_point))
        return "plugin"


class _Queue:
    def __init__(self):
        self.queued = []

    def run(self, workload_id, start):
        self.queued.append(workload_id)
        return start()


def test_routing_hands_the_entry_point_to_the_plugin_in_the_hosts_queue():
    inference, plugins, queue = _Inference(), _Plugins(), _Queue()
    routed = PluginAwareDispatcher(inference, plugins, queue)

    admit_plugin_job(inference, plugins, plugins.plugin_ids, "media-transcription", {}, "read-text")
    answer = routed.dispatch("job-1", "media-transcription", {}, "read-text")

    assert answer == "plugin"
    assert plugins.admitted == plugins.dispatched == [("media-transcription", "read-text")]
    assert queue.queued == ["media-transcription"]
    assert inference.admitted == inference.dispatched == []


def test_routing_hands_a_profiles_entry_point_to_inference_to_refuse():
    inference, plugins = _Inference(), _Plugins()

    admit_plugin_job(inference, plugins, plugins.plugin_ids, "visual-library", {}, "read-text")
    unqueued = PluginAwareDispatcher(inference, plugins)

    assert unqueued.dispatch("job-1", "media-transcription", {}, None) == "plugin"
    assert unqueued.dispatch("job-2", "visual-library", {}, "read-text") == "inference"
    assert inference.admitted == [("visual-library", "read-text")]
    assert inference.dispatched == [("visual-library", "read-text")]


def test_a_pipeline_profile_refuses_an_entry_point_and_passes_the_rest_on():
    fallback = _Plugins()
    routed = RunnerBackedDispatcher(
        RunnerSet(runners={"visual-library": object()}, skipped={}), fallback
    )

    assert routed.dispatch("job-1", "media-transcription", {}, "read-text") == "plugin"
    assert fallback.dispatched == [("media-transcription", "read-text")]
    with pytest.raises(JobDispatchError, match="publishes no entry point"):
        routed.dispatch("job-2", "visual-library", {}, "read-text")


# -- the worker is told -----------------------------------------------------


def test_the_execute_frame_always_carries_the_entry_point():
    host = PluginRequest("job-1", "media-transcription", "manual", {}, 1, None)
    entry = PluginRequest("job-1", "media-transcription", "manual", {}, 1, None, "read-text")

    assert execute_frame(host).payload["entryPoint"] is None
    assert execute_frame(entry).payload["entryPoint"] == "read-text"
    assert parse_execute(execute_frame(entry)) == entry


def test_an_execute_frame_without_the_entry_point_field_is_another_contract():
    payload = dict(execute_frame(PluginRequest("job-1", "p", "manual", {}, 1, None)).payload)
    del payload["entryPoint"]

    with pytest.raises(IPCProtocolError, match="execute fields"):
        parse_execute(IPCFrame(1, WorkerMessageType.EXECUTE, "job-1", payload))


@pytest.mark.parametrize("entry_point", ["", "Read", 7, "read text"])
def test_a_malformed_entry_point_never_reaches_a_worker(entry_point):
    with pytest.raises(IPCProtocolError, match="entry point"):
        execute_frame(PluginRequest("job-1", "p", "manual", {}, 1, None, entry_point))


# -- the runtime admits, dispatches and checks the answer -------------------


class _Supervisor:
    def __init__(self, output):
        self.output = output
        self.requests = []

    def statuses(self):
        return (WorkerStatus(HOST, WorkerState.READY, 10, 1, "ready"),)

    async def execute(self, request, progress):
        self.requests.append(request)
        return PluginResult(
            request.job_id, PluginResultStatus.SUCCEEDED, copy.deepcopy(self.output), "done", 12
        )


def _runtime(tmp_path, output, manifest=None):
    supervisor = _Supervisor(output)
    runtime = InstalledPluginRuntime(tmp_path, supervisor=supervisor, clock_ms=lambda: 10)
    plugin = _resolved(manifest or _host_manifest(), tmp_path)
    runtime._snapshot = InstalledPluginSnapshot(PluginCatalog((plugin,), ()), supervisor.statuses())
    runtime._granted = {HOST: frozenset()}
    return runtime, supervisor


def test_the_runtime_refuses_an_entry_point_the_plugin_does_not_publish(tmp_path):
    runtime, supervisor = _runtime(tmp_path, {})

    with pytest.raises(JobDispatchError) as refused:
        runtime.admit(HOST, {}, "summarise")

    assert refused.value.code == "entry-point-unknown"
    with pytest.raises(JobDispatchError, match="publishes no entry point"):
        runtime.dispatch("job-1", HOST, {}, "summarise")
    assert supervisor.requests == []


def test_the_entry_point_reaches_the_worker_and_its_answer_is_checked(tmp_path):
    answer = _reading()
    runtime, supervisor = _runtime(tmp_path, answer)

    runtime.admit(HOST, {}, "read-text")
    output = asyncio.run(runtime.dispatch("job-1", HOST, {}, "read-text"))

    assert output == answer
    assert supervisor.requests == [
        PluginRequest("job-1", HOST, "manual", {}, 10, None, "read-text")
    ]


def test_an_answer_in_any_other_shape_fails_the_job(tmp_path):
    runtime, _supervisor = _runtime(tmp_path, {"events": []})

    with pytest.raises(PluginWorkerError) as failed:
        asyncio.run(runtime.dispatch("job-1", HOST, {}, "read-text"))

    assert failed.value.code == "result-invalid"


def test_the_hosts_own_answer_is_not_held_to_an_entry_points_schema(tmp_path):
    runtime, supervisor = _runtime(tmp_path, {"events": []})

    assert asyncio.run(runtime.dispatch("job-1", HOST, {})) == {"events": []}
    assert supervisor.requests[0].entry_point is None


def test_an_entry_point_uninstalled_while_its_job_ran_fails_the_job(tmp_path):
    runtime, _supervisor = _runtime(tmp_path, _reading())

    with pytest.raises(PluginWorkerError) as failed:
        runtime._check_entry_point_answer(HOST, "summarise", _reading())

    assert failed.value.code == "entry-point-unknown"


# -- the worker answers it with OCR alone -----------------------------------


class Reader(Vision):
    """The OCR-only port: text and regions, never a description."""

    def __init__(self, lines=(LINE,)):
        super().__init__()
        self.lines = tuple(lines)

    async def transcribe(self, frame, cancellation):
        cancellation.raise_if_cancelled()
        self.frames.append(frame)
        return VisualTranscript(
            frame.timestamp_ms,
            "\n".join(line.text for line in self.lines),
            "",
            ocr_lines=self.lines,
        )


def _image(tmp_path):
    source = tmp_path / "receipt.png"
    source.write_bytes(b"png")
    return source, MediaInfo(MediaModality.IMAGE, None, 640, 480, False)


def _entry_request(source, entry_point="read-text"):
    plain = request(source)
    return PluginRequest(
        plain.job_id,
        plain.plugin_id,
        plain.trigger,
        plain.payload,
        plain.submitted_at_ms,
        plain.deadline_at_ms,
        entry_point,
    )


@pytest.mark.asyncio
async def test_read_text_runs_ocr_alone_and_answers_in_its_own_schema(tmp_path):
    source, media = _image(tmp_path)
    reader = Reader()
    vision, speech = Vision(), Speech()
    plugin, _ports = await running(
        tmp_path,
        media,
        vision=vision,
        speech=speech,
        reading=TextReadingPorts(reader, Presentations(), Documents()),
    )
    progress = Progress()

    result = await plugin.execute(_entry_request(source), CancellationController(), progress)

    assert result.status is PluginResultStatus.SUCCEEDED, result.detail
    assert vision.frames == [] and vision.releases == 0
    assert speech.sources == []
    assert len(reader.frames) == 1 and reader.releases == 1
    assert validate_document(TEXT_READING_SCHEMA, result.output) == []
    reading = result.output["readings"][0]
    assert reading["text"] == "Total 42"
    assert reading["regions"][0]["centerX"] == 120.5
    assert "ocr" in [item.stage for item in progress.items]


@pytest.mark.asyncio
async def test_read_text_on_a_video_reads_every_sampled_frame(tmp_path):
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"mp4")
    media = MediaInfo(MediaModality.VIDEO, 3000, 640, 480, True)
    reader, speech = Reader(), Speech()
    frames = Frames(tmp_path, count=3)
    plugin, _ports = await running(
        tmp_path,
        media,
        frames=frames,
        speech=speech,
        reading=TextReadingPorts(reader, Presentations(), Documents()),
    )

    result = await plugin.execute(_entry_request(source), CancellationController(), Progress())

    assert result.status is PluginResultStatus.SUCCEEDED, result.detail
    assert [item["timestampMs"] for item in result.output["readings"]] == [0, 1000, 2000]
    assert speech.sources == []
    assert frames.discards == [frames.frames]


@pytest.mark.asyncio
async def test_read_text_reads_pages_and_slides_through_its_own_ports(tmp_path):
    source = tmp_path / "scan.pdf"
    source.write_bytes(b"%PDF")
    pages = Documents(
        (
            VisualTranscript(None, "Page one", "", None, 1, (LINE,)),
            VisualTranscript(None, "", "", None, 2),
        )
    )
    host_pages = Documents()
    plugin, _ports = await running(
        tmp_path,
        MediaInfo(MediaModality.DOCUMENT, None, None, None, False, page_count=2),
        documents=host_pages,
        reading=TextReadingPorts(Reader(), Presentations(), pages),
    )

    result = await plugin.execute(_entry_request(source), CancellationController(), Progress())

    assert result.status is PluginResultStatus.SUCCEEDED, result.detail
    assert host_pages.sources == []
    assert [item["pageNumber"] for item in result.output["readings"]] == [1, 2]
    assert [len(item["regions"]) for item in result.output["readings"]] == [1, 0]
    assert pages.reported == [(1, 2), (2, 2)]

    deck = tmp_path / "deck.pptx"
    deck.write_bytes(b"pk")
    slides = Presentations((VisualTranscript(None, "Agenda", "", 1),))
    plugin, _ports = await running(
        tmp_path,
        MediaInfo(MediaModality.PRESENTATION, None, None, None, False, slide_count=1),
        reading=TextReadingPorts(Reader(), slides, Documents()),
    )

    result = await plugin.execute(_entry_request(deck), CancellationController(), Progress())

    assert result.status is PluginResultStatus.SUCCEEDED, result.detail
    assert result.output["readings"][0]["slideNumber"] == 1
    assert result.output["readings"][0]["imageNumber"] is None
    assert result.output["source"]["modality"] == "presentation"

    # OMNI-0710: each embedded image is its own reading, and its regions are
    # in that image's pixels rather than dropped.
    slides = Presentations(
        (
            VisualTranscript(None, "Agenda", "", 1),
            VisualTranscript(None, "Total 42", "", 1, ocr_lines=(LINE,), image_number=1),
        )
    )
    plugin, _ports = await running(
        tmp_path,
        MediaInfo(MediaModality.PRESENTATION, None, None, None, False, slide_count=1),
        reading=TextReadingPorts(Reader(), slides, Documents()),
    )

    result = await plugin.execute(_entry_request(deck), CancellationController(), Progress())

    assert result.status is PluginResultStatus.SUCCEEDED, result.detail
    own, picture = result.output["readings"]
    assert (own["slideNumber"], own["imageNumber"], own["regions"]) == (1, None, [])
    assert (picture["slideNumber"], picture["imageNumber"]) == (1, 1)
    assert [region["text"] for region in picture["regions"]] == [LINE.text]
    assert validate_document(TEXT_READING_SCHEMA, result.output) == []


@pytest.mark.asyncio
async def test_a_recording_has_no_text_to_read(tmp_path):
    source = tmp_path / "talk.wav"
    source.write_bytes(b"wav")
    speech = Speech()
    plugin, _ports = await running(
        tmp_path, MediaInfo(MediaModality.AUDIO, 1000, None, None, True), speech=speech
    )

    result = await plugin.execute(_entry_request(source), CancellationController(), Progress())

    assert result.status is PluginResultStatus.FAILED
    assert result.detail == "modality-unsupported"
    assert speech.sources == []


@pytest.mark.asyncio
async def test_an_entry_point_this_worker_does_not_answer_fails_the_job(tmp_path):
    source, media = _image(tmp_path)
    vision = Vision()
    plugin, _ports = await running(tmp_path, media, vision=vision)

    result = await plugin.execute(
        _entry_request(source, "summarise"), CancellationController(), Progress()
    )

    assert result.status is PluginResultStatus.FAILED
    assert result.detail == "entry-point-unknown"
    assert vision.frames == []


@pytest.mark.asyncio
async def test_a_refused_ocr_read_fails_the_job_rather_than_reading_nothing(tmp_path):
    class Refusing(Reader):
        async def transcribe(self, frame, cancellation):
            raise MediaTranscriptionError("ocr-artifacts-unmounted", "no engine")

    source, media = _image(tmp_path)
    plugin, _ports = await running(
        tmp_path, media, reading=TextReadingPorts(Refusing(), Presentations(), Documents())
    )

    result = await plugin.execute(_entry_request(source), CancellationController(), Progress())

    assert result.status is PluginResultStatus.FAILED
    assert result.detail == "ocr-artifacts-unmounted"


def test_the_plugin_requires_the_reading_ports(tmp_path):
    from omnitensor.plugins.media_transcription import MediaTranscriptionPlugin

    media = MediaInfo(MediaModality.IMAGE, None, 1, 1, False)
    good = dict(
        identity=MediaProviderIdentity("media-vulkan", "gpu"),
        probe=Probe(media),
        speech=Speech(),
        frames=Frames(tmp_path),
        vision=Vision(),
        presentations=Presentations(),
        documents=Documents(),
    )
    for reading in (
        object(),
        TextReadingPorts(object(), Presentations(), Documents()),
        TextReadingPorts(Reader(), object(), Documents()),
        TextReadingPorts(Reader(), Presentations(), object()),
    ):
        with pytest.raises(TypeError, match="port is required"):
            MediaTranscriptionPlugin(**good, reading=reading)


def test_the_reading_result_is_validated_before_it_leaves_the_worker(tmp_path):
    source, media = _image(tmp_path)
    identity = MediaProviderIdentity("media-vulkan", "gpu")
    reading = VisualTranscript(None, "Total 42", "", ocr_lines=(LINE,))

    document = text_reading_result("job-1", source, media, identity, (reading,))

    assert validate_document(TEXT_READING_SCHEMA, document) == []
    with pytest.raises(MediaTranscriptionError, match="result-invalid"):
        text_reading_result("job-1", source, media, identity, ())
    with pytest.raises(MediaTranscriptionError, match="source-unavailable"):
        text_reading_result("job-1", tmp_path / "gone.png", media, identity, (reading,))


@given(
    st.lists(
        st.builds(
            RecognisedLine,
            text=st.text(min_size=1, max_size=20).filter(lambda value: "\x00" not in value),
            confidence=st.floats(-1, 2, allow_nan=False),
            box_score=st.floats(-1, 2, allow_nan=False),
            center_x=st.floats(0, 4096, allow_nan=False),
            center_y=st.floats(0, 4096, allow_nan=False),
            thickness=st.floats(0, 256, allow_nan=False),
            length=st.floats(0, 4096, allow_nan=False),
            angle=st.floats(-180, 180, allow_nan=False),
            vertical=st.booleans(),
        ),
        max_size=8,
    )
)
def test_any_lines_the_engine_reports_make_a_contract_valid_reading(lines):
    source = Path(__file__)
    media = MediaInfo(MediaModality.IMAGE, None, 1, 1, False)
    reading = VisualTranscript(
        None, "\n".join(line.text for line in lines), "", ocr_lines=tuple(lines)
    )

    document = text_reading_result(
        "job-1", source, media, MediaProviderIdentity("media-vulkan", "gpu"), (reading,)
    )

    assert validate_document(TEXT_READING_SCHEMA, document) == []
    assert [region["text"] for region in document["readings"][0]["regions"]] == [
        line.text for line in lines
    ]
