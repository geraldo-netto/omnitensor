from __future__ import annotations

import io
import stat
import sys
import types
import zipfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import omnitensor_media_transcription.archives as archives
import omnitensor_media_transcription.errors as errors
import omnitensor_media_transcription.models as models
import omnitensor_media_transcription.presentations as presentations
import omnitensor_media_transcription.provider as provider
import omnitensor_media_transcription.text as visible_text
import pytest
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image

from omnitensor.plugins.media_transcription import (
    MediaTranscriptionError,
    SpeechSegment,
    SpeechTranscript,
    VisualFrame,
    VisualTranscript,
)
from omnitensor.sdk import BootstrapArtifact, CancellationController, PluginBootstrap

# What these guards call themselves in a refusal when a slide deck is what
# is being read; `archives` takes it from the caller.
KIND = "presentation"


def _sole_card(name: str):
    """A fake ncnn listing one hardware card: the sandbox, where the service
    mounts only the workload's render node."""
    return SimpleNamespace(
        get_gpu_count=lambda: 1,
        get_gpu_info=lambda _index: SimpleNamespace(
            device_name=lambda: name,
            type=lambda: 0,
            vendor_id=lambda: 0x1002,
            device_id=lambda: 0x73FF,
        ),
    )


@pytest.fixture(autouse=True)
def _sandboxed_card(monkeypatch):
    """No test here may reach the real ncnn, which opens Vulkan on the host.

    The models set ``GGML_VK_VISIBLE_DEVICES``; it is put back afterwards.
    """
    monkeypatch.setitem(sys.modules, "ncnn", _sole_card("Qualified GPU"))
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", "set-by-the-test")


def _assert_media_error(error: pytest.ExceptionInfo, code: str, detail: str) -> None:
    assert error.value.code == code
    assert error.value.detail == detail
    assert str(error.value) == f"{code}: {detail}"


class _Lease:
    def __init__(self) -> None:
        self.stream = object()
        self.acquired = 0
        self.released = []

    @contextmanager
    def hold(self):
        self.acquired += 1
        yield

    def acquire(self):
        self.acquired += 1
        return self.stream

    def release(self, stream) -> None:
        self.released.append(stream)


def test_model_constructors_preserve_every_qualified_dependency(tmp_path):
    lease_path = tmp_path / "lease"
    lease_path.touch()
    lease = models.VulkanLease(lease_path)
    assert lease._path == lease_path

    with pytest.raises(errors.MediaGpuError) as error:
        models.VulkanLease(tmp_path / "missing")
    assert str(error.value) == "GPU accelerator lease is unavailable"

    decoder = object()
    speech_path = tmp_path / "speech.bin"
    whisper = models.WhisperVulkanTranscriber(speech_path, decoder, lease)
    assert whisper._model_path == speech_path
    assert whisper._decoder is decoder
    assert whisper._lease is lease
    assert whisper._ggml_devices == {}

    vision_path = tmp_path / "vision.gguf"
    projector_path = tmp_path / "mmproj.gguf"
    qwen = models.QwenVulkanVisualTranscriber(vision_path, projector_path, lease)
    assert qwen._model_path == vision_path
    assert qwen._projector_path == projector_path
    assert qwen._lease is lease
    assert qwen._lease_stream is None
    assert qwen._handler is None
    assert qwen._llama is None
    assert qwen._log_callback is None
    assert qwen._abort_callback is None


def test_whisper_load_uses_exact_vulkan_configuration(monkeypatch, tmp_path):
    native = types.ModuleType("_pywhispercpp")
    native.callback = None
    native.freed = []

    def log_set(callback):
        native.callback = callback

    native.whisper_log_set = log_set
    native.whisper_free = native.freed.append
    monkeypatch.setitem(sys.modules, "_pywhispercpp", native)

    model_module = types.ModuleType("pywhispercpp.model")
    observed = {}

    class Model:
        def __init__(self, *args, **kwargs):
            observed["args"] = args
            observed["kwargs"] = kwargs
            self._ctx = object()
            native.callback(1, "ggml_vulkan: 0 = Qualified GPU ")
            native.callback(1, "(driver)\nwhisper_backend_init_gpu: using Vulkan0 backend\n")

    model_module.Model = Model
    monkeypatch.setitem(sys.modules, "pywhispercpp.model", model_module)

    model_path = tmp_path / "whisper.bin"
    transcriber = models.WhisperVulkanTranscriber(model_path, object(), _Lease())
    model, logs = transcriber._load()

    assert observed == {
        "args": (str(model_path),),
        "kwargs": {
            "redirect_whispercpp_logs_to": False,
            "context_params": {"use_gpu": True, "flash_attn": True},
            "n_threads": 4,
            "print_progress": False,
            "print_realtime": False,
        },
    }
    assert logs == (
        "ggml_vulkan: 0 = Qualified GPU ",
        "(driver)\nwhisper_backend_init_gpu: using Vulkan0 backend\n",
    )
    assert native.callback is None
    assert transcriber._ggml_devices == {"0": "Qualified GPU"}

    context = model._ctx
    models._close_whisper(model)
    assert model._ctx is None
    assert native.freed == [context]


def test_whisper_load_reports_exact_runtime_and_device_failures(monkeypatch, tmp_path):
    transcriber = models.WhisperVulkanTranscriber(tmp_path / "whisper.bin", object(), _Lease())
    monkeypatch.setitem(sys.modules, "_pywhispercpp", None)
    monkeypatch.setitem(sys.modules, "pywhispercpp.model", None)
    with pytest.raises(errors.MediaGpuError) as error:
        transcriber._load()
    assert str(error.value) == "install pywhispercpp 1.5.0 from source with GGML_VULKAN=1"

    native = types.ModuleType("_pywhispercpp")
    native.callback = None
    native.freed = []
    native.whisper_log_set = lambda callback: setattr(native, "callback", callback)
    native.whisper_free = native.freed.append
    model_module = types.ModuleType("pywhispercpp.model")

    class Model:
        def __init__(self, *_args, **_kwargs):
            self._ctx = object()
            native.callback(1, "ggml_vulkan: 0 = Qualified GPU (driver)\n")

    model_module.Model = Model
    monkeypatch.setitem(sys.modules, "_pywhispercpp", native)
    monkeypatch.setitem(sys.modules, "pywhispercpp.model", model_module)
    with pytest.raises(errors.MediaGpuError) as error:
        transcriber._load()
    assert str(error.value) == "Whisper did not prove it loaded onto a Vulkan device"
    assert len(native.freed) == 1


def test_whisper_transcription_preserves_exact_inference_and_segment_bounds(tmp_path):
    audio = SimpleNamespace(size=16_000)
    observed = {}

    class Model:
        def auto_detect_language(self, candidate):
            observed["detected_audio"] = candidate
            return (("he", 0.99), {"he": 0.99})

        def transcribe(self, candidate, **kwargs):
            observed["transcribed_audio"] = candidate
            observed["kwargs"] = kwargs
            return [
                SimpleNamespace(t0=0, t1=1, text="   "),
                SimpleNamespace(t0=0, t1=1, text=7),
                SimpleNamespace(t0=-2, t1=2, text=" first "),
                SimpleNamespace(t0=100, t1=100, text="zero"),
                SimpleNamespace(t0=90, t1=200, text="bounded"),
            ]

    model = Model()

    class Decoder:
        @staticmethod
        def decode_audio_windows(source, cancellation):
            observed["source"] = source
            cancellation.raise_if_cancelled()
            yield 0, audio

    transcriber = models.WhisperVulkanTranscriber(tmp_path / "whisper.bin", Decoder(), _Lease())
    transcriber._load = lambda: (model, ())
    cancellation = CancellationController()
    transcript = transcriber._transcribe_sync(tmp_path / "voice.wav", cancellation)

    assert observed["source"] == tmp_path / "voice.wav"
    assert observed["detected_audio"] is audio
    assert observed["transcribed_audio"] is audio
    assert set(observed["kwargs"]) == {
        "abort_callback",
        "language",
        "no_context",
        "print_progress",
        "print_realtime",
        "suppress_blank",
        "suppress_non_speech_tokens",
    }
    abort = observed["kwargs"].pop("abort_callback")
    assert callable(abort)
    assert abort() is False
    assert observed["kwargs"] == {
        "language": "he",
        "no_context": True,
        "print_progress": False,
        "print_realtime": False,
        "suppress_blank": True,
        "suppress_non_speech_tokens": True,
    }
    assert transcript == SpeechTranscript(
        "he",
        (
            SpeechSegment(0, 20, " first "),
            SpeechSegment(900, 1_000, "bounded"),
        ),
    )


def test_every_window_is_transcribed_and_its_times_are_absolute(tmp_path):
    """OMNI-0505: a recording longer than one window is answered, not refused.

    The language is detected once, on the first window that carries audio, and
    every later window's centisecond times are moved by that window's offset —
    otherwise minute six reads as minute zero.
    """

    detections = []
    transcribed = []

    class Model:
        def auto_detect_language(self, candidate):
            detections.append(candidate)
            return (("he", 0.99), {"he": 0.99})

        def transcribe(self, candidate, **_kwargs):
            transcribed.append(candidate)
            return [SimpleNamespace(t0=10, t1=50, text=f"window {len(transcribed)}")]

    window = SimpleNamespace(size=16_000 * 300)

    class Decoder:
        @staticmethod
        def decode_audio_windows(_source, _cancellation):
            yield 0, SimpleNamespace(size=0)
            yield 0, window
            yield 16_000 * 300, window
            yield 16_000 * 600, SimpleNamespace(size=16_000 * 5)

    transcriber = models.WhisperVulkanTranscriber(tmp_path / "whisper.bin", Decoder(), _Lease())
    transcriber._load = lambda: (Model(), ())
    transcript = transcriber._transcribe_sync(tmp_path / "long.wav", CancellationController())

    assert len(detections) == 1
    assert len(transcribed) == 3
    assert transcript.language == "he"
    assert [(segment.start_ms, segment.end_ms) for segment in transcript.segments] == [
        (100, 500),
        (300_100, 300_500),
        (600_100, 600_500),
    ]


def test_a_recording_with_no_audio_never_loads_a_model(tmp_path):
    loads = []

    class Decoder:
        @staticmethod
        def decode_audio_windows(_source, _cancellation):
            return iter(())

    transcriber = models.WhisperVulkanTranscriber(tmp_path / "whisper.bin", Decoder(), _Lease())
    transcriber._load = lambda: loads.append(True) or (None, ())
    assert transcriber._transcribe_sync(
        tmp_path / "silent.wav", CancellationController()
    ) == SpeechTranscript(None, ())
    assert loads == []


def _qwen_transcriber(tmp_path) -> models.QwenVulkanVisualTranscriber:
    return models.QwenVulkanVisualTranscriber(
        tmp_path / "vision.gguf",
        tmp_path / "mmproj.gguf",
        _Lease(),
    )


def test_qwen_transcription_preserves_exact_prompt_schema_and_decode_arguments(
    monkeypatch, tmp_path
):
    transcriber = _qwen_transcriber(tmp_path)
    observed = {}
    llama = SimpleNamespace(ctx=object())

    def completion(**kwargs):
        observed["completion"] = kwargs
        return iter(
            [
                None,
                {"choices": []},
                {"choices": [{"delta": {}}]},
                {"choices": [{"delta": {"content": '{"visibleText":"שלום",'}}]},
                {"choices": [{"delta": {"content": '"description":"Blue sign."}'}}]},
            ]
        )

    llama.create_chat_completion = completion
    native = SimpleNamespace()
    native.ggml_abort_callback = lambda callback: callback

    def set_abort_callback(context, callback, data):
        observed["abort"] = (context, callback, data)

    native.llama_set_abort_callback = set_abort_callback
    transcriber._ensure_loaded = lambda: llama
    transcriber._runtime = lambda: (object, native, object)
    monkeypatch.setattr(models, "_visual_payload", lambda path: b"\x00\xff")
    frame = VisualFrame(tmp_path / "frame.any", 37, "structured text")
    result = transcriber._transcribe_sync(frame, CancellationController())

    assert observed["abort"][0] is llama.ctx
    assert observed["abort"][1] is transcriber._abort_callback
    assert observed["abort"][2] is None
    assert observed["abort"][1](None) is False
    assert result == VisualTranscript(37, "structured text", "Blue sign.")
    assert observed["completion"] == {
        "messages": [
            {
                "role": "system",
                "content": (
                    "Transcribe visual content faithfully. Preserve every legible script, "
                    "including Hebrew and mixed-direction text. Describe only visible facts."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AP8="},
                    },
                    {
                        "type": "text",
                        "text": (
                            "Return JSON with visibleText containing exact legible text "
                            "(empty when none) and description containing a concise scene "
                            "transcription."
                        ),
                    },
                ],
            },
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 0,
        # No ceiling on the answer (OMNI-0600): a dense page needs what it
        # needs, and truncation surfaced as visual-invalid.
        "max_tokens": None,
        # Guards the 9B's observed repetition runaway (OMNI-0591); mild
        # enough that legitimately repeated words still transcribe.
        "repeat_penalty": 1.15,
        "response_format": {
            "type": "json_object",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["visibleText", "description"],
                "properties": {
                    "visibleText": {"type": "string"},
                    "description": {"type": "string", "minLength": 1},
                },
            },
        },
        "stream": True,
    }


@pytest.mark.parametrize(
    ("payload", "detail"),
    [
        ("not-json", "visual provider returned invalid JSON"),
        ('{"visibleText":"x"}', "visual provider returned invalid fields"),
        (
            '{"visibleText":"x","description":"d","extra":1}',
            "visual provider returned invalid fields",
        ),
    ],
)
def test_qwen_transcription_reports_exact_invalid_output(monkeypatch, tmp_path, payload, detail):
    transcriber = _qwen_transcriber(tmp_path)
    llama = SimpleNamespace(
        ctx=object(),
        create_chat_completion=lambda **_kwargs: iter(
            [{"choices": [{"delta": {"content": payload}}]}]
        ),
    )
    native = SimpleNamespace(
        ggml_abort_callback=lambda callback: callback,
        llama_set_abort_callback=lambda *_arguments: None,
    )
    transcriber._ensure_loaded = lambda: llama
    transcriber._runtime = lambda: (object, native, object)
    monkeypatch.setattr(models, "_visual_payload", lambda _path: b"image")

    with pytest.raises(MediaTranscriptionError) as error:
        transcriber._transcribe_sync(
            VisualFrame(tmp_path / "frame.png", None), CancellationController()
        )
    _assert_media_error(error, "visual-invalid", detail)


@pytest.mark.parametrize("gpu_layers", [-1, 20])
def test_qwen_load_and_release_preserve_every_vulkan_resource(tmp_path, monkeypatch, gpu_layers):
    """OMNI-0649: text and vision honor the same service placement setting."""
    _chosen_gpu_layers(monkeypatch, gpu_layers)
    lease = _Lease()
    transcriber = models.QwenVulkanVisualTranscriber(
        tmp_path / "vision.gguf",
        tmp_path / "mmproj.gguf",
        lease,
    )
    observed = {}
    native = SimpleNamespace(callback=None)
    native.llama_log_callback = lambda callback: callback
    native.llama_log_set = lambda callback, data: observed.update(log=(callback, data))

    class Stack:
        closed = False

        def close(self):
            self.closed = True

    class Handler:
        def __init__(self, *args, **kwargs):
            observed["handler"] = (args, kwargs)
            self._exit_stack = Stack()

    class Llama:
        def __init__(self, **kwargs):
            observed["llama"] = kwargs
            self.closed = False
            callback = observed["log"][0]
            callback(1, b"using device Vulkan0 (Qualified GPU) ", None)
            offloaded = 33 if gpu_layers == -1 else gpu_layers
            callback(1, f"(0000:00:00.0)\noffloaded {offloaded}/33 layers to GPU\n".encode(), None)

        def close(self):
            self.closed = True

    transcriber._runtime = lambda: (Llama, native, Handler)
    llama = transcriber._ensure_loaded()

    assert lease.acquired == 1
    assert transcriber._lease_stream is lease.stream
    assert transcriber._log_callback is observed["log"][0]
    assert observed["log"][1] is None
    assert observed["handler"] == ((str(tmp_path / "mmproj.gguf"),), {"verbose": False})
    assert observed["llama"] == {
        "model_path": str(tmp_path / "vision.gguf"),
        "chat_handler": transcriber._handler,
        "n_ctx": 8192,
        "n_batch": 1024,
        "n_gpu_layers": gpu_layers,
        "offload_kqv": True,
        "op_offload": True,
        "flash_attn": True,
        "verbose": False,
    }
    assert transcriber._ensure_loaded() is llama

    handler = transcriber._handler
    transcriber._abort_callback = object()
    transcriber._release_sync()
    assert handler._exit_stack.closed is True
    assert llama.closed is True
    assert lease.released == [lease.stream]
    assert transcriber._handler is None
    assert transcriber._llama is None
    assert transcriber._abort_callback is None
    assert transcriber._lease_stream is None


def test_qwen_load_releases_resources_and_reports_exact_unproved_offload(tmp_path):
    lease = _Lease()
    transcriber = models.QwenVulkanVisualTranscriber(
        tmp_path / "vision.gguf",
        tmp_path / "mmproj.gguf",
        lease,
    )
    observed = {}
    native = SimpleNamespace()
    native.llama_log_callback = lambda callback: callback
    native.llama_log_set = lambda callback, _data: observed.update(callback=callback)

    class Stack:
        closed = False

        def close(self):
            self.closed = True

    class Handler:
        def __init__(self, *_args, **_kwargs):
            self._exit_stack = Stack()
            observed["handler"] = self

    class Llama:
        def __init__(self, **_kwargs):
            self.closed = False
            observed["llama"] = self
            observed["callback"](
                1,
                b"using device Vulkan0 (Qualified GPU) (0000:00:00.0)\n"
                b"offloaded 0/33 layers to GPU\n",
                None,
            )

        def close(self):
            self.closed = True

    transcriber._runtime = lambda: (Llama, native, Handler)
    with pytest.raises(errors.MediaGpuError) as error:
        transcriber._ensure_loaded()
    assert str(error.value) == "Qwen VL did not prove a Vulkan load"
    assert observed["handler"]._exit_stack.closed is True
    assert observed["llama"].closed is True
    assert lease.released == [lease.stream]


def test_qwen_runtime_and_whisper_context_failures_are_exact(monkeypatch):
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    monkeypatch.setitem(sys.modules, "llama_cpp.llama_chat_format", None)
    with pytest.raises(errors.MediaGpuError) as error:
        models.QwenVulkanVisualTranscriber._runtime()
    assert str(error.value) == "Vulkan llama-cpp-python runtime is unavailable"

    native = types.ModuleType("_pywhispercpp")
    native.freed = []
    native.whisper_free = native.freed.append
    monkeypatch.setitem(sys.modules, "_pywhispercpp", native)
    context = object()
    model = SimpleNamespace(_ctx=context)
    models._close_whisper(model)
    assert model._ctx is None
    assert native.freed == [context]


@given(
    st.lists(st.text(alphabet=st.characters(exclude_characters="\x00"), max_size=24), max_size=8)
)
def test_visible_text_normalization_matches_its_reference(parts):
    """Same order, same content, and nothing said twice."""
    stripped = [part.strip() for part in parts if part.strip()]
    expected = "\n".join(dict.fromkeys(stripped))
    assert visible_text.joined_visible_text(parts) == expected


def test_visible_text_says_everything_once_and_refuses_only_what_is_not_text():
    assert visible_text.joined_visible_text([" alpha ", "", 0, None]) == "alpha\n0\nNone"

    # However long the page is. A dense page of a book used to lose the whole
    # transcription at 16,385 characters, with a message about a slide.
    assert visible_text.joined_visible_text(["x" * 16_385]) == "x" * 16_385

    # A page read twice — its text layer, then the model looking at the
    # rendered picture — said the same sentence twice in the answer.
    assert visible_text.joined_visible_text(("Page 60: a line.", "Page 60: a line.")) == (
        "Page 60: a line."
    )
    # What the model saw and extraction missed is still kept.
    assert visible_text.joined_visible_text(("printed", "printed\nhandwritten")) == (
        "printed\nprinted\nhandwritten"
    )

    with pytest.raises(MediaTranscriptionError) as error:
        visible_text.joined_visible_text(["safe\x00unsafe"])
    _assert_media_error(
        error, "presentation-invalid", "transcribed text is not text: it contains a NUL"
    )

    assert presentations._slide_description("", ("one", "two", "one")) == "one; two"
    assert presentations._slide_description("text", ()) == "Presentation slide containing text."
    assert presentations._slide_description("", ()) == "Blank presentation slide."
    # However busy the slide is: a description of twenty images used to lose
    # the whole transcription past 16,384 characters.
    assert presentations._slide_description("", ("x" * 16_385,)) == "x" * 16_385
    # An empty description is not a description, so the slide is described by
    # what it is rather than by nothing.
    assert presentations._slide_description("", ("",)) == "Blank presentation slide."
    assert presentations._slide_description("text", ("",)) == (
        "Presentation slide containing text."
    )


class _ArchiveInfo:
    def __init__(
        self,
        filename: str,
        size: int = 1,
        *,
        external_attr: int = 0,
        flag_bits: int = 0,
        directory: bool = False,
    ) -> None:
        self.filename = filename
        self.file_size = size
        self.external_attr = external_attr
        self.flag_bits = flag_bits
        self._directory = directory

    def is_dir(self) -> bool:
        return self._directory


class _Archive:
    def __init__(self, infos, content=b"x") -> None:
        self._infos = infos
        self._content = content

    def infolist(self):
        return self._infos

    def read(self, _info):
        return self._content


def test_archive_entries_accept_exact_limits_and_reject_every_unsafe_shape(monkeypatch):
    monkeypatch.setattr(archives, "MAX_ARCHIVE_ENTRIES", 2)
    monkeypatch.setattr(archives, "MAX_ARCHIVE_EXPANDED_BYTES", 3)
    first = _ArchiveInfo("one.xml", 1)
    second = _ArchiveInfo("two.xml", 2)
    assert archives.archive_entries(_Archive([first, second]), KIND) == {
        "one.xml": first,
        "two.xml": second,
    }

    too_many = [first, second, _ArchiveInfo("three.xml", 0)]
    with pytest.raises(MediaTranscriptionError) as error:
        archives.archive_entries(_Archive(too_many), KIND)
    _assert_media_error(error, "presentation-invalid", "presentation archive has too many entries")

    monkeypatch.setattr(archives, "MAX_ARCHIVE_ENTRIES", 10)
    for infos in (
        [_ArchiveInfo("/absolute.xml")],
        [_ArchiveInfo("../escape.xml")],
        [_ArchiveInfo("folder\\escape.xml")],
        [_ArchiveInfo("encrypted.xml", flag_bits=1)],
        [_ArchiveInfo("link.xml", external_attr=stat.S_IFLNK << 16)],
        [_ArchiveInfo("same.xml"), _ArchiveInfo("same.xml")],
    ):
        with pytest.raises(MediaTranscriptionError) as error:
            archives.archive_entries(_Archive(infos), KIND)
        _assert_media_error(error, "presentation-invalid", "presentation archive entry is unsafe")

    with pytest.raises(MediaTranscriptionError) as error:
        archives.archive_entries(_Archive([_ArchiveInfo("one", 2), _ArchiveInfo("two", 2)]), KIND)
    _assert_media_error(
        error, "presentation-invalid", "presentation archive expands beyond its limit"
    )


def test_archive_reads_allow_zero_and_maximum_bytes_but_reject_invalid_entries():
    zero = _ArchiveInfo("zero", 0)
    maximum = _ArchiveInfo("maximum", 3)
    assert (
        archives.read_archive_entry(_Archive([zero], b""), {"zero": zero}, "zero", 3, KIND) == b""
    )
    assert (
        archives.read_archive_entry(
            _Archive([maximum], b"abc"), {"maximum": maximum}, "maximum", 3, KIND
        )
        == b"abc"
    )

    invalid = (
        ({}, "missing"),
        ({"directory": _ArchiveInfo("directory", directory=True)}, "directory"),
        ({"large": _ArchiveInfo("large", 4)}, "large"),
    )
    for entries, name in invalid:
        with pytest.raises(MediaTranscriptionError) as error:
            archives.read_archive_entry(_Archive([]), entries, name, 3, KIND)
        _assert_media_error(
            error, "presentation-invalid", "presentation archive entry is unavailable"
        )

    truncated = _ArchiveInfo("truncated", 3)
    with pytest.raises(MediaTranscriptionError) as error:
        archives.read_archive_entry(
            _Archive([truncated], b"ab"), {"truncated": truncated}, "truncated", 3, KIND
        )
    _assert_media_error(error, "presentation-invalid", "presentation archive entry was truncated")


def test_xml_and_relationship_parsing_preserve_exact_safety_contract():
    with pytest.raises(MediaTranscriptionError) as error:
        archives.xml_root(b"<broken", KIND)
    _assert_media_error(error, "presentation-invalid", "presentation XML is invalid")

    root = archives.xml_root(
        b"""<Relationships>
        <Relationship/>
        <Relationship Id="missing-target"/>
        <Relationship Target="missing-id"/>
        <Relationship Id="external" Target="https://example.test/a" TargetMode="External"/>
        <Relationship Id="valid" Target="../media/image.png"/>
        </Relationships>""",
        KIND,
    )
    assert presentations._relationship_map(root, "ppt/slides/slide1.xml") == {
        "valid": "ppt/media/image.png"
    }

    for target in ("/absolute.png", "../../../escape.png"):
        document = f'<Relationships><Relationship Id="unsafe" Target="{target}"/></Relationships>'
        unsafe = archives.xml_root(document.encode(), KIND)
        with pytest.raises(MediaTranscriptionError) as error:
            presentations._relationship_map(unsafe, "ppt/slides/slide1.xml")
        _assert_media_error(error, "presentation-invalid", "presentation relationship is unsafe")


def test_valid_image_selection_requires_membership_suffix_and_deduplication():
    names = ["one.png", "two.jpg", "three.webp", "four.jpeg", "five.png"]
    entries = {name: object() for name in names}
    entries["unsupported.gif"] = object()
    assert presentations._valid_image_entries(
        ["missing.png", "unsupported.gif", *names], entries
    ) == tuple(names)
    assert presentations._valid_image_entries(["one.png", "one.png"], entries) == ("one.png",)


def _pptx(path: Path, *, image: bytes | None = None) -> Path:
    presentation_xml = """<p:presentation
      xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
      xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
      <p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>
    </p:presentation>"""
    rels_xml = """<Relationships>
      <Relationship Id="rId1" Target="slides/slide1.xml"/>
    </Relationships>"""
    image_xml = '<a:blip r:embed="image"/>' if image is not None else ""
    slide_xml = f"""<p:sld
      xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
      xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
      xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
      <a:t>Hello</a:t><a:t></a:t>{image_xml}
    </p:sld>"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("ppt/presentation.xml", presentation_xml)
        archive.writestr("ppt/_rels/presentation.xml.rels", rels_xml)
        archive.writestr("ppt/slides/slide1.xml", slide_xml)
        if image is not None:
            archive.writestr(
                "ppt/slides/_rels/slide1.xml.rels",
                '<Relationships><Relationship Id="image" '
                'Target="../media/IMAGE.PNG"/></Relationships>',
            )
            archive.writestr("ppt/media/IMAGE.PNG", image)
    return path


def _odp(path: Path) -> Path:
    content = """<office:document-content
      xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
      xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
      xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
      xmlns:xlink="http://www.w3.org/1999/xlink">
      <office:body><office:presentation><draw:page>
        <text:p>Hello <text:span>world</text:span></text:p>
        <draw:image/><draw:image xlink:href="Pictures/diagram.png"/>
      </draw:page></office:presentation></office:body>
    </office:document-content>"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("content.xml", content)
        archive.writestr("Pictures/diagram.png", b"image")
    return path


def _png_bytes() -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (2, 2), "blue").save(stream, format="PNG")
    return stream.getvalue()


def test_pptx_and_odp_blueprints_preserve_relationship_text_and_image_defaults(tmp_path):
    pptx = _pptx(tmp_path / "slides.pptx", image=_png_bytes())
    pptx_blueprints = presentations._presentation_blueprints(pptx)
    assert pptx_blueprints == (presentations._SlideBlueprint(1, "Hello", ("ppt/media/IMAGE.PNG",)),)

    odp = _odp(tmp_path / "slides.odp")
    odp_blueprints = presentations._presentation_blueprints(odp)
    assert odp_blueprints == (
        presentations._SlideBlueprint(1, "Hello world", ("Pictures/diagram.png",)),
    )

    missing = tmp_path / "missing.pptx"
    with zipfile.ZipFile(missing, "w") as archive:
        archive.writestr(
            "ppt/presentation.xml",
            """<p:presentation
              xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
              <p:sldIdLst><p:sldId/></p:sldIdLst>
            </p:presentation>""",
        )
        archive.writestr("ppt/_rels/presentation.xml.rels", "<Relationships/>")
    with pytest.raises(MediaTranscriptionError) as error:
        presentations._presentation_blueprints(missing)
    _assert_media_error(
        error, "presentation-invalid", "presentation slide relationship is unavailable"
    )


def test_presentation_blueprint_archive_and_slide_count_failures_are_exact(monkeypatch, tmp_path):
    invalid = tmp_path / "invalid.pptx"
    invalid.write_bytes(b"not a zip")
    with pytest.raises(MediaTranscriptionError) as error:
        presentations._presentation_blueprints(invalid)
    _assert_media_error(error, "presentation-invalid", "presentation archive could not be decoded")

    unsupported = tmp_path / "slides.zip"
    with zipfile.ZipFile(unsupported, "w"):
        pass
    with pytest.raises(MediaTranscriptionError) as error:
        presentations._presentation_blueprints(unsupported)
    _assert_media_error(error, "presentation-unsupported", "presentation type is unsupported")

    bounded = tmp_path / "bounded.pptx"
    with zipfile.ZipFile(bounded, "w"):
        pass
    monkeypatch.setattr(
        presentations,
        "_pptx_blueprints",
        lambda _archive, _entries: (
            presentations._SlideBlueprint(1, "one", ()),
            presentations._SlideBlueprint(2, "two", ()),
        ),
    )
    assert len(presentations._presentation_blueprints(bounded)) == 2
    monkeypatch.setattr(presentations, "_pptx_blueprints", lambda *_arguments: ())
    with pytest.raises(MediaTranscriptionError) as error:
        presentations._presentation_blueprints(bounded)
    _assert_media_error(error, "presentation-invalid", "presentation slide count is invalid")


def test_presentation_extraction_numbers_images_from_one(tmp_path):
    source = _pptx(tmp_path / "slides.pptx", image=_png_bytes())
    root = tmp_path / "images"
    root.mkdir()
    slides = presentations._extract_presentation(source, root)
    assert slides[0].number == 1
    assert slides[0].text == "Hello"
    assert slides[0].images == (root / "slide-01-image-01.png",)
    assert slides[0].images[0].read_bytes() == _png_bytes()


def test_presentation_image_writer_preserves_lowercase_suffix_and_pixel_boundary(
    monkeypatch, tmp_path
):
    info = _ArchiveInfo("PHOTO.PNG", 3)
    archive = _Archive([info], b"png")

    class OpenedImage:
        def __init__(self, width, height):
            self.width = width
            self.height = height

        def __enter__(self):
            return self

        def __exit__(self, *_arguments):
            return False

        def verify(self):
            return None

    dimensions = iter([(50_000_000, 1), (50_000_000, 1)])
    monkeypatch.setattr(Image, "open", lambda _path: OpenedImage(*next(dimensions)))
    path = presentations._write_presentation_image(
        archive, {"PHOTO.PNG": info}, "PHOTO.PNG", tmp_path, 2, 3
    )
    assert path == tmp_path / "slide-02-image-03.png"
    assert path.read_bytes() == b"png"

    dimensions = iter([(50_000_001, 1), (50_000_001, 1)])
    monkeypatch.setattr(Image, "open", lambda _path: OpenedImage(*next(dimensions)))
    with pytest.raises(MediaTranscriptionError) as error:
        presentations._write_presentation_image(
            archive, {"PHOTO.PNG": info}, "PHOTO.PNG", tmp_path, 1, 1
        )
    _assert_media_error(error, "presentation-invalid", "presentation image is invalid")


@pytest.mark.asyncio
async def test_presentation_transcriber_uses_exact_workspace_and_always_removes_it(
    monkeypatch, tmp_path
):
    root = tmp_path / "workspace"
    root.mkdir()
    observed = {}

    def mkdtemp(*, prefix):
        observed["prefix"] = prefix
        return str(root)

    def rmtree(path, ignore_errors):
        observed["cleanup"] = (path, ignore_errors)

    monkeypatch.setattr(presentations.tempfile, "mkdtemp", mkdtemp)
    monkeypatch.setattr(presentations.shutil, "rmtree", rmtree)
    monkeypatch.setattr(
        presentations,
        "_extract_presentation",
        lambda _source, candidate_root: (
            presentations.PresentationSlide(4, "slide text", (candidate_root / "image.png",)),
        ),
    )

    class Vision:
        async def transcribe(self, frame, cancellation):
            cancellation.raise_if_cancelled()
            assert frame == VisualFrame(root / "image.png", None)
            return VisualTranscript(None, "image text", "diagram")

        async def release(self):
            return None

    result = await presentations.PresentationArchiveTranscriber(Vision()).transcribe(
        tmp_path / "slides.pptx", CancellationController()
    )
    assert result == (VisualTranscript(None, "slide text\nimage text", "diagram", 4),)
    assert observed == {
        "prefix": "omnitensor-presentation-",
        "cleanup": (root, True),
    }


def test_create_wires_one_shared_adapter_lease_and_vision_into_every_port(monkeypatch, tmp_path):
    vision_path = tmp_path / "vision.gguf"
    projector_path = tmp_path / provider.VISION_PROJECTOR
    speech_path = tmp_path / "speech.bin"
    lease_path = tmp_path / "lease"
    for path in (vision_path, projector_path, speech_path, lease_path):
        path.touch()
    bootstrap = PluginBootstrap(
        provider.PLUGIN_ID,
        (
            BootstrapArtifact(
                provider.VISION_ARTIFACT_ID,
                "1",
                "gguf",
                "vision",
                vision_path,
                ((provider.VISION_PROJECTOR, "projector"),),
            ),
            BootstrapArtifact(
                provider.SPEECH_ARTIFACT_ID,
                "1",
                "ggml-whisper",
                "speech",
                speech_path,
            ),
        ),
        None,
        lease_path,
    )
    monkeypatch.setattr(provider, "current_plugin_bootstrap", lambda plugin_id: bootstrap)
    plugin = provider.create()

    assert plugin._probe is plugin._frames
    assert plugin._speech._model_path == speech_path
    assert plugin._speech._decoder is plugin._probe
    # The visual seam is the enrichment wrapper (OMNI-0609): every surface
    # shares the one wrapper, and the vision model inside it shares the lease.
    assert plugin._speech._lease is plugin._vision._vision._lease
    assert plugin._vision._vision._model_path == vision_path
    assert plugin._vision._vision._projector_path == projector_path
    assert plugin._presentations._vision is plugin._vision
    assert plugin._documents._vision is plugin._vision

    projector_path.unlink()
    with pytest.raises(errors.MediaGpuError) as error:
        provider.create()
    assert str(error.value) == "the visual projector is unavailable"


def _chosen_gpu_layers(monkeypatch, layers):
    """This worker's bootstrap, as the host writes it when policy holds a budget."""
    from omnitensor.sdk import PluginBootstrap  # noqa: PLC0415
    from omnitensor.sdk import bootstrap as bootstrap_module  # noqa: PLC0415

    monkeypatch.setattr(
        bootstrap_module,
        "_CURRENT",
        PluginBootstrap("media-transcription", (), None, gpu_layers=layers),
    )


def test_the_vision_load_uses_the_budget_the_host_chose(monkeypatch):
    """The same budget the vulkan runtime honours reaches here (OMNI-0601).

    n_gpu_layers was hard-coded to -1, so a vision model larger than VRAM
    could not ask this provider for a partial offload at all. Since OMNI-0675
    the budget is policy the host hands the worker; a variable left in the
    environment changes nothing.
    """
    from omnitensor.sdk import bootstrap as bootstrap_module  # noqa: PLC0415

    monkeypatch.setenv("OMNITENSOR_GPU_LAYERS", "7")
    monkeypatch.setattr(bootstrap_module, "_CURRENT", None)
    assert models.gpu_layer_budget() == -1
    _chosen_gpu_layers(monkeypatch, 24)
    assert models.gpu_layer_budget() == 24
