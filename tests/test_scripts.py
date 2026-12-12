"""Every script in `scripts/` is runtime source, and no gate loaded most of it.

OMNI-0535. With the root suite, the six provider suites and the template suite
combined, 248 of 256 runtime source files were imported or executed by some
gate. `provider-requirements.py` was run as a subprocess by
`test_ci_supply_chain.py`; `collect-selected-text-acceptance.py` was only read
as text; and `benchmark-transport-codecs.py` and
`generate-media-acceptance-fixtures.py` were touched by nothing at all — a
rename or a broken import in any of them was found by a person running it, not
by a gate.

The discovery is derived, so a fifth script is covered the day it lands rather
than the day somebody remembers to add it here.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import struct
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def script_paths() -> list[Path]:
    """Every script, at any depth.

    `glob("*.py")` reads one level, and a single-level list is how a sibling
    repository shipped a module in a subdirectory that every gate reported as
    fine. There are no subdirectories under `scripts/` today; if one appears,
    what is in it is covered on the day it lands rather than the day somebody
    remembers this file.
    """
    return sorted(
        path
        for path in SCRIPTS.rglob("*.py")
        if not path.name.startswith("_") and "__pycache__" not in path.parts
    )


def load(name: str):
    """Import one hyphenated script by path, the way nothing else can."""
    path = SCRIPTS / name
    module_name = f"omnitensor_script_{path.stem.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_there_are_scripts_to_cover():
    assert [str(path.relative_to(SCRIPTS)) for path in script_paths()] == [
        "benchmark-transport-codecs.py",
        "collect-selected-text-acceptance.py",
        "generate-media-acceptance-fixtures.py",
        "measure-ocr-enrichment.py",
        "provider-requirements.py",
    ]


@pytest.mark.parametrize("path", script_paths(), ids=lambda path: path.name)
def test_every_script_imports(path: Path):
    """A broken import in a script is a script nobody can run.

    Importing is the whole assertion: every one of them guards its entry point
    with `if __name__ == "__main__"`, so nothing here runs a benchmark, opens a
    control socket, or shells out to ffmpeg.
    """
    module = load(path.name)

    assert module.__doc__, f"{path.name} says nothing about what it is for"
    entry = getattr(module, "main", None) or getattr(module, "requirements", None)
    assert callable(entry), f"{path.name} exposes no entry point"


def test_the_selected_text_collector_parses_the_arguments_the_guide_documents():
    module = load("collect-selected-text-acceptance.py")

    parsed = module._arguments(
        [
            "--output",
            "/tmp/out.json",
            "--qwen-model",
            "/models/qwen.gguf",
            "--hebrew-model",
            "/models/dictalm.gguf",
            "--worker-load-receipt",
            "/state/selected-text-worker-load.json",
        ]
    )

    assert parsed.output == Path("/tmp/out.json")
    assert parsed.corpus is None
    assert parsed.timeout_seconds == 90.0

    # Each required option is required: dropping one must refuse rather than
    # collect evidence against a model nobody named.
    for dropped in ("--output", "--qwen-model", "--hebrew-model", "--worker-load-receipt"):
        argv = [
            "--output",
            "/tmp/out.json",
            "--qwen-model",
            "/models/qwen.gguf",
            "--hebrew-model",
            "/models/dictalm.gguf",
            "--worker-load-receipt",
            "/state/receipt.json",
        ]
        index = argv.index(dropped)
        del argv[index : index + 2]
        with pytest.raises(SystemExit):
            module._arguments(argv)


def test_the_selected_text_collector_refuses_a_worker_that_is_not_ready(monkeypatch):
    module = load("collect-selected-text-acceptance.py")
    receipt = object()
    manifest = {"version": "1.1.0"}
    monkeypatch.setattr(
        module,
        "_receipt_artifact_ids",
        lambda observed, declared: (
            (
                "qwen3-8b-q4-k-m",
                "dictalm2-hebrew-q4-k-m",
            )
            if observed is receipt and declared is manifest
            else pytest.fail("wrong readiness inputs")
        ),
    )
    ready = {
        "plugins": [
            {
                "id": "selected-text-tools",
                "version": "1.1.0",
                "workerState": "ready",
                "artifacts": [
                    {"id": "qwen3-8b-q4-k-m", "ready": True},
                    {"id": "dictalm2-hebrew-q4-k-m", "ready": True},
                    {"id": "something-else-the-manifest-declares", "ready": False},
                ],
            }
        ]
    }

    module._require_ready(ready, receipt, manifest)

    for mutate, expected in (
        (lambda plugin: plugin.update(workerState="starting"), "is not ready"),
        (lambda plugin: plugin.update(version="1.0.0"), "is not ready"),
        (
            lambda plugin: plugin.update(artifacts=[{"id": "qwen3-8b-q4-k-m", "ready": True}]),
            "not installed",
        ),
        (
            lambda plugin: plugin["artifacts"][1].update(ready=False),
            "are not ready",
        ),
        (lambda plugin: plugin.update(id="something-else"), "identity is missing"),
    ):
        document = json.loads(json.dumps(ready))
        mutate(document["plugins"][0])
        with pytest.raises(RuntimeError, match=expected):
            module._require_ready(document, receipt, manifest)


def test_the_codec_benchmark_frames_and_measures_what_it_claims_to():
    module = load("benchmark-transport-codecs.py")

    payload = b'{"a":1}'
    framed = module.frame(payload)
    assert struct.unpack(">I", framed[:4])[0] == len(payload)
    assert framed[4:] == payload

    values = module.tensor_values(512)
    assert len(values) == 512
    assert values[0] == 0.0
    assert values[255] == 1.0

    acknowledgement = module.command_acknowledgement()
    assert acknowledgement["status"] == "rejected"
    assert set(acknowledgement["portfolio"]) == {"paused", "profiles", "deviceChoices"}

    document = {"version": 1, "values": values[:8]}
    wire, encode_us, decode_us = module.measure(
        lambda: module.frame(json.dumps(document).encode("utf-8")), 5
    )
    assert json.loads(wire[4:]) == document
    assert encode_us > 0 and decode_us > 0


class _InventoryOnly:
    """A runtime that answers ``describe-plugins`` and nothing else."""

    def __init__(self, inventory: dict) -> None:
        self.inventory = inventory
        self.asked = 0

    def describe_plugins_text(self) -> str:
        self.asked += 1
        return json.dumps(self.inventory)

    def describe_contract_text(self) -> str:
        raise AssertionError("the benchmark asks only for describe-plugins")

    describe_capabilities_text = describe_contract_text

    async def _refused(self, _text: str) -> str:
        raise AssertionError("the benchmark asks only for describe-plugins")

    apply_command_text = resolve_alert_text = submit_job_text = _refused
    cancel_job_text = job_result_text = _refused


@contextlib.contextmanager
def fake_runtime(socket_path: Path, handler):
    """Serve ``handler`` on ``socket_path`` from a loop of its own.

    The benchmark's probe runs its own ``asyncio.run``, so the fake cannot
    share the test's loop: it gets a thread.
    """
    from omnitensor.socket_transport import SocketControlTransport  # noqa: PLC0415

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    transport = SocketControlTransport(socket_path=socket_path)
    try:
        asyncio.run_coroutine_threadsafe(transport.start(handler), loop).result()
        yield transport
    finally:
        asyncio.run_coroutine_threadsafe(transport.stop(), loop).result()
        loop.call_soon_threadsafe(loop.stop)
        thread.join()
        loop.close()


def test_omni_0698_the_codec_probes_read_only_the_paths_they_are_given(tmp_path):
    """The probes used to reach the running service's socket and state file
    from a plain pytest run; they read only what the caller names now."""
    module = load("benchmark-transport-codecs.py")
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"version": 1, "devices": []}), encoding="utf-8")
    socket_path = tmp_path / "run" / "control.sock"
    runtime = _InventoryOnly({"version": 1, "plugins": [{"id": "file-organizer"}]})

    assert module.live_snapshot(state) == {"version": 1, "devices": []}
    with fake_runtime(socket_path, runtime):
        assert module.live_inventory(socket_path) == runtime.inventory
    assert runtime.asked == 1

    # A probe with nothing behind it answers None rather than taking the
    # benchmark down with it.
    assert module.live_snapshot(tmp_path / "absent.json") is None
    assert module.live_inventory(tmp_path / "absent.sock") is None


def test_omni_0698_the_codec_benchmark_measures_the_runtime_it_is_pointed_at(
    tmp_path, monkeypatch, capsys
):
    module = load("benchmark-transport-codecs.py")
    measured: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        module, "bench", lambda label, document, *_a, **_k: measured.append((label, document))
    )
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"version": 1}), encoding="utf-8")
    socket_path = tmp_path / "run" / "control.sock"
    runtime = _InventoryOnly({"version": 1, "plugins": []})

    with fake_runtime(socket_path, runtime):
        module.main(["--state-file", str(state), "--socket", str(socket_path)])

    labels = [label for label, _document in measured]
    assert labels[1] == "2. Live runtime snapshot (real file bytes)"
    assert measured[1][1] == {"version": 1}
    assert labels[2] == "3. Live describe-plugins reply (real, via the control socket)"
    assert measured[2][1] == runtime.inventory
    assert len(labels) == 5

    measured.clear()
    module.main(
        ["--state-file", str(tmp_path / "absent.json"), "--socket", str(tmp_path / "x.sock")]
    )
    output = capsys.readouterr().out
    assert "2. snapshot skipped: no readable state file" in output
    assert "3. describe-plugins skipped" in output
    assert len(measured) == 3


def test_omni_0698_the_codec_benchmark_defaults_to_the_running_services_paths(
    monkeypatch, isolated_runtime_paths
):
    """Unnamed, the paths are the service's own: under this suite that is the
    temporary home `tests/conftest.py` gives every test, never the real one."""
    from omnitensor.composition import DEFAULT_STATE_PATH  # noqa: PLC0415
    from omnitensor.socket_transport import default_socket_path  # noqa: PLC0415

    module = load("benchmark-transport-codecs.py")
    monkeypatch.delenv("OMNITENSOR_STATE_PATH", raising=False)

    arguments = module._arguments([])

    assert arguments.state_file == Path(DEFAULT_STATE_PATH).expanduser()
    assert arguments.socket == default_socket_path()
    assert arguments.state_file.is_relative_to(isolated_runtime_paths / "home")
    assert arguments.socket == isolated_runtime_paths / "run" / "omnitensor" / "control.sock"

    monkeypatch.setenv("OMNITENSOR_STATE_PATH", "/elsewhere/state.json")
    assert module._arguments([]).state_file == Path("/elsewhere/state.json")


def test_the_media_fixture_generator_refuses_a_target_it_would_overwrite(tmp_path):
    module = load("generate-media-acceptance-fixtures.py")

    with pytest.raises(SystemExit, match="new absolute directory"):
        module.generate(Path("relative-target"))
    with pytest.raises(SystemExit, match="new absolute directory"):
        module.generate(tmp_path)

    with pytest.raises(SystemExit, match="tool is unavailable: definitely-not-a-tool"):
        module._command("definitely-not-a-tool")


def test_the_media_fixture_generator_writes_the_one_fixture_that_needs_no_tool(tmp_path):
    """The KOI8-R fixture and the manifest are pure Python; the rest shell out."""
    module = load("generate-media-acceptance-fixtures.py")

    cyrillic = module._generate_text_fixture(tmp_path)
    assert cyrillic == "Привет мир"
    assert (tmp_path / "legacy-koi8-r.txt").read_bytes() == cyrillic.encode("koi8-r")

    assert cyrillic in module._svg(cyrillic)

    module._write_fixture_manifest(tmp_path)
    manifest = json.loads((tmp_path / "fixtures.json").read_text(encoding="utf-8"))
    assert set(manifest) == {"legacy-koi8-r.txt"}
    assert manifest["legacy-koi8-r.txt"]["bytes"] == len(cyrillic.encode("koi8-r"))
    assert len(manifest["legacy-koi8-r.txt"]["sha256"]) == 64


def test_the_provider_requirements_script_drops_only_the_local_distributions():
    module = load("provider-requirements.py")

    media = module.requirements(ROOT / "providers/media-transcription/pyproject.toml")

    assert all(not item.startswith("omnitensor") for item in media)
    assert "pywhispercpp==1.5.0" in media
    # Extras are third-party requirements too, and were exactly what went
    # missing when a provider suite failed 35 of 107.
    runtime = module.requirements(ROOT / "providers/vulkan-runtime/pyproject.toml")
    assert "pymupdf>=1.24" in runtime
    assert "llama-cpp-python==0.3.34" in runtime
    # ncnn is back, as a device listing rather than an embedding engine: it is
    # what finds the workload's Vulkan card for llama.cpp (OMNI-0692).
    assert "ncnn>=1.0.20260526" in runtime
    embeddings = module.requirements(ROOT / "providers/ncnn-embeddings/pyproject.toml")
    assert "ncnn>=1.0.20260526" in embeddings
