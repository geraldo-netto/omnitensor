"""Model calibration (OMNI-0706), entirely with fakes.

Nothing here loads a model or opens a Vulkan device: the child is either a
fake run or a plain Python process that prints events, and the worker's model
load is a stand-in context manager.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import add_pcie_tpu, snapshot_blocks
from hypothesis import given
from hypothesis import strategies as st

from omnitensor import composition
from omnitensor.benchmark import calibration_worker
from omnitensor.benchmark.harness import Outcome, Timing
from omnitensor.benchmark.scoring import Judgement
from omnitensor.calibration import (
    CalibrationError,
    CalibrationModel,
    CalibrationPlan,
    CalibrationResult,
    CalibrationService,
    CalibrationStore,
)
from omnitensor.calibration_planner import RuntimeCalibrationPlanner
from omnitensor.calibration_process import (
    ChildProcessCalibrationRunner,
    WorkerLaunch,
    calibration_command,
)
from omnitensor.client_contract import RuntimeMethod
from omnitensor.contract import RUNTIME_METHODS
from omnitensor.guard import DEFAULT_QUOTAS
from omnitensor.registry import validate_document
from omnitensor.runtime_api import RuntimeAPI
from omnitensor.snapshot import build_snapshot

DIGEST = "a" * 64
CORPUS = {"cases": [{"id": "one", "sources": ["text"]}, {"id": "two", "sources": ["more"]}]}


def plan(workload="selected-text-tools", models=("small", "large"), tmp=Path("/tmp")):
    return CalibrationPlan(
        workload,
        tuple(CalibrationModel(model, tmp / f"{model}.gguf") for model in models),
        tmp / "cases" / f"{workload}.json",
        DIGEST,
        2,
        Path("/dev/dri/renderD128"),
        tmp / "accelerator-gpu-renderD128.lease",
    )


class Planner:
    def __init__(self, refuse=()):
        self.refuse = set(refuse)
        self.asked = []

    def plan(self, workload_id):
        self.asked.append(workload_id)
        if workload_id in self.refuse:
            raise CalibrationError("calibration-no-model", f"{workload_id} has no model")
        return plan(workload_id)


class FakeRun:
    """A child whose events the test releases one at a time."""

    def __init__(self, events=()):
        self.queue: asyncio.Queue = asyncio.Queue()
        for event in events:
            self.queue.put_nowait(event)
        self.stopped = 0
        self.killed = 0

    async def events(self):
        while True:
            event = await self.queue.get()
            if event is None:
                return
            if isinstance(event, Exception):
                raise event
            yield event

    def stop(self):
        self.stopped += 1

    def kill(self):
        self.killed += 1
        self.queue.put_nowait(None)


class Runner:
    def __init__(self):
        self.runs = {}
        self.started = []

    async def start(self, plan):
        self.started.append(plan.workload_id)
        return self.runs.setdefault(plan.workload_id, FakeRun())


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


def service(tmp_path, planner=None, runner=None, changes=None):
    built = CalibrationService(
        planner or Planner(),
        runner or Runner(),
        CalibrationStore(tmp_path / "calibrations.json"),
        clock_ms=lambda: 1_700_000_000_000,
    )
    if changes is not None:
        built.bind_changes(lambda: changes.append(1))
    return built


def valid_snapshot(calibrations, fake_nodes):
    from omnitensor.discovery import detect_devices  # noqa: PLC0415

    add_pcie_tpu(fake_nodes)
    return build_snapshot(
        devices=detect_devices(fake_nodes),
        metrics={},
        profiles={},
        generated_at_ms=1,
        calibrations=calibrations,
        **snapshot_blocks(),
    )


# -- the store ----------------------------------------------------------------


def test_a_result_is_kept_across_a_restart_and_replaces_only_its_model(tmp_path):
    store = CalibrationStore(tmp_path / "calibrations.json")
    first = CalibrationResult("small", 1, 2, 0.5, 3.0, DIGEST, 10)
    store.record("selected-text-tools", first)
    store.record("selected-text-tools", CalibrationResult("large", 2, 2, 1.0, 9.0, DIGEST, 11))
    store.record("selected-text-tools", CalibrationResult("small", 2, 2, 1.0, 2.5, DIGEST, 12))

    reread = CalibrationStore(tmp_path / "calibrations.json").documents()

    assert [item["modelId"] for item in reread["selected-text-tools"]] == ["large", "small"]
    assert reread["selected-text-tools"][1]["correctCases"] == 2
    assert reread["selected-text-tools"][1]["measuredAt"] == 12


@pytest.mark.parametrize(
    "content", [b"not json", b"[]", b'{"version": 2}', b'{"version": 1, "results": {"w": [{}]}}']
)
def test_a_store_this_runtime_cannot_read_is_refused_never_overwritten(tmp_path, content):
    path = tmp_path / "calibrations.json"
    path.write_bytes(content)

    with pytest.raises(CalibrationError) as refused:
        CalibrationStore(path)

    assert refused.value.code == "calibration-store-unreadable"
    assert path.read_bytes() == content


@given(
    st.integers(0, 10_000),
    st.integers(0, 10_000),
    st.floats(0, 1),
    st.floats(0, 1e6),
    st.one_of(st.none(), st.text(min_size=1)),
)
def test_a_result_survives_its_document(correct, total, rules, seconds, failure):
    result = CalibrationResult("model", correct, total, rules, seconds, DIGEST, 1, failure)
    assert CalibrationResult.from_document(result.document()) == result


# -- the queue ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_one_workload_runs_and_a_second_is_queued_not_refused(tmp_path, fake_nodes):
    runner = Runner()
    changes = []
    calibrations = service(tmp_path, runner=runner, changes=changes)

    assert calibrations.request("selected-text-tools") == ("running", None)
    assert calibrations.request("event-extraction") == ("queued", None)
    assert calibrations.request("selected-text-tools") == ("running", None)
    assert calibrations.request("event-extraction") == ("queued", None)
    await settle()
    assert runner.started == ["selected-text-tools"]

    run = runner.runs["selected-text-tools"]
    for event in (
        {"event": "model", "modelId": "small", "index": 1},
        {"event": "case", "modelId": "small", "done": 1, "total": 2},
    ):
        run.queue.put_nowait(event)
    await settle()
    document = calibrations.document()
    assert document["active"] == {
        "workloadId": "selected-text-tools",
        "state": "running",
        "modelId": "small",
        "modelIndex": 1,
        "modelCount": 2,
        "casesDone": 1,
        "caseCount": 2,
    }
    assert document["queued"] == ["event-extraction"]
    assert (
        validate_document("runtime-snapshot.schema.json", valid_snapshot(document, fake_nodes))
        == []
    )

    run.queue.put_nowait(
        {
            "event": "result",
            "modelId": "small",
            "correct": 1,
            "total": 2,
            "rulesScore": 0.75,
            "secondsPerCase": 4.5,
            "failure": None,
        }
    )
    run.queue.put_nowait({"event": "something new"})
    run.queue.put_nowait(None)
    await settle()

    assert runner.started == ["selected-text-tools", "event-extraction"]
    document = calibrations.document()
    assert document["active"]["workloadId"] == "event-extraction"
    assert document["queued"] == []
    assert document["results"]["selected-text-tools"] == [
        {
            "modelId": "small",
            "correctCases": 1,
            "caseCount": 2,
            "rulesScore": 0.75,
            "secondsPerCase": 4.5,
            "corpusSha256": DIGEST,
            "measuredAt": 1_700_000_000_000,
            "failure": None,
        }
    ]
    assert document["rankings"] == {
        "selected-text-tools": [{"rank": 1, "modelId": "small", "measured": True}]
    }
    assert document["notFit"] == {"selected-text-tools": []}
    assert (
        validate_document("runtime-snapshot.schema.json", valid_snapshot(document, fake_nodes))
        == []
    )
    assert changes
    await calibrations.stop()
    assert calibrations.document()["active"] is None


def test_a_model_unfit_on_one_workload_still_ranks_on_the_others(tmp_path):
    """OMNI-0715: unfit is per workload, and unmeasured models come last."""
    store = CalibrationStore(tmp_path / "calibrations.json")

    def record(workload, model, correct, failure=None):
        store.record(
            workload,
            CalibrationResult(model, correct, 2, 1.0, 3.0, DIGEST, 1, failure),
        )

    record("a-workload", "model-a", 2)
    record("a-workload", "model-b", 0, "could not be measured")
    record("b-workload", "model-b", 1)
    record("b-workload", "model-a", 2)

    ranked, unfit = store.rankings(lambda workload: ("model-a", "model-b", "model-c"))

    assert ranked["a-workload"] == [
        {"rank": 1, "modelId": "model-a", "measured": True},
        {"rank": 2, "modelId": "model-c", "measured": False},
    ]
    assert unfit["a-workload"] == [{"modelId": "model-b", "reason": "could not be measured"}]
    assert [item["modelId"] for item in ranked["b-workload"]] == ["model-a", "model-b", "model-c"]
    assert unfit["b-workload"] == []


@pytest.mark.asyncio
async def test_cancel_withdraws_a_queued_one_and_stops_the_running_one_twice(tmp_path):
    runner = Runner()
    calibrations = service(tmp_path, runner=runner)
    calibrations.request("selected-text-tools")
    calibrations.request("event-extraction")
    await settle()

    assert calibrations.cancel("event-extraction") == "cancelled"
    assert calibrations.cancel("event-extraction") == "not-calibrating"
    assert calibrations.cancel("selected-text-tools") == "cancelling"
    run = runner.runs["selected-text-tools"]
    assert (run.stopped, run.killed) == (1, 0)
    assert calibrations.document()["active"]["state"] == "cancelling"
    assert calibrations.cancel("selected-text-tools") == "stopping"
    assert run.killed == 1
    await settle()
    assert calibrations.document() == {
        "active": None,
        "queued": [],
        "results": {},
        "rankings": {},
        "notFit": {},
    }


@pytest.mark.asyncio
async def test_a_cancel_while_the_child_starts_still_reaches_it(tmp_path):
    gate = asyncio.Event()
    run = FakeRun()

    class SlowRunner:
        async def start(self, _plan):
            await gate.wait()
            return run

    calibrations = service(tmp_path, runner=SlowRunner())
    calibrations.request("selected-text-tools")
    await settle()
    calibrations.cancel("selected-text-tools")
    gate.set()
    await settle()
    assert run.stopped == 1
    calibrations.cancel("selected-text-tools")
    await settle()
    assert run.killed == 1

    run = FakeRun()
    gate.clear()
    calibrations.request("selected-text-tools")
    await settle()
    calibrations.cancel("selected-text-tools")
    calibrations.cancel("selected-text-tools")
    gate.set()
    await settle()
    assert run.killed == 1


@pytest.mark.asyncio
async def test_a_child_that_fails_ends_its_run_and_the_queue_goes_on(tmp_path):
    runner = Runner()
    runner.runs["selected-text-tools"] = FakeRun([RuntimeError("the child broke")])
    calibrations = service(tmp_path, runner=runner)
    calibrations.request("selected-text-tools")
    calibrations.request("event-extraction")
    await settle()

    assert runner.started == ["selected-text-tools", "event-extraction"]
    await calibrations.stop()


@pytest.mark.asyncio
async def test_a_workload_with_nothing_to_measure_is_not_calibratable(tmp_path):
    calibrations = service(tmp_path, planner=Planner(refuse={"hardware-health"}))
    assert calibrations.request("hardware-health") == (
        "not-calibratable",
        "hardware-health has no model",
    )
    assert calibrations.document()["active"] is None


# -- the planner --------------------------------------------------------------


def planner(tmp_path, *, models=("small", "missing"), node="/dev/dri/renderD128"):
    cases = tmp_path / "cases"
    cases.mkdir(exist_ok=True)

    def model_file(model_id):
        if model_id == "missing":
            raise FileNotFoundError(model_id)
        return tmp_path / f"{model_id}.gguf"

    return RuntimeCalibrationPlanner(
        selectable_models=lambda _workload: models,
        model_file=model_file,
        render_node=lambda _workload: None if node is None else Path(node),
        lease=lambda node: tmp_path / f"accelerator-gpu-{Path(node).name}.lease",
        case_root=lambda: cases,
    )


def test_a_plan_names_the_corpus_digest_the_installed_models_and_the_card(tmp_path):
    subject = planner(tmp_path)
    corpus = tmp_path / "cases" / "selected-text-tools.json"
    corpus.write_text(json.dumps(CORPUS))

    planned = subject.plan("selected-text-tools")

    assert planned.corpus == corpus
    assert planned.corpus_sha256 == hashlib.sha256(corpus.read_bytes()).hexdigest()
    assert planned.case_count == 2
    assert [model.model_id for model in planned.models] == ["small"]
    assert planned.render_node == Path("/dev/dri/renderD128")


@pytest.mark.parametrize(
    "corpus,models,node,code",
    [
        (None, ("small",), "/dev/dri/renderD128", "calibration-corpus-missing"),
        ("not json", ("small",), "/dev/dri/renderD128", "calibration-corpus-invalid"),
        (json.dumps(CORPUS), ("missing",), "/dev/dri/renderD128", "calibration-no-model"),
        (json.dumps(CORPUS), ("small",), None, "calibration-no-gpu"),
    ],
)
def test_a_workload_that_cannot_be_measured_says_why(tmp_path, corpus, models, node, code):
    subject = planner(tmp_path, models=models, node=node)
    if corpus is not None:
        (tmp_path / "cases" / "w.json").write_text(corpus)
    with pytest.raises(CalibrationError) as refused:
        subject.plan("w")
    assert refused.value.code == code


# -- the child: its command and the process adapter ---------------------------


def test_the_child_runs_in_the_worker_sandbox_with_only_the_workload_s_card(tmp_path):
    planned = plan(tmp=tmp_path)
    planned.corpus.parent.mkdir()
    planned.lease.touch()
    for model in planned.models:
        model.path.write_bytes(b"GGUF")
    argv = calibration_command(planned, WorkerLaunch(sys.executable, ()))

    assert argv[0] == "/usr/bin/bwrap"
    assert "--unshare-net" in argv and "--clearenv" in argv
    split = argv.index("--")
    sandbox, command = argv[:split], argv[split + 1 :]
    devices = [sandbox[i + 1] for i, item in enumerate(sandbox) if item == "--dev-bind-try"]
    assert devices == ["/dev/dri/renderD128"]
    writable = [sandbox[i + 1] for i, item in enumerate(sandbox) if item == "--bind-try"]
    assert writable == [str(planned.lease)]
    assert list(command[:3]) == [sys.executable, "-m", "omnitensor.benchmark.calibration_worker"]
    assert f"small={tmp_path / 'small.gguf'}" in command
    assert command[command.index("--cases-root") + 1] == str(planned.corpus.parent)


CHILD = r"""
import json, sys
print(json.dumps({"event": "model", "modelId": "small", "index": 1}), flush=True)
print("a native library said something", flush=True)
print(json.dumps([1, 2]), flush=True)
line = sys.stdin.readline()
case = {"event": "case", "modelId": "small", "done": 1, "total": 2}
print(json.dumps(dict(case, heard=line.strip())), flush=True)
"""


@pytest.mark.asyncio
async def test_the_process_adapter_reads_events_and_sends_stop(tmp_path):
    runner = ChildProcessCalibrationRunner(
        lambda: WorkerLaunch(sys.executable, ()),
        command=lambda _plan, launch: (launch.executable, "-c", CHILD),
    )
    run = await runner.start(plan(tmp=tmp_path))
    events = []
    async for event in run.events():
        events.append(event)
        if event["event"] == "model":
            run.stop()
            run.stop()
    assert [event["event"] for event in events] == ["model", "case"]
    assert events[1]["heard"] == "stop"
    run.kill()


@pytest.mark.asyncio
async def test_kill_ends_a_child_at_once(tmp_path):
    runner = ChildProcessCalibrationRunner(
        lambda: WorkerLaunch(sys.executable, ()),
        command=lambda _plan, launch: (launch.executable, "-c", "import time; time.sleep(60)"),
    )
    run = await runner.start(plan(tmp=tmp_path))
    run.kill()
    assert [event async for event in run.events()] == []
    assert run.process.returncode is not None


# -- the child: what it measures ----------------------------------------------


def outcome(case, correct=True, seconds=2.0):
    judgement = Judgement(case.id, ("rule",) if correct else (), () if correct else ("rule",))
    return Outcome(case.id, judgement, Timing(seconds, 10), {})


class Loaded:
    def __init__(self, loads, fail=()):
        self.loads = loads
        self.fail = set(fail)

    def __call__(self, path):
        @contextlib.contextmanager
        def held():
            if path.name in self.fail:
                raise RuntimeError("the GPU refused the load")
            self.loads.append(path.name)
            yield SimpleNamespace(runtime=SimpleNamespace(stream_observer=None), store=object())
            self.loads.append(f"released {path.name}")

        return held()


def cases():
    from omnitensor.benchmark.cases import Case  # noqa: PLC0415

    return (Case("one", "w", ("a",)), Case("two", "w", ("b",)))


def test_each_model_is_measured_in_turn_and_a_failed_load_is_its_result(monkeypatch):
    async def run_case(_runtime, _task, case, _store, **_options):
        return outcome(case, correct=case.id == "one", seconds=3.0)

    monkeypatch.setattr(calibration_worker, "run_case", run_case)
    loads, events = [], []

    calibration_worker.calibrate(
        [("small", Path("small.gguf")), ("broken", Path("broken.gguf")), ("large", Path("l.gguf"))],
        cases(),
        load=Loaded(loads, fail={"broken.gguf"}),
        task_factory=object,
        emit=events.append,
        stopped=lambda: False,
    )

    assert loads == ["small.gguf", "released small.gguf", "l.gguf", "released l.gguf"]
    results = [event for event in events if event["event"] == "result"]
    assert results[0] == {
        "event": "result",
        "modelId": "small",
        "correct": 1,
        "total": 2,
        "rulesScore": 0.5,
        "secondsPerCase": 3.0,
        "failure": None,
    }
    assert results[1]["modelId"] == "broken"
    assert results[1]["failure"] == "RuntimeError: the GPU refused the load"
    assert [event["index"] for event in events if event["event"] == "model"] == [1, 2, 3]
    assert [event["done"] for event in events if event["event"] == "case"] == [1, 2, 1, 2]


def test_a_stop_ends_between_cases_and_the_interrupted_model_reports_nothing(monkeypatch):
    seen = []

    async def run_case(_runtime, _task, case, _store, **_options):
        seen.append(case.id)
        return outcome(case)

    monkeypatch.setattr(calibration_worker, "run_case", run_case)
    events = []

    calibration_worker.calibrate(
        [("small", Path("small.gguf")), ("large", Path("large.gguf"))],
        cases(),
        load=Loaded([]),
        task_factory=object,
        emit=events.append,
        stopped=lambda: len(seen) >= 1,
    )

    assert seen == ["one"]
    assert [event["event"] for event in events] == ["model", "case"]


def test_stop_is_heard_from_the_service_or_when_it_goes_away():
    import threading  # noqa: PLC0415

    heard = threading.Event()
    calibration_worker.watch_for_stop(["noise\n", "stop\n", "after\n"], heard)
    assert heard.is_set()
    gone = threading.Event()
    calibration_worker.watch_for_stop([], gone)
    assert gone.is_set()


def test_the_worker_entry_measures_on_the_sandbox_s_card(monkeypatch, tmp_path):
    import os  # noqa: PLC0415

    from omnitensor import gpu_choice  # noqa: PLC0415
    from omnitensor.benchmark import bench_cli  # noqa: PLC0415

    (tmp_path / "w.json").write_text(json.dumps(CORPUS))
    device = object()
    monkeypatch.setattr(gpu_choice, "ggml_workload_device", lambda: device)
    monkeypatch.setattr(bench_cli, "tasks", lambda: {"w": object})
    asked = []

    def loaded_model(path, card, *, lease, workload):
        asked.append((path, card, lease, workload))
        return Loaded([])(path)

    async def run_case(_runtime, _task, case, _store, **_options):
        return outcome(case)

    monkeypatch.setattr(calibration_worker, "loaded_model", loaded_model)
    monkeypatch.setattr(calibration_worker, "run_case", run_case)
    read, write = os.pipe()
    status = calibration_worker.main(
        [
            "--workload",
            "w",
            "--cases-root",
            str(tmp_path),
            "--lease",
            str(tmp_path / "lease"),
            "--model",
            f"small={tmp_path / 'small.gguf'}",
        ],
        stdin=_Blocking(),
        stdout_fd=write,
    )
    os.close(write)
    lines = os.fdopen(read).read().splitlines()

    assert status == 0
    assert asked == [(tmp_path / "small.gguf", device, tmp_path / "lease", "w")]
    assert [json.loads(line)["event"] for line in lines] == ["model", "case", "case", "result"]


class _Blocking:
    """A standard input the service keeps open and never writes."""

    def __iter__(self):
        return self

    def __next__(self):
        import time  # noqa: PLC0415

        time.sleep(3600)
        raise StopIteration


def test_a_model_argument_is_an_id_and_a_path():
    with pytest.raises(SystemExit):
        calibration_worker.parser().parse_args(
            ["--workload", "w", "--cases-root", "/c", "--lease", "/l", "--model", "nopath"]
        )


# -- the control boundary -----------------------------------------------------


def test_the_two_methods_are_announced_dispatched_and_given_quotas():
    for method in (RuntimeMethod.START_CALIBRATION, RuntimeMethod.CANCEL_CALIBRATION):
        assert method in RUNTIME_METHODS
        assert method in DEFAULT_QUOTAS


def api(calibrations=None):
    return RuntimeAPI(control=None, jobs=None, calibrations=calibrations)


@pytest.mark.asyncio
async def test_the_api_answers_every_status_in_its_own_schema(tmp_path):
    calibrations = service(tmp_path, planner=Planner(refuse={"hardware-health"}))
    subject = api(calibrations)

    async def call(method, text):
        reply = json.loads(await getattr(subject, method)(text))
        assert validate_document("runtime-calibration-reply.schema.json", reply) == []
        return reply

    start, cancel = "start_calibration_text", "cancel_calibration_text"
    request = json.dumps({"version": 1, "workloadId": "selected-text-tools"})
    assert (await call(start, request))["status"] == "running"
    assert (await call(cancel, request))["status"] == "cancelling"
    assert (await call(start, "not json"))["status"] == "request-invalid"
    assert (await call(cancel, json.dumps({"version": 1})))["status"] == "request-invalid"
    refused = await call(start, json.dumps({"version": 1, "workloadId": "hardware-health"}))
    assert refused == {
        "version": 1,
        "status": "not-calibratable",
        "workloadId": "hardware-health",
        "detail": "hardware-health has no model",
    }
    assert (await call(cancel, json.dumps({"version": 1, "workloadId": "x"})))["status"] == (
        "not-calibrating"
    )
    unavailable = json.loads(await api().start_calibration_text(request))
    assert unavailable["status"] == "unavailable"
    await calibrations.stop()


# -- the wiring ---------------------------------------------------------------


def test_only_an_installed_plugin_runtime_can_calibrate(tmp_path):
    from omnitensor.plugins.loading import InstalledPluginRuntime  # noqa: PLC0415

    assert (
        composition._calibration_service(
            {},
            runtime=object(),
            control=None,
            devices=None,
            artifact_root=tmp_path,
            libraries=(),
            state_root=tmp_path,
        )
        is None
    )
    runtime = InstalledPluginRuntime(tmp_path, worker_state_root=tmp_path / "plugin-state")
    built = composition._calibration_service(
        {},
        runtime=runtime,
        control=SimpleNamespace(state=SimpleNamespace(device_for=lambda *_: None)),
        devices=SimpleNamespace(devices=()),
        artifact_root=tmp_path / "artifacts",
        libraries=(),
        state_root=tmp_path,
    )
    assert isinstance(built, CalibrationService)
    assert runtime.selectable_models("no-such-plugin") == ()
    assert runtime.worker_import_paths == ()
    assert built.request("no-such-workload")[0] == "not-calibratable"


def test_a_workload_s_selectable_models_are_the_artifacts_a_person_may_choose(tmp_path):
    from omnitensor.plugins.loading import InstalledPluginRuntime  # noqa: PLC0415

    runtime = InstalledPluginRuntime(tmp_path, python_executable="/usr/bin/python3")
    manifest = {
        "plugin": {
            "artifacts": [
                {"id": "embedder", "selectable": False},
                {"id": "small"},
                {"id": "large", "selectable": True},
                {"id": "medium", "selectable": True},
            ]
        }
    }
    runtime._plugin = lambda plugin_id: (
        SimpleNamespace(manifest=manifest) if plugin_id == "selected-text-tools" else None
    )

    assert runtime.selectable_models("selected-text-tools") == ("large", "medium")
    assert runtime.python_executable == "/usr/bin/python3"
    assert runtime.worker_state_root is None


def test_a_generation_that_does_not_end_disqualifies_the_model_on_this_workload(monkeypatch):
    """OMNI-0714: the looping case stops, the model's other cases never run, and
    the next model is measured as usual."""
    from omnitensor.benchmark.endless import EndlessGenerationError  # noqa: PLC0415

    seen = []

    async def run_case(runtime, _task, case, _store, *, cancellation, **_options):
        seen.append(case.id)
        if runtime.looping:
            try:
                runtime.stream_observer("ab" * 600)
            except EndlessGenerationError:
                return Outcome(
                    case.id, Judgement(case.id, (), ("rule",)), Timing(1.0, 0), None, "x"
                )
        return outcome(case)

    monkeypatch.setattr(calibration_worker, "run_case", run_case)
    events = []

    def load(path):
        @contextlib.contextmanager
        def held():
            yield SimpleNamespace(
                runtime=SimpleNamespace(stream_observer=None, looping=path.name == "loop.gguf"),
                store=object(),
            )

        return held()

    calibration_worker.calibrate(
        [("loops", Path("loop.gguf")), ("fine", Path("fine.gguf"))],
        cases(),
        load=load,
        task_factory=object,
        emit=events.append,
        stopped=lambda: False,
    )

    assert seen == ["one", "one", "two"]
    results = {event["modelId"]: event for event in events if event["event"] == "result"}
    assert results["loops"]["failure"].startswith("generation does not end on one: ")
    assert results["fine"]["failure"] is None


@pytest.mark.asyncio
async def test_a_model_that_failed_on_a_workload_is_not_run_on_it_again(tmp_path):
    runner = Runner()
    calibrations = service(tmp_path, runner=runner)
    calibrations._store.record(
        "selected-text-tools",
        CalibrationResult("small", 0, 2, 0.0, 0.0, DIGEST, 1, "generation does not end on one"),
    )
    planned = []
    original = runner.start

    async def start(plan_):
        planned.append([model.model_id for model in plan_.models])
        return await original(plan_)

    runner.start = start

    calibrations.request("selected-text-tools")
    await settle()

    assert planned == [["large"]]
    await calibrations.stop()
