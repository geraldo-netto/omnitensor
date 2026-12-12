"""Composition and host-port boundaries kept outside the service lifecycle."""

from __future__ import annotations

import ast
import inspect
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st
from importrules import forbidden_imports

from omnitensor import (
    artifact_readiness,
    dispatch,
    dispatch_routing,
    profile_selection,
    runtime_api,
    service,
    telemetry_observation,
)
from omnitensor import host as host_module
from omnitensor.artifact_readiness import ArtifactResolver
from omnitensor.composition import (
    ServiceEnvironment,
    _env_accelerator_device_ids,
    _env_input_roots,
    _env_path,
    _env_paths,
    build_service,
    build_service_from_env,
)
from omnitensor.device_registry import DeviceRegistry
from omnitensor.discovery import Device, DiscoveryPaths
from omnitensor.dispatch import InferenceJobDispatcher
from omnitensor.execution import _build_executor, build_executors
from omnitensor.executors.gpu import CompositeGpuExecutor, GpuExecutor
from omnitensor.executors.npu import NpuExecutor
from omnitensor.executors.vulkan import VulkanGpuExecutor
from omnitensor.host import (
    EventDrivenDeviceDiscovery,
    FileSnapshotPublisher,
    SysfsDeviceDiscovery,
    build_host_ports,
)
from omnitensor.jobs import UnavailableJobDispatcher
from omnitensor.kernel_telemetry import UnixSocketAggregateSource
from omnitensor.plugins.artifacts import ArtifactReference, ArtifactResolution
from omnitensor.plugins.grants import GrantLedger
from omnitensor.plugins.job_results import JobResultStore
from omnitensor.plugins.protocol import PluginProgress
from omnitensor.plugins.settings import PluginSettingsStore
from omnitensor.plugins.summaries import ResultSummaryRegistry
from omnitensor.plugins.telemetry import PluginTelemetryRegistry
from omnitensor.ports import (
    PluginCatalogSnapshot,
    PluginIdentitySource,
    PluginJobRuntime,
    PluginPermissionSource,
    PluginRuntimeSnapshot,
    PluginSnapshotSource,
    RuntimeHandler,
)
from omnitensor.registry import bundled_workloads_path
from omnitensor.scheduler_observation import SchedulerObservation
from omnitensor.socket_transport import SocketControlTransport, default_socket_path
from omnitensor.state import PolicyStore

MUTMUT_TRAMPOLINE_MODULE = "mutmut.mutation.trampoline"
MUTMUT_MAIN_WRAPPER_PREFIX = "x_main__mutmut_"


def _top_level_service_owners(source: str) -> set[str]:
    tree = ast.parse(source)
    owners = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }
    mutmut_instrumented = any(
        isinstance(node, ast.ImportFrom) and node.module == MUTMUT_TRAMPOLINE_MODULE
        for node in tree.body
    )
    if mutmut_instrumented:
        owners = {name for name in owners if not name.startswith(MUTMUT_MAIN_WRAPPER_PREFIX)}
    return owners


def test_service_public_facade_preserves_extracted_object_identity():
    assert service.RuntimeAPI is runtime_api.RuntimeAPI
    assert service.TelemetryJobObserver is telemetry_observation.TelemetryJobObserver
    assert service.profile_statuses is profile_selection.profile_statuses
    # Each says where it is actually defined: claiming the facade made every
    # traceback and pickle name a module the class is not written in.
    assert service.RuntimeAPI.__module__ == "omnitensor.runtime_api"
    assert service.TelemetryJobObserver.__module__ == "omnitensor.telemetry_observation"
    for name in (
        "ARTIFACT_UNAVAILABLE",
        "CONSENT_MISSING",
        "NO_MODEL",
        "PAUSED_BY_POLICY",
        "PROFILE_DISABLED",
        "SERVING",
    ):
        assert getattr(service, name) == getattr(profile_selection, name)


def test_service_drops_only_private_compatibility_owners():
    for name in (
        "_PluginAwareDispatcher",
        "_admit_plugin_job",
        "_build_executor",
        "_env_accelerator_device_ids",
        "_env_path",
        "_env_paths",
        "_profile_status",
    ):
        assert not hasattr(service, name)

    owned = _top_level_service_owners(Path(service.__file__).read_text(encoding="utf-8"))
    assert owned == {"OmniTensorService", "main"}


def test_service_owner_check_ignores_only_instrumented_main_wrappers():
    instrumented = f"""
from {MUTMUT_TRAMPOLINE_MODULE} import wrap_in_trampoline
class OmniTensorService:
    pass
def main():
    pass
def x_main__mutmut_orig():
    pass
def x_main__mutmut_1():
    pass
def x_unexpected__mutmut_1():
    pass
"""
    uninstrumented = instrumented.replace(
        f"from {MUTMUT_TRAMPOLINE_MODULE} import wrap_in_trampoline\n", ""
    )

    assert _top_level_service_owners(instrumented) == {
        "OmniTensorService",
        "main",
        "x_unexpected__mutmut_1",
    }
    assert "x_main__mutmut_orig" in _top_level_service_owners(uninstrumented)


def test_extracted_service_owners_have_no_static_service_backedge():
    owners = (
        artifact_readiness,
        dispatch_routing,
        profile_selection,
        runtime_api,
        telemetry_observation,
    )
    # Every import form, through the shared rule: this read `ast.ImportFrom`
    # alone, so `import omnitensor.service` in an extracted owner passed it.
    assert (
        forbidden_imports(
            [Path(owner.__file__) for owner in owners],
            ["omnitensor.service"],
            source_root=Path(__file__).parents[1] / "src",
        )
        == []
    )


def test_artifact_resolution_cache_preserves_the_primary_stamp_contract(tmp_path):
    reference = ArtifactReference("model", "1.0.0", "onnx", "0" * 64)
    resolutions = {}
    stamps = iter(((reference, 7, 11), (reference, 7, 11), (reference, 8, 12)))
    expected = ArtifactResolution(True, tmp_path / "model.onnx", "", 7)

    class Store:
        def __init__(self):
            self.calls = 0

        def resolve(self, actual):
            assert actual is reference
            self.calls += 1
            return expected

    store = Store()

    def call():
        return artifact_readiness.cached_resolution(
            "model", reference, store, resolutions, lambda *_args: next(stamps)
        )

    assert call() is expected
    assert call() is expected
    assert store.calls == 1
    assert call() is expected
    assert store.calls == 2


def test_dispatch_artifact_source_uses_the_stamp_cached_resolver():
    reference = ArtifactReference("model", "1.0.0", "onnx", "0" * 64)
    expected = ArtifactResolution(True, Path("/models/cached.onnx"), "", 7)
    calls = []
    source = dispatch_routing.CachedArtifactSource(
        lambda artifact_id, actual: calls.append((artifact_id, actual)) or expected
    )

    assert source.resolve(reference) is expected
    assert calls == [("model", reference)]


class _ArtifactStore:
    """The narrow contract dispatch asks of an artifact store."""

    def resolve(self, reference):
        raise AssertionError("not resolved in this test")


def test_default_dispatcher_wraps_only_a_configured_store_with_the_cache():
    raw_store = _ArtifactStore()
    workloads = {}
    scheduler = object()
    executors = {}

    def cached(_artifact_id, _reference):
        return None

    def identity(_profile_id, _backend):
        return "gpu-renderD128"

    def exact(_backend, _device_id):
        return None

    unavailable = dispatch_routing.default_dispatcher({}, None, {}, None, ())
    direct = dispatch_routing.default_dispatcher(
        workloads, scheduler, executors, raw_store, ("/allowed",)
    )
    wrapped = dispatch_routing.default_dispatcher(
        {},
        None,
        {},
        raw_store,
        (),
        resolve_artifact=cached,
        device_identity=identity,
        executor_for_device=exact,
    )

    assert isinstance(unavailable, UnavailableJobDispatcher)
    assert isinstance(direct, InferenceJobDispatcher)
    assert direct._workloads is workloads
    assert direct._scheduler is scheduler
    assert direct._executors is executors
    assert direct._artifacts is raw_store
    assert direct._input_roots.roots == (Path("/allowed"),)
    assert isinstance(wrapped, InferenceJobDispatcher)
    assert isinstance(wrapped._artifacts, dispatch_routing.CachedArtifactSource)
    assert wrapped._artifacts._resolve is cached
    assert wrapped._device_identity is identity
    assert wrapped._executor_for_device is exact


def test_runner_routing_forwards_every_composition_dependency(monkeypatch):
    expected = object()
    dependencies = {
        name: object()
        for name in (
            "workloads",
            "dispatcher",
            "resolve_artifact",
            "cancellations",
            "is_paused",
            "is_enabled",
            "allows_permission",
            "deliver",
            "progress",
        )
    }

    def build(workloads, **options):
        assert workloads is dependencies["workloads"]
        assert options == {
            "dispatcher": dependencies["dispatcher"],
            "resolve_artifact": dependencies["resolve_artifact"],
            "encode_result": dispatch_routing.inference_result_payload,
            "cancellations": dependencies["cancellations"],
            "is_paused": dependencies["is_paused"],
            "is_enabled": dependencies["is_enabled"],
            "allows_permission": dependencies["allows_permission"],
            "deliver": dependencies["deliver"],
            "progress": dependencies["progress"],
        }
        return expected

    monkeypatch.setattr(dispatch_routing, "build_plugin_runners", build)

    assert dispatch_routing.build_runners(**dependencies) is expected


def test_service_builders_forward_live_runtime_owners(monkeypatch):
    subject = object.__new__(service.OmniTensorService)
    subject._workloads = object()
    subject._scheduler = object()
    subject._executors = {"gpu": object()}
    subject._artifacts = artifact_readiness.ArtifactResolver(
        None, object(), workloads_of=dict, plugins_of=tuple
    )
    subject._input_roots = object()
    subject._job_dispatcher = object()
    subject._cancellations = object()
    subject.control = SimpleNamespace(state=SimpleNamespace(paused=True))
    dispatcher_result = object()
    runners_result = object()

    def default_dispatcher(workloads, scheduler, executors, artifact_store, roots, **options):
        assert workloads is subject._workloads
        assert scheduler is subject._scheduler
        assert executors() is subject._executors
        assert artifact_store is subject._artifact_store
        assert roots is subject._input_roots
        assert options["resolve_artifact"].__self__ is subject
        assert options["executor_view"].__self__ is subject
        assert options["scheduler_lane"].__self__ is subject
        assert options["device_identity"].__self__ is subject
        assert options["executor_for_device"].__self__ is subject
        return dispatcher_result

    def build_runners(workloads, **options):
        assert workloads is subject._workloads
        assert options["dispatcher"] is subject._job_dispatcher
        assert options["resolve_artifact"].__self__ is subject
        assert options["cancellations"] is subject._cancellations
        assert options["is_paused"]() is True
        assert options["is_enabled"].__self__ is subject
        assert options["allows_permission"].__self__ is subject
        assert options["deliver"].__self__ is subject
        assert options["progress"].__self__ is subject
        return runners_result

    monkeypatch.setattr(service.routing, "build_runners", build_runners)

    assert subject._build_dispatcher(default_dispatcher) is dispatcher_result
    assert subject._build_runners() is runners_result


def test_artifact_owner_builds_plugin_references_in_canonical_companion_order():
    plugin = SimpleNamespace(
        manifest={
            "plugin": {
                "artifacts": [
                    {
                        "id": "plugin-model",
                        "version": "2.0.0",
                        "format": "onnx",
                        "sha256": "a" * 64,
                        "companions": {"z.bin": "c" * 64, "a.bin": "b" * 64},
                    }
                ]
            }
        }
    )

    reference = artifact_readiness.declared_reference("plugin-model", {}, lambda: (plugin,))

    assert reference == ArtifactReference(
        "plugin-model",
        "2.0.0",
        "onnx",
        "a" * 64,
        (("a.bin", "b" * 64), ("z.bin", "c" * 64)),
    )


def test_bundled_artifact_lookup_does_not_require_a_plugin_snapshot(monkeypatch):
    expected = ArtifactReference("bundled-model", "1.0.0", "onnx", "d" * 64)
    model = {"id": "bundled-model"}
    workload = SimpleNamespace(models=(model,))
    monkeypatch.setattr(
        artifact_readiness,
        "declared_artifact_reference",
        lambda actual_workload, actual_model: (
            expected if (actual_workload, actual_model) == (workload, model) else None
        ),
    )

    def unavailable_plugins():
        raise AssertionError("plugin snapshot must stay lazy after a bundled hit")

    assert (
        artifact_readiness.declared_reference(
            "bundled-model", {"profile": workload}, unavailable_plugins
        )
        is expected
    )


def test_public_service_dispatch_seams_remain_live(monkeypatch):
    # The vocabulary comes from omnitensor.contract, not from whatever the
    # composition module happens to re-export at call time.
    monkeypatch.setattr(runtime_api, "RUNTIME_METHODS", ("custom-method",))
    contract_calls = []
    monkeypatch.setattr(
        runtime_api,
        "contract_document_text",
        lambda methods: contract_calls.append(methods) or "contract",
    )
    callers = SimpleNamespace(owner_token=lambda: "uid:1000")
    api = runtime_api.RuntimeAPI(None, None, callers=callers)
    assert api.describe_contract_text() == "contract"
    assert contract_calls == [("custom-method",)]

    monkeypatch.setattr(
        profile_selection,
        "select_backend",
        lambda *_args: SimpleNamespace(backend="gpu", reason="", code=""),
    )
    status = profile_selection.profile_status(
        SimpleNamespace(id="profile", models=()),
        {},
        {"queued": 0, "running": 0},
        SimpleNamespace(paused=False, profiles={}),
        reasons=profile_selection.ReasonCodes(no_model="custom-no-model"),
    )
    assert status["reason"] == "custom-no-model"
    assert (
        profile_selection.profile_status(
            SimpleNamespace(id="profile", models=()),
            {},
            {"queued": 0, "running": 0},
            SimpleNamespace(paused=False, profiles={}),
        )["reason"]
        == profile_selection.NO_MODEL
    )


def test_telemetry_observers_resolve_live_state_and_preserve_forecast_routing():
    calls = []

    class Registry:
        def __init__(self, label):
            self.label = label

        def publish(self, **document):
            calls.append((self.label, document))

    current = [Registry("first")]
    observer = telemetry_observation.ResultSummaryObserver(
        lambda: current[0],
        clock_ms=lambda: 7,
    )
    observer.summarize(
        "job-1",
        {
            "profileId": "visual-library",
            "reading": {"kind": "classification", "top": [{"index": 2, "score": 0.5}]},
        },
    )
    current[0] = Registry("second")
    observer.summarize(
        "job-2",
        {
            "profileId": "forecast",
            "reading": {
                "kind": "forecast",
                "targetFeature": "load",
                "horizon": 1,
                "value": 3,
            },
        },
        publish_forecast=lambda *values: calls.append(("forecast", values)),
    )
    assert calls[0][0] == "first"
    assert calls[1][0] == "forecast"


def test_omni_0668_classifier_publishes_the_complete_label():
    from omnitensor.plugins.summaries import ResultSummaryRegistry

    summaries = ResultSummaryRegistry(alert_id_factory=lambda: "alert-1")
    label = "分類結果" * 50
    observer = telemetry_observation.ResultSummaryObserver(lambda: summaries, clock_ms=lambda: 7)
    observer.summarize(
        "job-1",
        {
            "profileId": "visual-library",
            "reading": {"top": [{"label": label, "score": 0.8}]},
        },
    )
    assert summaries.documents()[0]["title"] == label


def test_invalid_plugin_runtime_returns_empty_inventory_without_reading_clock():
    def forbidden_clock():
        raise AssertionError("fail-closed inventory must not read the clock")

    assert json.loads(
        telemetry_observation.describe_plugins(
            object(),
            lambda _artifact_id: None,
            clock_ms=forbidden_clock,
        )
    ) == {"version": 1, "generatedAt": 1, "plugins": []}


def test_the_inventory_carries_stored_settings_when_the_runtime_persists_them():
    """OMNI-0558: the wire carries the values a workload runs on and the
    revision an update must name; a runtime that persists nothing publishes
    neither field rather than null."""
    from conftest import sample_plugin_manifest  # noqa: PLC0415

    from omnitensor.plugins.settings import PluginSettings
    from omnitensor.registry import validate_document

    plugin = SimpleNamespace(
        plugin_id="events",
        version="1.0.0",
        source="external",
        distribution_name="omnitensor-events",
        manifest=sample_plugin_manifest("events"),
    )
    snapshot = SimpleNamespace(
        catalog=SimpleNamespace(plugins=(plugin,)),
        workers=(),
    )

    class PersistingRuntime:
        snapshot = None

        def stored_settings(self, plugin_id):
            return PluginSettings(plugin_id, "1.0.0", 5, {"mode": "fast"})

    class ForgetfulRuntime:
        snapshot = None

    for runtime_type in (PersistingRuntime, ForgetfulRuntime):
        runtime = runtime_type()
        runtime.snapshot = snapshot
        document = json.loads(
            telemetry_observation.describe_plugins(
                runtime,
                lambda _artifact_id: None,
                clock_ms=lambda: 1_700_000_000_000,
            )
        )
        assert validate_document("plugin-inventory.schema.json", document) == []
        [entry] = document["plugins"]
        if runtime_type is PersistingRuntime:
            assert entry["settingsRevision"] == 5
            assert entry["configuration"] == {"mode": "fast"}
        else:
            assert "settingsRevision" not in entry
            assert "configuration" not in entry
        # OMNI-0567: the manifest's input contract travels with the entry.
        assert entry["inputSchema"] == plugin.manifest["plugin"]["schemas"]["input"]


def test_service_lifecycle_wrappers_resolve_owner_functions_at_call_time(monkeypatch):
    workload = SimpleNamespace(id="profile")
    calls = []
    executors = {"gpu": object()}
    # The owner supplies its lane view like the real service does. It used to
    # omit it, and `_selected_backend` carried a `getattr`/`callable` guard so
    # that this double would fall back to every executor — a branch in shipped
    # code whose only caller was this test.
    owner = SimpleNamespace(
        _executors=executors,
        _lanes=SimpleNamespace(executors_for=lambda _profile_id: executors),
        _workload_executors=lambda _workload: executors,
        jobs=SimpleNamespace(note_progress=lambda *values: calls.append(values)),
    )
    monkeypatch.setattr(
        artifact_readiness,
        "selected_backend",
        lambda actual_workload, executors: calls.append((actual_workload, executors)) or "gpu",
    )

    assert service.OmniTensorService._selected_backend(owner, workload) == "gpu"
    service.OmniTensorService._note_job_progress(owner, "job", "run", 0.5, "half")
    assert calls == [
        (workload, owner._executors),
        ("job", "run", 0.5, "half"),
    ]

    def public_profiles(*_args):
        return {"profile": "patched"}

    monkeypatch.setattr(service, "profile_statuses", public_profiles)
    monkeypatch.setattr(
        telemetry_observation,
        "runtime_snapshot",
        lambda **arguments: arguments["profile_statuses_of"],
    )
    statuses_of = object()
    snapshot_owner = SimpleNamespace(
        runtime_api=SimpleNamespace(publisher_instance="f" * 32),
        _devices=DeviceRegistry(),
        _selected_file_roots=(),
        _device_load=lambda *_args: None,
        _workloads={},
        _executors={},
        _scheduler=object(),
        control=SimpleNamespace(state=object()),
        _profile_artifact_ready=lambda _workload: (True, ""),
        _profile_permissions_missing=lambda _workload: (),
        result_summaries=object(),
        plugin_telemetry=object(),
        _input_roots=(),
        _kernel_telemetry_source=object(),
        _profile_statuses=statuses_of,
        # Profiles whose device reload kept failing: the snapshot publishes
        # them as unavailable rather than leaving them silently refused.
        _plugins=SimpleNamespace(unavailable=set()),
    )
    # The snapshot's profile set is the owner's own selector, because it must
    # add the installed plugins to whatever the catalog selector returns.
    assert service.OmniTensorService._build_runtime_snapshot(snapshot_owner) is statuses_of

    # That selector still resolves the module-level catalog function at call
    # time, so patching it keeps working.
    catalog_owner = SimpleNamespace(
        _plugin_ids=frozenset,
        _plugin_queue=SimpleNamespace(profile_stats=dict),
        # Profiles whose device reload kept failing, published as unavailable
        # rather than left silently refused.
        _plugins=SimpleNamespace(unavailable=set()),
    )
    assert service.OmniTensorService._profile_statuses(
        catalog_owner, {}, {}, object(), SimpleNamespace(profiles={}, paused=False), None, None
    ) == {"profile": "patched"}


class DiscoveryPort:
    def detect(self):
        return []

    def utilization(self, _device):
        return None


class PublisherPort:
    def publish(self, _snapshot):
        return None

    def retract(self):
        return None


class TransportPort:
    async def start(self, _handler):
        return None

    async def stop(self):
        return None


def test_runtime_and_plugin_ports_match_the_calls_made_through_them():
    assert inspect.iscoroutinefunction(RuntimeHandler.apply_command_text)
    assert inspect.iscoroutinefunction(RuntimeHandler.submit_job_text)
    assert inspect.iscoroutinefunction(RuntimeHandler.cancel_job_text)
    assert inspect.iscoroutinefunction(RuntimeHandler.job_result_text)
    assert callable(RuntimeHandler.describe_plugins_text)
    assert callable(RuntimeHandler.describe_contract_text)

    snapshot = SimpleNamespace(
        catalog=SimpleNamespace(plugins=()),
        workers=(),
    )

    class Plugins:
        def __init__(self, retained_snapshot):
            self.snapshot = retained_snapshot

        def plugin_ids(self):
            return frozenset({"events"})

        def admit(self, _workload_id, _payload):
            return None

        async def dispatch(self, _job_id, _workload_id, _payload):
            return {}

        def granted_permissions(self, _plugin_id):
            return frozenset({"files:read-selected"})

    plugins = Plugins(snapshot)
    assert isinstance(plugins, PluginIdentitySource)
    assert isinstance(plugins, PluginJobRuntime)
    assert isinstance(plugins, PluginSnapshotSource)
    assert isinstance(plugins, PluginPermissionSource)
    assert isinstance(snapshot, PluginRuntimeSnapshot)
    assert isinstance(snapshot.catalog, PluginCatalogSnapshot)


def test_host_port_composition_preserves_every_injected_boundary(tmp_path):
    discovery = DiscoveryPort()
    publisher = PublisherPort()
    transport = TransportPort()

    ports = build_host_ports(
        snapshot_path=tmp_path / "snapshot.json",
        discovery=discovery,
        publisher=publisher,
        transport=transport,
    )

    assert ports.discovery is discovery
    assert ports.publisher is publisher
    assert ports.transport is transport


def test_host_port_composition_owns_the_production_adapter_choices(tmp_path):
    discovery_paths = DiscoveryPaths(tmp_path / "dev", tmp_path / "sys")

    ports = build_host_ports(
        snapshot_path=tmp_path / "snapshot.json",
        discovery_paths=discovery_paths,
        accelerator_device_ids={"gpu": "gpu-renderD129"},
    )

    # The sysfs adapter stays the detector; the wrapper only adds the kernel
    # event source that lets an idle runtime stop polling it.
    assert isinstance(ports.discovery, EventDrivenDeviceDiscovery)
    assert isinstance(ports.discovery._discovery, SysfsDeviceDiscovery)
    assert ports.discovery._discovery._paths is discovery_paths
    assert ports.discovery._discovery._selected_ids == {"gpu": "gpu-renderD129"}
    assert isinstance(ports.publisher, FileSnapshotPublisher)
    assert ports.publisher._path == tmp_path / "snapshot.json"
    assert isinstance(ports.transport, SocketControlTransport)
    assert ports.transport.socket_path == default_socket_path()


def test_sysfs_adapter_delegates_exact_host_state(monkeypatch, tmp_path):
    paths = DiscoveryPaths(tmp_path / "dev", tmp_path / "sys")
    selected = {"tpu": "tpu-pcie-7"}
    device = Device("tpu-pcie-7", "tpu", "TPU", "pcie")
    calls = []
    monkeypatch.setattr(
        host_module,
        "detect_devices",
        lambda actual_paths, actual_selected: (
            calls.append((actual_paths, actual_selected)) or [device]
        ),
    )
    monkeypatch.setattr(
        host_module,
        "device_utilization",
        lambda actual_paths, actual_device: calls.append((actual_paths, actual_device)) or 37.5,
    )
    adapter = SysfsDeviceDiscovery(paths, selected)

    assert adapter.detect() == [device]
    assert adapter.utilization(device) == 37.5
    assert calls == [(paths, selected), (paths, device)]


def test_file_snapshot_adapter_publishes_and_retracts_atomically(tmp_path):
    target = tmp_path / "state" / "snapshot.json"
    adapter = FileSnapshotPublisher(target)

    adapter.publish({"version": 1, "label": "שלום"})
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "version": 1,
        "label": "שלום",
    }

    adapter.retract()
    assert not target.exists()


def test_environment_composition_passes_exact_options_to_the_service_factory(tmp_path):
    environment = {
        "OMNITENSOR_STATE_PATH": str(tmp_path / "state.json"),
        "OMNITENSOR_POLICY_PATH": str(tmp_path / "policy.json"),
        "OMNITENSOR_WORKLOADS": str(tmp_path / "workloads"),
        "OMNITENSOR_ARTIFACT_ROOT": str(tmp_path / "artifacts"),
        "OMNITENSOR_MODEL_BINDINGS": str(tmp_path / "bindings"),
        "OMNITENSOR_GRANTS_PATH": str(tmp_path / "grants.json"),
        "OMNITENSOR_INPUT_ROOTS": f"{tmp_path / 'audio'}:{tmp_path / 'תמונה'}",
        "OMNITENSOR_GPU_DEVICE": " gpu-renderD130 ",
    }
    calls = []

    def factory(**options):
        calls.append(options)
        return "service"

    assert build_service_from_env(factory, environment) == "service"
    options = ServiceEnvironment.read(environment).service_options()
    assert len(calls) == 1
    passed = calls[0]
    # The pool's width is policy now (OMNI-0676): nothing the environment
    # reads is handed to the service by name.
    assert set(options).intersection(passed) == set()
    assert passed["host"].publisher._path == options["snapshot_path"]
    assert passed["host"].discovery._discovery._selected_ids == {"gpu": "gpu-renderD130"}
    assert passed["input_access"].input_roots == (tmp_path / "audio", tmp_path / "תמונה")
    assert passed["input_access"].selected_file_roots == ()
    assert "plugin_slots" not in passed


def test_the_composition_root_constructs_the_adapters_the_runtime_used_to_build(tmp_path):
    """OMNI-0514: choosing a grant ledger is composition, not runtime work.

    The runtime kept `x or X()` defaults for each of these, so every caller
    that did not pass one silently got the production adapter — including
    tests, which is how a suite ends up sharing the choices it exists to
    check. The root passes them; the runtime is told.
    """
    options = ServiceEnvironment.read(
        {"OMNITENSOR_STATE_PATH": str(tmp_path / "state" / "snapshot.json")}
    ).service_options()
    calls = []

    built = build_service(lambda **given: calls.append(given), **options)

    assert built is None
    passed = calls[0]
    assert isinstance(passed["grants"], GrantLedger)
    assert isinstance(passed["job_results"], JobResultStore)
    assert isinstance(passed["plugin_telemetry"], PluginTelemetryRegistry)
    assert isinstance(passed["result_summaries"], ResultSummaryRegistry)
    assert isinstance(passed["kernel_telemetry_source"], UnixSocketAggregateSource)
    assert passed["cancellations"]._journal._path == tmp_path / "state" / "cancellations.json"
    assert passed["result_summaries"]._alert_id_factory().startswith("alert-")


def test_the_root_builds_the_catalog_and_the_resolver_the_constructor_used_to(tmp_path):
    """OMNI-0550: both need only the paths and each other.

    The constructor read `workloads_path` and `artifact_root` to build them
    for itself, so every caller got whatever a path argument implied rather
    than what the root chose.
    """
    options = ServiceEnvironment.read(
        {
            "OMNITENSOR_STATE_PATH": str(tmp_path / "state" / "snapshot.json"),
            "OMNITENSOR_WORKLOADS": str(bundled_workloads_path()),
            "OMNITENSOR_ARTIFACT_ROOT": str(tmp_path / "artifacts"),
        }
    ).service_options()
    calls = []

    build_service(lambda **given: calls.append(given), **options)

    passed = calls[0]
    assert isinstance(passed["artifacts"], ArtifactResolver)
    assert "hardware-health" in passed["workloads"]
    # Nothing named the plugin catalog yet, and a resolver that guessed one
    # would answer for artifacts no plugin has declared.
    assert passed["artifacts"]._plugins_of() == ()


def test_the_root_builds_the_policy_store_from_the_catalog_it_holds(tmp_path):
    """OMNI-0551: the store's defaults are the catalog's default policies.

    Held by the control service the root now builds around it (OMNI-0561),
    rather than passed to a constructor that builds one for itself.
    """
    options = ServiceEnvironment.read(
        {
            "OMNITENSOR_STATE_PATH": str(tmp_path / "state" / "snapshot.json"),
            "OMNITENSOR_WORKLOADS": str(bundled_workloads_path()),
            "OMNITENSOR_POLICY_PATH": str(tmp_path / "state" / "policy.json"),
        }
    ).service_options()
    calls = []

    build_service(lambda **given: calls.append(given), **options)

    passed = calls[0]
    assert isinstance(passed["control"]._store, PolicyStore)
    settings = passed["control"]._settings_store
    assert settings is passed["plugin_runtime"]._settings_store
    assert isinstance(settings, PluginSettingsStore)
    assert "hardware-health" in passed["control"].state.profiles
    assert settings._root == tmp_path / "state" / "plugin-settings"


def test_the_root_builds_the_runtime_and_the_control_service_around_each_other(tmp_path):
    """OMNI-0561: the cycle broken where a composition root may break it.

    The plugin runtime asks the control service what a workload was told to
    run, and the control service asks the plugin runtime what a workload
    declares. Neither can be built first — but a root may close over a local
    it assigns further down, because every one of those closures is called
    when a worker is built rather than while one is.
    """
    options = ServiceEnvironment.read(
        {
            "OMNITENSOR_STATE_PATH": str(tmp_path / "state" / "snapshot.json"),
            "OMNITENSOR_WORKLOADS": str(bundled_workloads_path()),
        }
    ).service_options()
    calls = []

    build_service(lambda **given: calls.append(given), **options)

    passed = calls[0]
    runtime = passed["plugin_runtime"]
    control = passed["control"]
    assert control._profile_models == runtime.declared_artifacts
    assert control._profile_configuration == runtime.configuration_spec
    assert control._gpu_device_ids == passed["devices"].gpu_ids
    # And the runtime's closures resolve against the control service that did
    # not exist when they were written.
    assert runtime._profile_model_choice("hardware-health") is None
    assert runtime._accelerator_devices() == {}
    # Nothing has told either of them what listens yet: that is the service's
    # to do, and it is the only part that has to wait for one.
    assert control._on_applied is None
    assert control._on_configuration_applied is None


def test_a_service_given_a_catalog_and_a_resolver_builds_neither(fake_nodes, tmp_path):
    resolver = ArtifactResolver(None, None, workloads_of=dict)
    workloads = {}

    built = build_service(
        snapshot_path=tmp_path / "state/snapshot.json",
        policy_path=tmp_path / "state/policy.json",
        workloads_path=tmp_path / "unread",
        discovery_paths=fake_nodes,
        workloads=workloads,
        artifacts=resolver,
    )

    assert built._artifacts is resolver
    assert built._workloads is workloads
    # And the runtime that owns the plugins named them to the resolver it was
    # handed, rather than the resolver having to know where they live.
    assert resolver._plugins_of() == built._plugin_runtime.snapshot.catalog.plugins


def test_omni_0552_preserves_explicit_falsey_host_ports(tmp_path):
    class EmptyPort:
        def __bool__(self):
            return False

    supplied = EmptyPort()
    options = ServiceEnvironment.read({"OMNITENSOR_STATE_PATH": str(tmp_path / "snapshot.json")})
    host = build_service(
        dict,
        **options.service_options(),
        discovery=supplied,
        publisher=supplied,
        transport=supplied,
    )["host"]
    assert host.discovery is supplied
    assert host.publisher is supplied
    assert host.transport is supplied


def test_omni_0552_overrides_reach_the_adapters_that_use_them(tmp_path):
    options = ServiceEnvironment.read({"OMNITENSOR_STATE_PATH": str(tmp_path / "state.json")})
    grants = GrantLedger(tmp_path / "grants.json")
    devices = DeviceRegistry()
    settings = PluginSettingsStore(tmp_path / "settings")
    dispatcher = object()
    built = build_service(
        dict,
        **options.service_options(),
        grants=grants,
        devices=devices,
        plugin_settings=settings,
        job_dispatcher=dispatcher,
    )
    assert built["build_dispatcher"]() is dispatcher
    assert built["plugin_runtime"]._grant_source is grants
    assert built["plugin_runtime"]._settings_store is settings
    assert built["control"]._gpu_device_ids == devices.gpu_ids


def test_an_adapter_a_caller_supplies_wins_over_the_root_default(tmp_path):
    """A substitution must not be quietly overwritten by the production one."""
    options = ServiceEnvironment.read(
        {"OMNITENSOR_STATE_PATH": str(tmp_path / "snapshot.json")}
    ).service_options()
    calls = []
    substitute = JobResultStore()

    build_service(
        lambda **given: calls.append(given),
        job_results=substitute,
        **options,
    )

    assert calls[0]["job_results"] is substitute


def test_input_root_environment_deduplicates_and_refuses_unpublishable_sets(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    repeated = os.pathsep.join((str(first), str(second), str(first)))

    assert _env_input_roots({"OMNITENSOR_INPUT_ROOTS": repeated}) == (first, second)

    excessive = os.pathsep.join(str(tmp_path / f"root-{index}") for index in range(9))
    with pytest.raises(ValueError, match="at most 8"):
        ServiceEnvironment.read({"OMNITENSOR_INPUT_ROOTS": excessive})


def test_environment_composition_uses_the_public_service_by_default(tmp_path):
    environment = {
        "OMNITENSOR_STATE_PATH": str(tmp_path / "state.json"),
        "OMNITENSOR_POLICY_PATH": str(tmp_path / "policy.json"),
        "OMNITENSOR_WORKLOADS": str(tmp_path / "workloads"),
        "OMNITENSOR_ARTIFACT_ROOT": str(tmp_path / "artifacts"),
        "OMNITENSOR_MODEL_BINDINGS": str(tmp_path / "bindings"),
        "OMNITENSOR_GRANTS_PATH": str(tmp_path / "grants.json"),
    }

    built = build_service_from_env(environ=environment)

    assert isinstance(built, service.OmniTensorService)


def test_environment_helpers_honour_defaults_and_all_device_bindings(monkeypatch, tmp_path):
    fallback = str(tmp_path / "fallback")
    explicit = str(tmp_path / "explicit")
    assert _env_path("PATH_SETTING", fallback, {}) == tmp_path / "fallback"
    assert _env_path("PATH_SETTING", fallback, {"PATH_SETTING": explicit}) == (
        tmp_path / "explicit"
    )
    monkeypatch.setenv("PATH_SETTING", explicit)
    assert _env_path("PATH_SETTING", fallback) == tmp_path / "explicit"
    assert _env_paths("ROOTS", {}) == ()

    values = {
        "OMNITENSOR_GPU_DEVICE": " gpu-renderD7 ",
        "OMNITENSOR_NPU_DEVICE": "npu-accel2",
        "OMNITENSOR_TPU_DEVICE": "tpu-pcie-9",
    }
    assert _env_accelerator_device_ids(values) == {
        "gpu": "gpu-renderD7",
        "npu": "npu-accel2",
        "tpu": "tpu-pcie-9",
    }
    assert _env_accelerator_device_ids({"OMNITENSOR_GPU_DEVICE": "   "}) == {}
    monkeypatch.setenv("OMNITENSOR_GPU_DEVICE", "gpu-renderD8")
    monkeypatch.delenv("OMNITENSOR_NPU_DEVICE", raising=False)
    monkeypatch.delenv("OMNITENSOR_TPU_DEVICE", raising=False)
    assert _env_accelerator_device_ids() == {"gpu": "gpu-renderD8"}


def test_executor_factory_binds_each_backend_and_presence_exactly():
    tpu = _build_executor("tpu", True)
    npu = _build_executor("npu", False)
    gpu = _build_executor("gpu", True)

    assert tpu.availability().reason == "TPU execution is disabled"
    assert isinstance(npu, NpuExecutor)
    assert npu._device_present is False
    assert isinstance(gpu, CompositeGpuExecutor)
    assert [type(executor) for executor in gpu._executors] == [
        VulkanGpuExecutor,
        GpuExecutor,
    ]
    assert all(executor._device_present is True for executor in gpu._executors)


def test_gpu_alias_owns_exactly_one_executor_per_device(monkeypatch):
    from omnitensor import execution

    created = []
    closed = []

    def make(backend, present, device=None):
        token = object()
        created.append(token)
        return SimpleNamespace(close=lambda: closed.append(token))

    monkeypatch.setattr(execution, "_build_executor", make)
    gpu = Device("gpu-renderD128", "gpu", "test GPU", "dri")
    pool = build_executors([gpu])
    assert pool["gpu"] is pool.device_executors[gpu.id]
    execution.close_executors(pool)
    assert len(created) == len(execution.BACKENDS)
    assert set(closed) == set(created)
    assert len(closed) == len(created)


def test_failed_gpu_rebuild_releases_only_new_adapters(monkeypatch):
    from omnitensor import execution

    closed = []
    first = Device("gpu-renderD128", "gpu", "first", "dri")
    second = Device("gpu-renderD129", "gpu", "second", "dri")
    failing = Device("gpu-renderD130", "gpu", "third", "dri")

    def make(backend, present, device=None):
        if device == failing:
            raise OSError("device vanished")
        name = device.id if device else backend
        return SimpleNamespace(close=lambda: closed.append(name))

    monkeypatch.setattr(execution, "_build_executor", make)
    prior = build_executors([first])
    with pytest.raises(OSError, match="device vanished"):
        build_executors(
            [first, second, failing], previous_devices=[first], previous_executors=prior
        )
    assert closed == [second.id]
    execution.close_executors(prior)
    assert sorted(closed) == sorted([first.id, second.id, "npu", "tpu"])


def test_executor_composition_reuses_only_complete_unchanged_history():
    old = Device("tpu-old", "tpu", "old", "pcie")
    first = build_executors([old])

    same = build_executors([old], previous_devices=[old], previous_executors=first)
    assert all(same[backend] is first[backend] for backend in ("tpu", "npu", "gpu"))

    incomplete_devices = build_executors([old], previous_executors=first)
    incomplete_executors = build_executors([old], previous_devices=[old])
    assert all(
        incomplete_devices[backend] is not first[backend] for backend in ("tpu", "npu", "gpu")
    )
    assert all(
        incomplete_executors[backend] is not first[backend] for backend in ("tpu", "npu", "gpu")
    )

    replacement = Device("tpu-new", "tpu", "new", "usb")
    changed = build_executors([replacement], previous_devices=[old], previous_executors=same)
    assert changed["tpu"] is not same["tpu"]
    assert changed["npu"] is same["npu"]
    assert changed["gpu"] is same["gpu"]
    assert not changed["tpu"].availability().available


def test_a_rebuild_closes_the_executors_it_replaced_and_keeps_the_reused_ones():
    old = Device("tpu-old", "tpu", "old", "pcie")
    first = build_executors([old])
    closed = []
    for backend in ("tpu", "npu", "gpu"):
        executor = first[backend]
        executor.close = lambda executor=executor: closed.append(executor)

    replacement = Device("tpu-new", "tpu", "new", "usb")
    build_executors([replacement], previous_devices=[old], previous_executors=first)

    # Only the TPU adapter was replaced; closing a reused one would tear down
    # the runtime state a running service is still serving from.
    assert closed == [first["tpu"]]


def test_a_backend_that_fails_to_close_does_not_break_the_rebuild(caplog):
    old = Device("tpu-old", "tpu", "old", "pcie")
    first = build_executors([old])

    def explode():
        raise RuntimeError("driver is unhappy")

    first["tpu"].close = explode

    replacement = Device("tpu-new", "tpu", "new", "usb")
    with caplog.at_level(logging.ERROR):
        rebuilt = build_executors([replacement], previous_devices=[old], previous_executors=first)

    assert rebuilt["tpu"] is not first["tpu"]
    assert "Could not close" in caplog.text


def test_executor_composition_keeps_one_gpu_lane_per_stable_device_identity():
    first_gpu = Device(
        "gpu-renderD128",
        "gpu",
        "GPU A",
        "dri",
        vendor="0x1002",
        hardware_id="0x73ff",
    )
    second_gpu = Device(
        "gpu-renderD129",
        "gpu",
        "GPU B",
        "dri",
        vendor="0x8086",
        hardware_id="0x46a6",
    )

    executors = build_executors([first_gpu, second_gpu])

    assert executors["gpu"] is executors.device_executors["gpu-renderD128"]
    assert (
        executors.for_device("gpu-renderD129")["gpu"]
        is (executors.device_executors["gpu-renderD129"])
    )
    assert executors.lane_key("gpu", "gpu-renderD129") == "gpu-renderD129"
    assert executors.lane_key("tpu", "gpu-renderD129") == "tpu"
    assert executors.device_id("gpu", "gpu-renderD129") == "gpu-renderD129"
    assert executors.device_id("tpu", None) is None
    assert (
        executors.executor_for_device("gpu", "gpu-renderD129")
        is (executors.device_executors["gpu-renderD129"])
    )
    assert executors.executor_for_device("gpu", "gpu-renderD999") is None
    assert executors.executor_for_device("tpu", "tpu-absent") is None
    assert tuple(executors.scheduler_executors()) == (
        "tpu",
        "npu",
        "gpu-renderD128",
        "gpu-renderD129",
    )
    assert (
        executors.device_executors["gpu-renderD128"]._executors[0]._requested_device.vendor_id
        == 0x1002
    )
    missing = executors.for_device("gpu-renderD999")["gpu"].availability()
    assert (missing.available, missing.code, missing.reason) == (
        False,
        "device-absent",
        "Selected GPU gpu-renderD999 is unavailable",
    )
    with pytest.raises(RuntimeError, match="gpu-renderD999"):
        executors.for_device("gpu-renderD999")["gpu"].run("model", [])

    reused = build_executors(
        [first_gpu, second_gpu],
        previous_devices=[first_gpu, second_gpu],
        previous_executors=executors,
    )
    assert reused.device_executors == executors.device_executors


def test_executor_composition_matches_non_gpu_devices_by_stable_identity():
    tpu = Device("tpu-pcie-0", "tpu", "Coral", "pcie")
    npu = Device("npu-accel0", "npu", "Intel NPU", "accel")
    executors = build_executors([tpu, npu])

    assert executors.executor_for_device("tpu", tpu.id) is executors["tpu"]
    assert executors.executor_for_device("npu", npu.id) is executors["npu"]
    assert executors.executor_for_device("tpu", npu.id) is None
    assert executors.executor_for_device("npu", tpu.id) is None


def test_an_unmatchable_render_identity_is_fail_closed():
    gpu = Device("gpu-renderD128", "gpu", "GPU", "dri")

    executors = build_executors([gpu])
    request = executors.device_executors[gpu.id]._executors[0]._requested_device

    assert (request.vendor_id, request.device_id, request.occurrence) == (-1, -1, 0)


@given(
    roots=st.lists(
        st.from_regex(r"[A-Za-z0-9_-]{1,24}", fullmatch=True),
        min_size=0,
        max_size=12,
    )
)
def test_input_root_environment_round_trips_each_non_empty_segment(roots):
    raw = ":".join(roots)

    assert _env_paths("ROOTS", {"ROOTS": raw}) == tuple(Path(root) for root in roots)
    expected = tuple(dict.fromkeys(Path(root) for root in roots))
    environment = {"OMNITENSOR_INPUT_ROOTS": raw}
    if len(expected) > 8:
        with pytest.raises(ValueError, match="at most 8"):
            _env_input_roots(environment)
    else:
        assert _env_input_roots(environment) == expected


def test_service_module_is_only_the_compatibility_surface_for_host_implementations():
    source = inspect.getsource(service)

    assert "import msgpack" not in source
    assert "detect_devices" not in source
    assert "write_snapshot" not in source
    assert "class SocketControlTransport" not in source
    assert "class SysfsDeviceDiscovery" not in source
    assert "def build_service_from_env" not in source


def test_building_a_snapshot_reads_the_scheduler_without_mutating_it():
    """OMNI-0410: `tick()` mutates, so it cannot live inside a `build`.

    Snapshot building runs on a worker thread, and `tick()` resets the busy
    time a running job is still adding to. It belongs on the event loop,
    before the build, and the build must only read.
    """
    source = inspect.getsource(telemetry_observation.runtime_snapshot)
    body = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("#"))

    assert "tick()" not in body
    assert "scheduler.stats()" in body


def test_a_scheduler_observation_ticks_once_on_the_loop_and_then_only_reads():
    """The off-loop reader gets frozen figures, not the live mappings."""
    live_profiles = {"alpha": {"queued": 1, "running": 0}}
    live_degraded = {"gpu": "ZeroDivisionError"}
    calls = []
    scheduler = SimpleNamespace(
        tick=lambda: calls.append("tick"),
        stats=lambda: {"queueDepth": 1, "runningProfiles": 0, "loads": {}},
        profile_stats=lambda: dict(live_profiles),
        degraded_backends=lambda: dict(live_degraded),
    )

    view = SchedulerObservation.of(scheduler)
    live_profiles.clear()
    live_degraded.clear()

    assert calls == ["tick"]
    assert view.profile_stats() == {"alpha": {"queued": 1, "running": 0}}
    assert view.degraded_backends() == {"gpu": "ZeroDivisionError"}
    assert view.stats()["queueDepth"] == 1
    assert not hasattr(view, "tick")


def test_an_artifact_source_missing_resolve_fails_at_wiring_time():
    """OMNI-0438: it used to surface as internal-error at the first dispatch."""
    with pytest.raises(TypeError, match="ArtifactSource"):
        InferenceJobDispatcher({}, None, {}, object())

    # And the adapter the service always wires does satisfy the contract.
    assert isinstance(
        dispatch_routing.CachedArtifactSource(lambda *_arguments: None), dispatch.ArtifactSource
    )


def test_the_root_wires_plugin_progress_to_the_job_service(tmp_path):
    """OMNI-0584: it did not, and nothing said so for as long as that lasted.

    `service.py` builds a runtime with a progress sink, but only on the path
    where nobody injected one — which is tests. Production goes through this
    root, which built a runtime with no sink at all, so every report a plugin
    made was thrown away: a 220-page document ran for twelve minutes while the
    person watching was told "Job accepted and queued" at 0% throughout.
    """
    options = ServiceEnvironment.read(
        {"OMNITENSOR_STATE_PATH": str(tmp_path / "state" / "snapshot.json")}
    ).service_options()
    noted = []
    given = {}

    class Jobs:
        def note_progress(self, job_id, stage, fraction, detail):
            noted.append((job_id, stage, fraction, detail))

    class Service:
        def __init__(self, **passed):
            given.update(passed)
            self.jobs = Jobs()

    built = build_service(Service, **options)

    # The wiring is the root's own, so the constructor never sees it.
    assert "plugin_progress_binding" not in given
    sink = given["plugin_runtime"]._progress_sink
    assert sink is not None, "the production runtime cannot report progress at all"

    sink(PluginProgress("job-1", "pages", 0.75, "page 165 of 220", 1_700_000_000_000))

    assert noted == [("job-1", "pages", 0.75, "page 165 of 220")]
    assert isinstance(built.jobs, Jobs)
