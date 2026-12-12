"""Production composition root for the public OmniTensor service entry point."""

from __future__ import annotations

import os
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, TypeVar

from . import dispatch_routing, paths
from .artifact_readiness import ArtifactResolver, plugin_accelerator_devices
from .client_contract import SNAPSHOT_ENVIRONMENT
from .control import ControlService
from .device_registry import DeviceRegistry
from .host import build_host_ports
from .plugin_admission import DEFAULT_MAX_CONCURRENT, MAX_CONCURRENT_LIMIT
from .plugins.artifact_installation import ArtifactInstaller
from .plugins.cancellation import JobCancellationRegistry
from .plugins.grants import GrantLedger
from .plugins.job_results import JobResultStore
from .plugins.kernel_telemetry import UnixSocketAggregateSource
from .plugins.loading import InstalledPluginRuntime
from .plugins.settings import PluginSettingsStore
from .plugins.summaries import ResultSummaryRegistry
from .plugins.telemetry import PluginTelemetryRegistry
from .ports import InputAccess, PluginIdentitySource
from .registry import bundled_workloads_path, load_workload_catalog
from .snapshot import MAX_PUBLISHED_INPUT_ROOTS
from .state import PolicyStore

DEFAULT_STATE_PATH = paths.SNAPSHOT_PATH
DEFAULT_POLICY_PATH = paths.POLICY_PATH
DEFAULT_WORKLOADS_PATH = paths.WORKLOADS_ROOT
DEFAULT_MODEL_BINDINGS_PATH = paths.MODEL_BINDINGS_ROOT
DEFAULT_ARTIFACT_ROOT = paths.ARTIFACT_ROOT
DEFAULT_GRANTS_PATH = paths.GRANTS_PATH


def _env_path(
    name: str,
    fallback: str,
    environ: Mapping[str, str] | None = None,
) -> Path:
    source = os.environ if environ is None else environ
    return Path(source.get(name, fallback)).expanduser()


def _env_paths(
    name: str,
    environ: Mapping[str, str] | None = None,
) -> tuple[Path, ...]:
    """Read colon-separated roots a caller may reference inputs from."""
    source = os.environ if environ is None else environ
    raw = source.get(name, "")
    return tuple(Path(part).expanduser() for part in raw.split(os.pathsep) if part)


def _env_input_roots(environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    return _env_published_roots("OMNITENSOR_INPUT_ROOTS", environ)


def _env_selected_file_roots(environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """Where this unit can read a file a person selected.

    Configured rather than detected: `PrivateTmp=true` and
    `ProtectHome=read-only` are how the unit is run, and a service cannot
    enumerate what its own sandbox will let it open. Unset means it reads no
    selected file at all, which is what a client is then told.
    """
    return _env_published_roots("OMNITENSOR_SELECTED_FILE_ROOTS", environ)


def _env_published_roots(
    name: str,
    environ: Mapping[str, str] | None = None,
) -> tuple[Path, ...]:
    roots = tuple(dict.fromkeys(_env_paths(name, environ)))
    if len(roots) > MAX_PUBLISHED_INPUT_ROOTS:
        # A root the snapshot cannot name is one no client can use, so this is
        # a configuration error said at startup rather than half-honoured.
        raise ValueError(
            f"{name} contains {len(roots)} unique roots; "
            f"at most {MAX_PUBLISHED_INPUT_ROOTS} are supported"
        )
    return roots


def _env_accelerator_device_ids(
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    source = os.environ if environ is None else environ
    names = {
        "gpu": "OMNITENSOR_GPU_DEVICE",
        "npu": "OMNITENSOR_NPU_DEVICE",
        "tpu": "OMNITENSOR_TPU_DEVICE",
    }
    return {
        backend: value for backend, name in names.items() if (value := source.get(name, "").strip())
    }


def _env_plugin_slots(environ: Mapping[str, str] | None = None) -> int:
    """How many plugin jobs may run at once, from the environment.

    An unset or unreadable value is the default rather than a startup failure:
    the pool is a tuning knob, and refusing to start over a typo in it would
    take the whole runtime down for a number that has a sane answer.
    """
    source = os.environ if environ is None else environ
    raw = source.get("OMNITENSOR_PLUGIN_SLOTS", "").strip()
    if not raw.isdigit():
        return DEFAULT_MAX_CONCURRENT
    return max(1, min(MAX_CONCURRENT_LIMIT, int(raw)))


@dataclass(frozen=True)
class ServiceEnvironment:
    """Validated path/device values at the process environment boundary."""

    snapshot_path: Path
    policy_path: Path
    workloads_path: Path
    artifact_root: Path
    model_bindings_path: Path
    grants_path: Path
    input_roots: tuple[Path, ...]
    selected_file_roots: tuple[Path, ...]
    accelerator_device_ids: dict[str, str]
    plugin_slots: int

    @classmethod
    def read(cls, environ: Mapping[str, str] | None = None) -> ServiceEnvironment:
        return cls(
            snapshot_path=_env_path(SNAPSHOT_ENVIRONMENT, DEFAULT_STATE_PATH, environ),
            policy_path=_env_path("OMNITENSOR_POLICY_PATH", DEFAULT_POLICY_PATH, environ),
            workloads_path=_env_path("OMNITENSOR_WORKLOADS", DEFAULT_WORKLOADS_PATH, environ),
            artifact_root=_env_path("OMNITENSOR_ARTIFACT_ROOT", DEFAULT_ARTIFACT_ROOT, environ),
            model_bindings_path=_env_path(
                "OMNITENSOR_MODEL_BINDINGS", DEFAULT_MODEL_BINDINGS_PATH, environ
            ),
            grants_path=_env_path("OMNITENSOR_GRANTS_PATH", DEFAULT_GRANTS_PATH, environ),
            input_roots=_env_input_roots(environ),
            selected_file_roots=_env_selected_file_roots(environ),
            accelerator_device_ids=_env_accelerator_device_ids(environ),
            plugin_slots=_env_plugin_slots(environ),
        )

    def service_options(self) -> dict[str, Any]:
        return {
            "snapshot_path": self.snapshot_path,
            "policy_path": self.policy_path,
            "workloads_path": self.workloads_path,
            "artifact_root": self.artifact_root,
            "model_bindings_path": self.model_bindings_path,
            "grants_path": self.grants_path,
            "input_roots": self.input_roots,
            "selected_file_roots": self.selected_file_roots,
            "accelerator_device_ids": self.accelerator_device_ids,
            "plugin_slots": self.plugin_slots,
        }


def _alert_id() -> str:
    return f"alert-{secrets.token_hex(16)}"


T = TypeVar("T")


def _provided(options: dict[str, Any], name: str, create: Callable[[], T]) -> T:
    """Choose one owner before building any adapter that depends on it."""
    value = options.pop(name, None)
    return create() if value is None else value


def _plugin_adapters(options, *, workloads, artifacts, grants, devices, state_root, progress):
    settings = _provided(
        options, "plugin_settings", lambda: PluginSettingsStore(state_root / "plugin-settings")
    )

    def accelerator_devices(profile_id=None):
        selected = None if profile_id is None else control.state.device_choices.get(profile_id)
        return plugin_accelerator_devices(devices.devices, selected)

    runtime = _provided(
        options,
        "plugin_runtime",
        lambda: InstalledPluginRuntime(
            bundled_workloads_path(),
            grant_source=grants,
            selected_files_root=state_root / "plugin-inputs",
            worker_state_root=state_root / "plugin-state",
            resolve_artifact=artifacts.resolve_plugin,
            accelerator_devices=accelerator_devices,
            profile_accelerator_devices=accelerator_devices,
            profile_model_choice=lambda profile_id: control.state.model_choices.get(profile_id),
            settings_store=settings,
            progress_sink=progress,
        ),
    )
    artifacts.reads_plugins_from(lambda: runtime.snapshot.catalog.plugins)

    def profile_exists(profile_id):
        return profile_id in workloads or (
            isinstance(runtime, PluginIdentitySource) and profile_id in runtime.plugin_ids()
        )

    policy_path = options.pop("policy_path")
    storage = options.pop("policy_storage", None)

    def make_control():
        store = (
            storage
            if storage is not None
            else PolicyStore(
                policy_path, {key: workload.default_policy() for key, workload in workloads.items()}
            )
        )
        return ControlService(
            store,
            profile_exists=profile_exists,
            gpu_device_ids=devices.gpu_ids,
            profile_models=getattr(runtime, "declared_artifacts", None),
            profile_configuration=getattr(runtime, "configuration_spec", None),
            settings_store=settings,
        )

    control = _provided(options, "control", make_control)
    return runtime, control


def _storage_adapters(options):
    workloads_path = options.pop("workloads_path")
    bindings = options.pop("model_bindings_path", None)
    workloads = _provided(
        options,
        "workloads",
        lambda: load_workload_catalog(workloads_path, model_bindings_root=bindings),
    )
    root = options.pop("artifact_root", None)
    artifacts = _provided(
        options,
        "artifacts",
        lambda: ArtifactResolver(
            root,
            ArtifactInstaller(root) if root is not None else None,
            workloads_of=lambda: workloads,
        ),
    )
    grants_path = options.pop("grants_path", DEFAULT_GRANTS_PATH)
    grants = _provided(options, "grants", lambda: GrantLedger(grants_path))
    return workloads, artifacts, grants


def _dispatcher_factory(dispatcher):
    if dispatcher is None:
        return dispatch_routing.default_dispatcher
    return lambda *_args, **_kwargs: dispatcher


def build_service(
    service_factory: Callable[..., object] | None = None,
    **options: Any,
):
    """Wire storage, host and plugin adapters around the caller's selected owners."""
    if service_factory is None:
        service_factory = import_module(".service", __package__).OmniTensorService
    snapshot = Path(options.pop("snapshot_path"))
    host = build_host_ports(
        snapshot_path=snapshot,
        discovery_paths=options.pop("discovery_paths", None),
        accelerator_device_ids=options.pop("accelerator_device_ids", None),
        discovery=options.pop("discovery", None),
        publisher=options.pop("publisher", None),
        transport=options.pop("transport", None),
    )
    from .file_events import StorageFileEvents  # noqa: PLC0415

    storage_changes = _provided(
        options,
        "storage_changes",
        lambda: StorageFileEvents(
            options.get("grants_path", DEFAULT_GRANTS_PATH), options.get("artifact_root")
        ),
    )
    workloads, artifacts, grants = _storage_adapters(options)
    devices = _provided(options, "devices", DeviceRegistry)
    jobs = None

    def report_progress(progress):
        if jobs is not None:
            jobs.note_progress(progress.job_id, progress.stage, progress.fraction, progress.detail)

    runtime, control = _plugin_adapters(
        options,
        workloads=workloads,
        artifacts=artifacts,
        grants=grants,
        devices=devices,
        state_root=snapshot.parent,
        progress=report_progress,
    )
    journal = _provided(
        options, "cancellation_journal_path", lambda: snapshot.parent / "cancellations.json"
    )
    service = service_factory(
        host=host,
        input_access=InputAccess(
            tuple(options.pop("input_roots", ())), tuple(options.pop("selected_file_roots", ()))
        ),
        workloads=workloads,
        artifacts=artifacts,
        grants=grants,
        devices=devices,
        plugin_runtime=runtime,
        control=control,
        build_dispatcher=_dispatcher_factory(options.pop("job_dispatcher", None)),
        cancellations=JobCancellationRegistry(journal),
        storage_changes=storage_changes,
        job_results=_provided(options, "job_results", JobResultStore),
        plugin_telemetry=_provided(options, "plugin_telemetry", PluginTelemetryRegistry),
        result_summaries=_provided(
            options, "result_summaries", lambda: ResultSummaryRegistry(alert_id_factory=_alert_id)
        ),
        kernel_telemetry_source=_provided(
            options, "kernel_telemetry_source", UnixSocketAggregateSource
        ),
        **options,
    )
    jobs = getattr(service, "jobs", None)
    return service


def build_service_from_env(
    service_factory: Callable[..., object] | None = None,
    environ: Mapping[str, str] | None = None,
):
    """Build the production service while allowing a factory-boundary test."""
    return build_service(service_factory, **ServiceEnvironment.read(environ).service_options())
