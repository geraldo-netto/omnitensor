"""OmniTensor service wiring: discovery, scheduling, publishing, control.

Entry point ``omnitensor`` runs an asyncio loop that
- rediscovers accelerators when the kernel reports a device change, falling
  back to polling every ``DISCOVERY_INTERVAL_S`` where no event source exists,
- publishes changed snapshots atomically and waits for notifications when idle,
- serves the control socket (framed msgpack over a unix-domain socket,
  default ``$XDG_RUNTIME_DIR/omnitensor/control.sock``) and answers
  ``apply-command``, ``submit-job``, and ``cancel-job`` through a versioned
  facade.

:class:`OmniTensorService` depends on the ports in :mod:`omnitensor.ports`;
the filesystem, sysfs, and socket adapters live in dedicated host modules and
are supplied through an explicit port bundle or constructor injection.

Configuration comes from environment variables:
``OMNITENSOR_CONTROL_SOCKET`` (control socket path override),
``OMNITENSOR_STATE_PATH`` (snapshot the applet reads),
``OMNITENSOR_POLICY_PATH`` (persisted policy + revision),
``OMNITENSOR_WORKLOADS`` (manifest directory),
``OMNITENSOR_MODEL_BINDINGS`` (restricted local model overrides),
``OMNITENSOR_ARTIFACT_ROOT`` (verified model artifact store).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable, Mapping

from . import artifact_readiness as artifacts
from . import dispatch_routing as routing
from . import telemetry_observation as observation
from .artifact_readiness import ArtifactResolver
from .callers import CallerIdentityResolver
from .composition import (
    DEFAULT_ARTIFACT_ROOT as DEFAULT_ARTIFACT_ROOT,
)
from .composition import (
    DEFAULT_MODEL_BINDINGS_PATH as DEFAULT_MODEL_BINDINGS_PATH,
)
from .composition import (
    DEFAULT_POLICY_PATH as DEFAULT_POLICY_PATH,
)
from .composition import (
    DEFAULT_STATE_PATH as DEFAULT_STATE_PATH,
)
from .composition import (
    DEFAULT_WORKLOADS_PATH as DEFAULT_WORKLOADS_PATH,
)
from .composition import (
    build_service_from_env as build_service_from_env,
)
from .contract import (
    RUNTIME_METHODS as RUNTIME_METHODS,
)
from .control import ControlService
from .device_lanes import DeviceLanes
from .device_registry import DeviceRegistry
from .execution import build_executors as build_executors
from .execution import close_executors
from .gpu_choice import gpu_for
from .host import FileSnapshotPublisher as FileSnapshotPublisher
from .host import HostPorts
from .host import SysfsDeviceDiscovery as SysfsDeviceDiscovery
from .host_pressure import read_pressure
from .job_ports import JobAdmission, JobDispatcher
from .jobs import (
    JobSubmissionService,
    PredicateJobAuthorizer,
)
from .kernel_telemetry import KernelAggregateSource
from .plugin_admission import DEFAULT_MAX_CONCURRENT, PluginAdmissionQueue
from .plugin_lifecycle import DEVICE_RELOAD_RETRY_ATTEMPTS as _DEVICE_RELOAD_RETRY_ATTEMPTS
from .plugin_lifecycle import DEVICE_RELOAD_RETRY_DELAY_S as _DEVICE_RELOAD_RETRY_DELAY_S
from .plugin_lifecycle import PluginLifecycle
from .plugins.artifacts import ArtifactReference, ArtifactResolution
from .plugins.cancellation import JobCancellationRegistry
from .plugins.grants import GrantLedger
from .plugins.job_results import JobResultStore
from .plugins.offloop import run_off_loop
from .plugins.orchestration import (
    RunnerBackedDispatcher,
    RunnerSet,
    with_recovery,
)
from .plugins.summaries import ResultSummaryRegistry
from .plugins.telemetry import PluginTelemetryRegistry
from .ports import (
    AcceleratorReloadableRuntime,
    AcceleratorUsers,
    CalibrationControl,
    DeviceChangeSource,
    InputAccess,
    PluginIdentitySource,
    PluginRuntime,
    StorageChanges,
    WorkerChangeSource,
)
from .profile_selection import (
    ARTIFACT_UNAVAILABLE as ARTIFACT_UNAVAILABLE,
)
from .profile_selection import (
    CONSENT_MISSING as CONSENT_MISSING,
)
from .profile_selection import (
    MAX_PUBLISHED_PROFILES as MAX_PUBLISHED_PROFILES,
)
from .profile_selection import (
    NO_MODEL as NO_MODEL,
)
from .profile_selection import (
    PAUSED_BY_POLICY as PAUSED_BY_POLICY,
)
from .profile_selection import (
    PROFILE_DISABLED as PROFILE_DISABLED,
)
from .profile_selection import (
    SERVING as SERVING,
)
from .profile_selection import (
    ReasonCodes as ReasonCodes,
)
from .profile_selection import (
    plugin_profile_statuses as plugin_profile_statuses,
)
from .profile_selection import (
    profile_statuses as profile_statuses,
)
from .publish_loop import IDLE_PUBLISH_INTERVAL_S as _IDLE_PUBLISH_INTERVAL_S
from .publish_loop import SnapshotPublishLoop
from .readiness import notify_ready, notify_stopping
from .registry import Workload
from .runtime_api import RuntimeAPI as RuntimeAPI
from .scheduler import Scheduler
from .scheduler_observation import SchedulerObservation
from .telemetry_observation import TelemetryJobObserver as TelemetryJobObserver

LOGGER = logging.getLogger(__name__)

PUBLISH_INTERVAL_S = 2.0
# Only the fallback: a host whose discovery port can be woken by the kernel
# never reaches this timer, and one that cannot says so in the log with the
# wakeups it is spending.
DISCOVERY_INTERVAL_S = 10.0
# A runtime with nothing to report has nothing to gain from a fast tick: each
# one rereads sysfs, reloads grants, rebuilds the document and revalidates it
# against the schema — about 6 ms of CPU to conclude that nothing happened.
# State changes wake the loop through ``request_publish``, so backing an idle
# machine off this far costs no responsiveness.
IDLE_PUBLISH_INTERVAL_S = _IDLE_PUBLISH_INTERVAL_S
GRANT_REFRESH_INTERVAL_S = 0.25
# Artifact readiness re-reads and re-digests every declared artifact, which is
# 0.25 ms for a small model and 25 ms at the 64 MiB ceiling — affordable
# occasionally, not twice a second beside the snapshot. Thirty seconds is short
# enough that installing an artifact shows up while someone is still looking
# for it.
PLUGIN_READINESS_INTERVAL_S = 30.0
DEVICE_RELOAD_RETRY_ATTEMPTS = _DEVICE_RELOAD_RETRY_ATTEMPTS
DEVICE_RELOAD_RETRY_DELAY_S = _DEVICE_RELOAD_RETRY_DELAY_S


class OmniTensorService:
    def __init__(
        self,
        *,
        host: HostPorts,
        workloads: Mapping[str, Workload],
        artifacts: ArtifactResolver,
        devices: DeviceRegistry,
        control: ControlService,
        plugin_runtime: PluginRuntime,
        grants: GrantLedger,
        result_summaries: ResultSummaryRegistry,
        job_results: JobResultStore,
        cancellations: JobCancellationRegistry,
        plugin_telemetry: PluginTelemetryRegistry,
        kernel_telemetry_source: KernelAggregateSource,
        build_dispatcher: Callable[..., JobDispatcher],
        input_access: InputAccess,
        storage_changes: StorageChanges | None = None,
        calibrations: CalibrationControl | None = None,
        publish_interval_s: float = PUBLISH_INTERVAL_S,
        discovery_interval_s: float = DISCOVERY_INTERVAL_S,
    ):
        self._storage_changes = storage_changes
        # Model calibration (OMNI-0706), or None on a runtime that cannot run
        # it: the methods then answer "unavailable" and the snapshot omits it.
        self._calibrations = calibrations
        if calibrations is not None:
            calibrations.bind_changes(lambda: self.request_publish())
        self._callers = CallerIdentityResolver()
        self._discovery = host.discovery
        self._publisher_port = host.publisher
        self._transport = host.transport
        self._input_roots = input_access.input_roots
        self._selected_file_roots = input_access.selected_file_roots
        self._kernel_telemetry_source = kernel_telemetry_source
        self._grants = grants
        self._workloads = workloads
        self._artifacts = artifacts
        self._plugin_runtime = plugin_runtime
        self._publish_interval_s = publish_interval_s
        self._discovery_interval_s = discovery_interval_s
        self.control = control
        # The runtime owns the listeners that schedule work and publish state.
        self.control.notifies(
            applied=self._policy_changed,
            configuration_applied=self._configuration_changed,
        )
        self._devices = devices
        if not self._devices:
            self._devices.replace(self._discovery.detect())
        self._executors = build_executors(
            self._devices.devices, defaults=self.control.state.default_devices
        )
        self._lanes = DeviceLanes(lambda: self._executors, self._gpu_device_choice)
        self._scheduler = Scheduler(
            self._executors.scheduler_executors(),
            self._weight_of,
            admits=self._admits,
        )
        self._last_devices = self._effective_devices()
        self._last_accelerator_defaults = self._accelerator_defaults()
        self._last_model_choices = dict(self.control.state.model_choices)
        self._last_gpu_layers = self._gpu_layer_policy()
        # One owner for the rule that a worker's device mount is immutable:
        # the lock, the reloads in flight, and the profiles a failed reload
        # left unusable were three fields read from six methods spread across
        # this class.
        self._plugins = PluginLifecycle(
            lambda: self._plugin_runtime,
            plugin_ids=self._plugin_ids,
            reloadable=lambda runtime: isinstance(runtime, AcceleratorReloadableRuntime),
            on_reloaded=self._plugin_runtime_reloaded,
            logger=LOGGER,
            retry_attempts=DEVICE_RELOAD_RETRY_ATTEMPTS,
            retry_delay_s=DEVICE_RELOAD_RETRY_DELAY_S,
        )
        # Plugin jobs run in worker processes rather than scheduler lanes, so
        # this pool is where a plugin profile's weight decides anything at all.
        # Its width answers to the host: the per-worker ceilings that used to
        # guess what the machine could hold are gone, and what replaced them is
        # one measurement of how full the machine actually is.
        self._plugin_queue = PluginAdmissionQueue(
            weight_of=self._weight_of,
            admits=self._admits,
            max_concurrent=self._plugin_slots(),
            pressure=read_pressure,
        )
        self._job_dispatcher = routing.PluginAwareDispatcher(
            self._build_dispatcher(build_dispatcher),
            self._plugin_runtime,
            self._plugin_queue,
        )
        self.job_results = job_results
        self._cancellations = cancellations
        self.runners = self._build_runners()
        self.plugin_telemetry = plugin_telemetry
        # Every profile, not only version-two manifests.  Gating on the
        # manifest version meant no bundled profile was ever registered, so the
        # snapshot carried an empty telemetry list on every host and a user
        # could not tell a profile that had run a thousand jobs from one that
        # had never run at all.
        for workload in self._workloads.values():
            self.plugin_telemetry.register(workload.id)
        self.jobs = JobSubmissionService(
            # Routed through the runners, so a profile that has a pipeline runs
            # its pipeline; without this the runners were built and never used.
            RunnerBackedDispatcher(self.runners, self._job_dispatcher),
            PredicateJobAuthorizer(self._job_authorized),
            results=self.job_results,
            # The raw dispatcher, not the runner-backed one: routing through a
            # pipeline is what defers every refusal past the submission reply,
            # and this is the same object that would have raised them.
            admission=(
                self._job_dispatcher if isinstance(self._job_dispatcher, JobAdmission) else None
            ),
            observer=observation.PublishingJobObserver(
                TelemetryJobObserver(self.plugin_telemetry), self.request_publish
            ),
        )
        self.runtime_api = RuntimeAPI(
            self.control,
            self.jobs,
            self._describe_plugins,
            self._callers,
            resolve_alert=self._resolve_alert,
            calibrations=calibrations,
        )
        self.result_summaries = result_summaries
        self._summary_observer = observation.ResultSummaryObserver(
            lambda: self.result_summaries,
            clock_ms=lambda: max(1, int(time.time() * 1000)),
            logger=LOGGER,
        )
        self._plugin_adoption_pending = False
        self._next_grant_refresh = 0.0
        self._next_readiness_refresh = 0.0
        self._stopping = asyncio.Event()
        # What has been published, and when the next document is worth
        # writing, belongs to the loop that publishes it: the service starts
        # it rather than being it.
        self._publish = SnapshotPublishLoop(
            # Late-bound rather than the bound method, so a caller that
            # replaces `_build_runtime_snapshot` still replaces what runs.
            lambda view: self._build_runtime_snapshot(view),
            self._publisher_port,
            stopping=self._stopping,
            interval_s=publish_interval_s,
            observe=lambda: SchedulerObservation.of(self._scheduler),
            devices_present=lambda: bool(self._devices),
            before_tick=self._before_publish_tick,
            off_loop=run_off_loop,
            logger=LOGGER,
            idle_interval_s=IDLE_PUBLISH_INTERVAL_S,
        )

    def _device_load(self, device, stats) -> float | None:
        return observation.device_load(self._discovery, device, stats)

    def _weight_of(self, workload_id: str) -> int:
        return routing.policy_weight(self.control.state, workload_id)

    def _admits(self, workload_id: str) -> bool:
        if workload_id in self._plugins.pending:
            return False
        if workload_id in self._plugins.unavailable:
            return False
        return routing.policy_admits(self.control.state, workload_id)

    def _job_authorized(self, action: str, workload_id: str) -> bool:
        return routing.job_authorized(
            action,
            workload_id,
            self._workloads,
            self._plugin_runtime,
            self._admits,
        )

    def _policy_changed(self) -> None:
        self.request_publish()
        self._scheduler.kick()
        # Same reason the scheduler is kicked: a plugin job held because its
        # profile was disabled must be re-evaluated now, not when whatever is
        # running happens to finish.
        self._plugin_queue.set_max_concurrent(self._plugin_slots())
        self._plugin_queue.kick()
        changed_profiles = (
            self._changed_choices()
            | self._changed_models()
            | self._changed_gpu_layers()
            | self._changed_accelerator_defaults()
        )
        plugin_profiles = changed_profiles & self._plugin_ids()
        if plugin_profiles:
            self._schedule_plugin_reload(plugin_profiles)

    def _plugin_slots(self) -> int:
        """The pool's width: the person's choice, else the runtime's own."""
        chosen = self.control.state.plugin_slots
        return DEFAULT_MAX_CONCURRENT if chosen is None else chosen

    def _configuration_changed(self, profile_id: str) -> None:
        """Replace the worker that is holding the configuration just replaced.

        A worker reads its configuration once, at `start()`, so without this a
        person would tune a workload, see the command accepted, and go on
        getting answers from the settings they just changed — the same failure
        changing a model or a card would have, and it is repaired the same way.
        """
        if profile_id in self._plugin_ids():
            self._schedule_plugin_reload({profile_id})

    def _automatic_followers(self) -> set[str]:
        """The plugin workers on the runtime's own choice of GPU: no pin, no default."""
        state = self.control.state
        if state.device_for(None) is not None:
            return set()
        return self._plugin_ids() - set(state.device_choices)

    def _effective_devices(self) -> tuple[str | None, dict[str, str]]:
        state = self.control.state
        return state.device_for(None), dict(state.device_choices)

    def _accelerator_defaults(self) -> dict[str, str]:
        """The NPU and TPU defaults: which device each backend's one executor is."""
        defaults = self.control.state.default_devices
        return {kind: defaults[kind] for kind in ("npu", "tpu") if kind in defaults}

    def _changed_accelerator_defaults(self) -> set[str]:
        """Rebind the NPU and TPU executors to a changed default, and say whose
        worker mounts a device that moved.

        An NPU or TPU backend has one executor, standing for one device; a
        changed default is a different device, so the executors are rebuilt
        the way a hotplug rebuilds them. A plugin worker's device mount is
        immutable, so each plugin that declares the kind is replaced.
        """
        current = self._accelerator_defaults()
        previous = self._last_accelerator_defaults
        if current == previous:
            return set()
        self._last_accelerator_defaults = current
        self._executors = build_executors(
            self._devices.devices,
            defaults=self.control.state.default_devices,
            previous_devices=list(self._devices.devices),
            previous_executors=self._executors,
        )
        self._scheduler.update_executors(self._executors.scheduler_executors())
        moved = {
            kind for kind in set(current) | set(previous) if current.get(kind) != previous.get(kind)
        }
        runtime = self._plugin_runtime
        plugins = self._plugin_ids()
        if not isinstance(runtime, AcceleratorUsers):
            return set(plugins)
        return {
            plugin_id
            for kind in moved
            for plugin_id in runtime.plugins_using_accelerator(kind)
            if plugin_id in plugins
        }

    def _changed_choices(self) -> set[str]:
        """Which profiles now run on a different card than they were told to.

        A profile's card is its own pin or, without one, the default. So a
        changed default moves every profile that has no pin — before and
        after — and a worker's device mount is immutable, which is why each of
        them has to be replaced rather than told.
        """
        current = self._effective_devices()
        previous = self._last_devices
        if current == previous:
            return set()
        self._last_devices = current
        default, choices = current
        last_default, last_choices = previous
        changed = {
            profile_id
            for profile_id in set(choices) | set(last_choices)
            if (choices.get(profile_id) or default)
            != (last_choices.get(profile_id) or last_default)
        }
        if default != last_default:
            changed |= self._plugin_ids() - set(choices) - set(last_choices)
        return changed

    def _changed_models(self) -> set[str]:
        """Which workloads were told to run a different model.

        A worker holds its model for as long as it lives — the weights are
        mapped at load — so changing the choice means replacing the worker, in
        exactly the way changing its card does. Without this a person would
        choose a model, see the command accepted, and keep getting answers from
        the old one until something else happened to restart the worker.
        """
        chosen = dict(self.control.state.model_choices)
        if chosen == self._last_model_choices:
            return set()
        changed = {
            profile_id
            for profile_id in set(chosen) | set(self._last_model_choices)
            if chosen.get(profile_id) != self._last_model_choices.get(profile_id)
        }
        self._last_model_choices = chosen
        return changed

    def _gpu_layer_policy(self) -> tuple[int | None, dict[str, int]]:
        state = self.control.state
        return state.gpu_layers, dict(state.gpu_layer_choices)

    def _changed_gpu_layers(self) -> set[str]:
        """Which workloads now load with a different GPU layer budget.

        A worker passes its budget to llama.cpp when it loads the model and
        keeps that placement for as long as it lives, so a changed budget
        replaces the worker — the profiles whose own value changed and, when
        the global value changed, every plugin following it.
        """
        current = self._gpu_layer_policy()
        previous = self._last_gpu_layers
        if current == previous:
            return set()
        self._last_gpu_layers = current
        default, choices = current
        last_default, last_choices = previous
        candidates = set(choices) | set(last_choices)
        if default != last_default:
            candidates |= self._plugin_ids()

        def effective(own: dict[str, int], fallback: int | None, profile_id: str) -> int | None:
            chosen = own.get(profile_id)
            return chosen if chosen is not None else fallback

        return {
            profile_id
            for profile_id in candidates
            if effective(choices, default, profile_id)
            != effective(last_choices, last_default, profile_id)
        }

    def _plugin_ids(self) -> frozenset[str]:
        return (
            frozenset(self._plugin_runtime.plugin_ids())
            if isinstance(self._plugin_runtime, PluginIdentitySource)
            else frozenset()
        )

    def _schedule_plugin_reload(self, profile_ids: set[str] | frozenset[str] | None = None) -> None:
        self._plugins.schedule_reload(profile_ids)

    def _gpu_device_choice(self, profile_id: str) -> str | None:
        return self.control.state.device_for(profile_id)

    def _executor_view(self, profile_id: str) -> dict:
        return self._lanes.executors_for(profile_id)

    def _scheduler_lane(self, profile_id: str, backend: str) -> str:
        return self._lanes.lane(profile_id, backend)

    def _device_identity(self, profile_id: str, backend: str) -> str | None:
        return self._lanes.identity(profile_id, backend)

    def _executor_for_device(self, backend: str, device_id: str):
        return self._lanes.executor_for(backend, device_id)

    def _build_dispatcher(self, build: Callable[..., JobDispatcher]) -> JobDispatcher:
        return build(
            self._workloads,
            self._scheduler,
            lambda: self._executors,
            self._artifact_store,
            self._input_roots,
            resolve_artifact=self._cached_resolution,
            executor_view=self._executor_view,
            scheduler_lane=self._scheduler_lane,
            device_identity=self._device_identity,
            executor_for_device=self._executor_for_device,
        )

    def _build_runners(self) -> RunnerSet:
        return routing.build_runners(
            self._workloads,
            dispatcher=self._job_dispatcher,
            resolve_artifact=self._resolve_artifact,
            cancellations=self._cancellations,
            is_paused=lambda: self.control.state.paused,
            is_enabled=self._admits,
            allows_permission=self._permitted,
            deliver=self._deliver_job_output,
            progress=self._note_job_progress,
        )

    def _profile_permissions_missing(self, workload: Workload) -> tuple[str, ...]:
        return routing.profile_permissions_missing(workload, self._grants)

    def _permitted(self, profile_id: str, permission: str) -> bool:
        return routing.profile_permitted(
            profile_id,
            permission,
            self._workloads,
            self._grants,
        )

    def _note_job_progress(self, job_id: str, stage: str, fraction: float, detail: str) -> None:
        # Late-bound: runners are built before the job service they report to.
        self.jobs.note_progress(job_id, stage, fraction, detail)

    def _deliver_job_output(self, job_id: str, output: dict) -> None:
        self.jobs.note_progress(job_id, "deliver", 1.0, "Result delivered")
        self._summarize(job_id, output)

    def _summarize(self, job_id: str, output: dict) -> None:
        self._summary_observer.summarize(
            job_id,
            output,
            publish_forecast=self._publish_forecast_summary,
        )

    def _publish_forecast_summary(
        self,
        job_id: str,
        profile_id: str,
        reading: dict,
    ) -> None:
        self._summary_observer.publish_forecast(job_id, profile_id, reading)

    def reconcile_interrupted_jobs(self) -> RunnerSet:
        """Report the jobs a previous process left in flight, once, at startup.

        Whatever owned their stage is gone, so they are not resumable; saying
        so and clearing the journal is the only honest outcome.
        """
        self.runners = with_recovery(self.runners, self._cancellations)
        for cancellation in self.runners.interrupted:
            LOGGER.warning(
                "job %s was interrupted by a previous shutdown: %s",
                cancellation.job_id,
                cancellation.detail,
            )
        for profile_id, reason in sorted(self.runners.skipped.items()):
            LOGGER.info("no pipeline runner for %s: %s", profile_id, reason)
        return self.runners

    def _describe_plugins(self) -> str:
        return observation.describe_plugins(
            self._plugin_runtime,
            self._resolve_artifact,
            clock_ms=lambda: int(time.time() * 1000),
        )

    def _workload_executors(self, workload: Workload) -> dict:
        """The executors this workload may use, which is its own lane's view.

        Both callers used to open with the same six lines guarding
        `getattr(self, "_executor_view", None)` and `callable(...)` — a method
        this class defines, so the guard could not fail and the fallback to
        every executor could not run. What the duplication hid is that the two
        methods differ only in what they do with the answer.
        """
        return self._lanes.executors_for(workload.id)

    def _profile_artifact_ready(self, workload: Workload) -> tuple[bool, str]:
        return artifacts.profile_artifact_ready(
            workload,
            self._workload_executors(workload),
            self._resolve_artifact,
            self._selected_backend,
        )

    def _selected_backend(self, workload: Workload) -> str:
        return artifacts.selected_backend(workload, self._workload_executors(workload))

    @property
    def _artifact_store(self):
        return self._artifacts.store

    @_artifact_store.setter
    def _artifact_store(self, store) -> None:
        self._artifacts.store = store

    def _resolve_artifact(self, artifact_id: str) -> ArtifactResolution:
        return self._artifacts.resolve(artifact_id)

    def _cached_resolution(
        self,
        artifact_id: str,
        reference: ArtifactReference,
    ) -> ArtifactResolution:
        return self._artifacts.cached(artifact_id, reference)

    def _build_runtime_snapshot(self, scheduler=None) -> dict:
        return observation.runtime_snapshot(
            devices=self._devices.devices,
            device_load_of=self._device_load,
            workloads=self._workloads,
            executors=self._executors,
            scheduler=self._scheduler if scheduler is None else scheduler,
            policy=self.control.state,
            artifact_ready=self._profile_artifact_ready,
            permissions_missing=self._profile_permissions_missing,
            result_summaries=self.result_summaries,
            plugin_telemetry=self.plugin_telemetry,
            input_roots=self._input_roots,
            selected_file_roots=self._selected_file_roots,
            kernel_telemetry_source=self._kernel_telemetry_source,
            profile_statuses_of=self._profile_statuses,
            publisher_instance=self.runtime_api.publisher_instance,
            calibrations=None if self._calibrations is None else self._calibrations.document(),
        )

    def _profile_statuses(
        self,
        workloads,
        executors,
        scheduler,
        policy,
        artifact_ready,
        permissions_missing,
    ) -> dict[str, dict]:
        """Catalog profiles as before, plus the installed plugins.

        Both are governed by the same policy, so both belong in the published
        profile set: a reader that finds only catalog profiles there cannot
        tell a plugin whose policy it may set from one the runtime has never
        heard of, and drew its controls dead for both.
        """
        reasons = ReasonCodes(
            paused_by_policy=PAUSED_BY_POLICY,
            profile_disabled=PROFILE_DISABLED,
            no_model=NO_MODEL,
            artifact_unavailable=ARTIFACT_UNAVAILABLE,
            serving=SERVING,
            consent_missing=CONSENT_MISSING,
        )
        statuses = profile_statuses(
            workloads,
            executors,
            scheduler,
            policy,
            artifact_ready,
            permissions_missing,
            reasons,
        )
        statuses.update(
            plugin_profile_statuses(
                self._plugin_ids(),
                self._plugin_queue.profile_stats(),
                policy,
                reasons=reasons,
                unavailable=frozenset(self._plugins.unavailable),
            )
        )
        return statuses

    def publish_once(self) -> dict:
        """Synchronously build and publish one snapshot (test/adapter API)."""
        return self._publish.publish_once()

    def _resolve_alert(self, alert_id: str) -> None:
        self.result_summaries.resolve(alert_id)
        self.request_publish()

    def request_publish(self) -> None:
        """Ask the publisher for a tick now rather than at its next deadline."""
        self._publish.request_publish()

    async def _before_publish_tick(self) -> None:
        """What this service owes the runtime before each published tick.

        Adoption, grants and artifact readiness are the service's business,
        not the publisher's, so they are handed to the loop rather than living
        inside it.
        """
        if self._plugin_adoption_pending:
            await self._adopt_plugin_profiles()
        if self._devices:
            await self._refresh_grants()
            await self._refresh_plugin_readiness()

    def _storage_changed(self) -> None:
        self._next_grant_refresh = 0.0
        self._next_readiness_refresh = 0.0
        self.request_publish()

    async def _watch_publication_inputs(self) -> None:
        source = self._storage_changes
        if source is None or not isinstance(self._plugin_runtime, WorkerChangeSource):
            return
        try:
            source.arm()
            self._publish.change_driven = self._plugin_runtime.bind_worker_changes(
                self.request_publish
            )
            self._storage_changed()
            while not self._stopping.is_set():
                await source.wait_for_change()
                self._storage_changed()
        except (ImportError, OSError) as error:
            LOGGER.warning("Storage notifications unavailable, using periodic refresh: %s", error)
        finally:
            self._publish.change_driven = False
            self._plugin_runtime.bind_worker_changes(None)
            source.close()
            self.request_publish()

    async def _publisher(self) -> None:
        watcher = asyncio.create_task(self._watch_publication_inputs())
        try:
            await self._publish.run()
        finally:
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher

    async def _refresh_grants(self) -> None:
        now = asyncio.get_running_loop().time()
        if now < self._next_grant_refresh:
            return
        self._next_grant_refresh = now + GRANT_REFRESH_INTERVAL_S
        # A stat here, a thread hop only when the ledger actually moved. The
        # refresh interval is shorter than any publish tick, so this ran on
        # every one of them to re-read a file nobody had written.
        if not self._grants.changed_on_disk():
            return
        await run_off_loop(self._grants.reload)

    async def _rediscover(self) -> None:
        """Rediscover when the kernel says so, and only poll when it cannot.

        Hardware that is not changing has nothing to rediscover, so with an
        event source this loop is asleep on a socket: an idle machine spends
        no wakeups, no sysfs reads, and no CPU on it at all.  Polling remains
        the fallback, and it is announced with what it costs rather than
        quietly resumed.
        """
        changes = self._discovery if isinstance(self._discovery, DeviceChangeSource) else None
        polling = changes is None
        if polling:
            self._warn_discovery_polling("this host exposes no device-change events")
        while not self._stopping.is_set():
            if polling:
                if await self._sleep_until_stopping(self._discovery_interval_s):
                    return
            else:
                if await self._await_device_change(changes):
                    if self._stopping.is_set():
                        return
                else:
                    if self._stopping.is_set():
                        return
                    polling = True
                    self._warn_discovery_polling("the kernel event source closed")
                    continue
            self._apply_discovery()

    def _warn_discovery_polling(self, reason: str) -> None:
        interval = self._discovery_interval_s
        LOGGER.warning(
            "Device discovery is polling sysfs every %.1f s because %s."
            " That is about %d wakeups a day on a machine whose hardware never"
            " changes; event-driven discovery costs none of them.",
            interval,
            reason,
            int(86400 // interval) if interval > 0 else 0,
        )

    async def _await_device_change(self, changes: DeviceChangeSource) -> bool:
        """Wait for a device event or shutdown; ``False`` means fall back."""
        change = asyncio.ensure_future(changes.wait_for_change())
        stopping = asyncio.ensure_future(self._stopping.wait())
        try:
            done, _pending = await asyncio.wait(
                (change, stopping), return_when=asyncio.FIRST_COMPLETED
            )
            if change not in done:
                return True
            try:
                return bool(change.result())
            except Exception:  # noqa: BLE001 - event adapters are host code
                LOGGER.exception("Kernel device-event source failed")
                return False
        finally:
            for task in (change, stopping):
                task.cancel()
            await asyncio.gather(change, stopping, return_exceptions=True)

    async def _sleep_until_stopping(self, timeout: float) -> bool:
        """Sleep ``timeout`` seconds; ``True`` when shutdown arrived first."""
        try:
            await asyncio.wait_for(self._stopping.wait(), timeout=timeout)
        except TimeoutError:
            return False
        return True

    def _apply_discovery(self) -> None:
        devices = self._discovery.detect()
        previous = list(self._devices.devices)
        devices_changed = self._devices.replace(devices)
        # A monitor plugged into or pulled from a card leaves the device list
        # equal but can move the runtime's own choice of GPU; a worker's
        # device mount is immutable, so that move is a change like any other.
        automatic_moved = gpu_for(previous, None) != gpu_for(devices, None)
        self._executors = build_executors(
            devices,
            defaults=self.control.state.default_devices,
            previous_devices=previous,
            previous_executors=self._executors,
        )
        self._scheduler.update_executors(self._executors.scheduler_executors())
        if devices_changed:
            self.request_publish()
            self._schedule_plugin_reload()
        elif automatic_moved:
            self.request_publish()
            self._schedule_plugin_reload(self._automatic_followers())

    async def _close_discovery(self) -> None:
        """Release the discovery event source, when the adapter holds one."""
        if not isinstance(self._discovery, DeviceChangeSource):
            return
        try:
            await self._discovery.aclose()
        except Exception:  # noqa: BLE001 - host adapters are external
            LOGGER.exception("Could not close the device-event source")

    async def run(self) -> None:
        # Bound before anything else starts: a transport, a reconciled job or
        # an adopted plugin that asks to publish during startup used to find
        # the loop still unbound and have its request silently dropped.
        loop = asyncio.get_running_loop()
        self._publish.bind(loop)
        self.runtime_api.begin_invocation()
        try:
            await self._transport.start(self.runtime_api)
            self.reconcile_interrupted_jobs()
            self._scheduler.start()
            # Re-opened here, because `stop()` closes it: a second `run()` on
            # the same service used to refuse every job as shutting down.
            self.jobs.start()
            # Only now: the scheduler will take work and submissions are open,
            # so a caller told "ready" can immediately be answered.
            notify_ready()
            loop_tasks = [
                loop.create_task(self._publisher()),
                loop.create_task(self._rediscover()),
            ]
            loops = asyncio.gather(*loop_tasks)
            plugin_start = loop.create_task(self._start_plugin_runtime())
            try:
                done, _pending = await asyncio.wait(
                    (loops, plugin_start), return_when=asyncio.FIRST_COMPLETED
                )
                if plugin_start in done:
                    await plugin_start
                    await loops
                else:
                    await loops
                    if plugin_start.done():
                        await plugin_start
            finally:
                self._stopping.set()
                plugin_start.cancel()
                loops.cancel()
                for task in loop_tasks:
                    task.cancel()
                await asyncio.gather(plugin_start, loops, *loop_tasks, return_exceptions=True)
        finally:
            # Out here rather than in the inner `finally`: anything raising
            # between `start()` and that block left the per-backend worker
            # tasks spawned and every queued job's future unresolved.
            notify_stopping()
            self._stopping.set()
            await self._stop_calibrations()
            await self._scheduler.stop()
            await self.jobs.stop()
            reload_task = self._plugins.cancel_reload()
            if reload_task is not None:
                await asyncio.gather(reload_task, return_exceptions=True)
            await self._stop_plugin_runtime()
            await self._transport.stop()
            await self._close_discovery()
            # Last: the scheduler has stopped, so no job still holds a
            # runtime, and the accelerator memory is handed back in a chosen
            # order rather than whenever the collector notices.
            close_executors(self._executors)
            # Leave the service able to run again. Neither of these was
            # reset, so a second `run()` returned at once and published
            # nothing, saying nothing about why.
            self._publish.bind(None)
            self._stopping.clear()

    async def _stop_calibrations(self) -> None:
        """A running calibration child dies with the service, never outlives it."""
        if self._calibrations is not None:
            await self._calibrations.stop()

    async def _start_plugin_runtime(self) -> None:
        plugin_snapshot = await self._plugins.start()
        observation.register_plugin_telemetry(
            plugin_snapshot,
            self.plugin_telemetry,
        )
        await self._adopt_plugin_profiles()
        await self._record_plugin_readiness()
        self.request_publish()

    async def _adopt_plugin_profiles(self) -> None:
        """Give every discovered plugin a policy, once it is known to exist.

        Policy is seeded from the workload catalog at construction, and plugins
        are discovered after that: until they are adopted, every command naming
        one is refused as an unknown profile and the published profile set
        omits them, so a surface can only draw controls that cannot work.
        """
        plugin_ids = self._plugin_ids()
        if not plugin_ids:
            self._plugin_adoption_pending = False
            return
        adopted = await self.control.adopt_profiles(plugin_ids)
        if adopted:
            LOGGER.info("Adopted policy for %d plugin profile(s)", len(adopted))
        # Adoption persists, so it can fail on a full or read-only disk.  Left
        # to the start path alone that is permanent for the life of the
        # process; the publish tick is the cheapest place to try again.
        ungoverned = sorted(plugin_ids - set(self.control.state.profiles))
        self._plugin_adoption_pending = bool(ungoverned)
        if ungoverned:
            LOGGER.warning(
                "Plugin profile(s) %s still have no policy; commands naming them are"
                " refused as unknown and the published profile set omits them."
                " Retrying on the next publish tick",
                ", ".join(ungoverned),
            )

    async def _record_plugin_readiness(self) -> None:
        """Record artifact readiness and worker health for every plugin.

        Resolving an artifact re-reads and re-digests the file, so this is not
        something the publish loop can do twice a second; it runs when the
        plugin runtime changes and then on its own slow interval, which is what
        `_refresh_plugin_readiness` is for.
        """
        snapshot = getattr(self._plugin_runtime, "snapshot", None)
        if snapshot is None:
            return
        await run_off_loop(
            observation.record_artifact_readiness,
            snapshot,
            self._resolve_plugin_artifact_id,
            self.plugin_telemetry,
        )
        observation.record_worker_health(snapshot, self.plugin_telemetry)
        self._next_readiness_refresh = time.monotonic() + PLUGIN_READINESS_INTERVAL_S

    async def _refresh_plugin_readiness(self) -> None:
        """Re-record readiness once the interval has passed.

        Worker health is refreshed every time, because reading a state a
        supervisor already holds costs nothing; artifacts are the expensive
        half and wait for the interval.
        """
        snapshot = getattr(self._plugin_runtime, "snapshot", None)
        if snapshot is None:
            return
        observation.record_worker_health(snapshot, self.plugin_telemetry)
        if time.monotonic() < self._next_readiness_refresh:
            return
        await self._record_plugin_readiness()

    def _resolve_plugin_artifact_id(self, artifact_id: str):
        """Resolve a plugin's declared artifact by id, as the inventory does."""
        return self._resolve_artifact(artifact_id)

    async def _stop_plugin_runtime(self) -> None:
        await self._plugins.stop()

    async def _plugin_runtime_reloaded(self, plugin_snapshot) -> None:
        """What the service does once a reload has replaced the workers."""
        observation.register_plugin_telemetry(plugin_snapshot, self.plugin_telemetry)
        await self._record_plugin_readiness()


def main() -> None:  # pragma: no cover - process entry point
    asyncio.run(build_service_from_env().run())
