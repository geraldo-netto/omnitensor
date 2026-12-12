"""Production accelerator-executor composition."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack

from .discovery import BACKENDS, TPU_DISABLED_REASON
from .executors.base import DEVICE_ABSENT, RUNTIME_UNUSABLE, Availability, close_executor
from .executors.gpu import CompositeGpuExecutor, GpuExecutor
from .executors.npu import NpuExecutor
from .executors.vulkan import VulkanGpuExecutor
from .gpu_choice import gpu_for, vulkan_request


class _UnavailableExecutor:
    def __init__(self, backend: str, formats: frozenset[str], status: Availability) -> None:
        self.backend = backend
        self.model_formats = formats
        self._status = status

    def availability(self) -> Availability:
        return self._status

    def run(self, _model_path: str, _inputs: list):
        raise RuntimeError(self._status.reason)


class ExecutorSet(dict):
    """Default executor per backend plus one executor and queue identity per device."""

    def __init__(
        self,
        aliases: dict,
        devices: tuple,
        device_executors: dict,
        chosen: dict | None = None,
        missing: dict | None = None,
    ) -> None:
        super().__init__(aliases)
        self.devices = devices
        self.device_executors = device_executors
        # The one NPU and the one TPU the backend's executor stands for: the
        # default a person chose for that kind, else the first detected.
        self.chosen = dict(chosen) if chosen is not None else _first_devices(devices)
        # The NPU or TPU a person chose that is not detected, by backend.
        self.missing = dict(missing or {})
        self._gpu_ids = tuple(device.id for device in devices if device.backend == "gpu")

    def for_device(self, gpu_device_id: str | None) -> dict:
        selected = dict(self)
        if gpu_device_id is None:
            return selected
        executor = self.device_executors.get(gpu_device_id)
        if executor is None:
            executor = _UnavailableExecutor(
                "gpu",
                self["gpu"].model_formats,
                Availability(False, f"Selected GPU {gpu_device_id} is unavailable", DEVICE_ABSENT),
            )
        selected["gpu"] = executor
        return selected

    def scheduler_executors(self) -> dict:
        lanes = {backend: self[backend] for backend in ("tpu", "npu")}
        if self._gpu_ids:
            lanes.update(
                (device_id, self.device_executors[device_id]) for device_id in self._gpu_ids
            )
        else:
            lanes["gpu"] = self["gpu"]
        return lanes

    def lane_key(self, backend: str, gpu_device_id: str | None) -> str:
        """The queue a job runs in: its card's own lane, chosen by the shared rule.

        With no card named, that is a GPU that drives no display, so the
        runtime's own choice cannot put a compute job on the monitor's card.
        """
        if backend != "gpu":
            return backend
        return gpu_for(self.devices, gpu_device_id) or "gpu"

    def device_id(self, backend: str, gpu_device_id: str | None) -> str | None:
        if backend == "gpu":
            key = self.lane_key(backend, gpu_device_id)
            return None if key == "gpu" else key
        device = self.chosen.get(backend)
        return None if device is None else device.id

    def device_name(self, device_id: str) -> str | None:
        """What the driver calls this GPU, from the executor bound to it."""
        name = getattr(self.device_executors.get(device_id), "device_name", None)
        return name if isinstance(name, str) and name else None

    def executor_for_device(self, backend: str, device_id: str):
        """The executor still bound to this exact physical identity, if any."""
        if backend == "gpu":
            return self.device_executors.get(device_id)
        if self.device_id(backend, None) != device_id:
            return None
        return self.get(backend)


def _build_executor(backend: str, device_present: bool, device=None):
    if backend == "tpu":
        return _UnavailableExecutor(
            backend,
            frozenset({"tflite-edgetpu"}),
            Availability(False, TPU_DISABLED_REASON, RUNTIME_UNUSABLE),
        )
    if backend == "npu":
        return NpuExecutor(device_present)
    return CompositeGpuExecutor(
        [
            # Vulkan first so any Mesa driver serves GPU work; ONNX Runtime with a
            # CUDA/ROCm provider remains the optional second lane.
            VulkanGpuExecutor(
                device_present,
                requested_device=vulkan_request(device) if device is not None else None,
            ),
            GpuExecutor(device_present),
        ]
    )


def _first_devices(devices):
    first = {}
    for device in devices:
        first.setdefault(device.backend, device)
    return first


# What each single-executor backend reads, for the executor that stands in
# when the device a person chose for it is not here.
_FORMATS = {"npu": NpuExecutor.model_formats, "tpu": frozenset({"tflite-edgetpu"})}


def _chosen_devices(devices, defaults: Mapping[str, str]):
    """The device each backend's executor stands for, and the chosen ones missing.

    GPUs are bound one executor per card and chosen per job, so only an NPU
    or TPU default changes what the backend's executor is.
    """
    chosen = _first_devices(devices)
    missing = {}
    for backend in ("npu", "tpu"):
        wanted = defaults.get(backend)
        if wanted is None:
            continue
        match = next(
            (device for device in devices if device.backend == backend and device.id == wanted),
            None,
        )
        if match is None:
            chosen.pop(backend, None)
            missing[backend] = wanted
        else:
            chosen[backend] = match
    return chosen, missing


def _backend_aliases(current, previous, existing, create, missing=None, previous_missing=None):
    missing = missing or {}
    previous_missing = previous_missing or {}
    aliases = {}
    for backend in BACKENDS:
        if backend == "gpu" and backend in current:
            continue
        if (
            backend in existing
            and previous.get(backend) == current.get(backend)
            and previous_missing.get(backend) == missing.get(backend)
        ):
            aliases[backend] = existing[backend]
        else:
            aliases[backend] = create(backend, backend in current)
    return aliases


def _device_bindings(devices, aliases, previous, existing, create):
    bindings = {}
    for device in devices:
        if device.backend != "gpu":
            executor = aliases[device.backend]
        elif previous.get(device.id) == device and device.id in existing:
            executor = existing[device.id]
        else:
            executor = create("gpu", True, device)
        bindings[device.id] = executor
    return bindings


def build_executors(
    devices,
    *,
    defaults: Mapping[str, str] | None = None,
    previous_devices=None,
    previous_executors: dict | None = None,
) -> ExecutorSet:
    """Keep retained adapters live and release new allocations if discovery fails.

    ``defaults`` is the device a person chose per kind. For an NPU or a TPU,
    whose backend has one executor, it is which detected device that executor
    stands for; one that is not detected leaves the backend unavailable and
    says which device is missing, rather than standing for another.
    """
    current_devices = tuple(devices)
    previous = tuple(previous_devices) if previous_devices is not None else ()
    existing = previous_executors if previous_devices is not None and previous_executors else {}
    first, missing = _chosen_devices(current_devices, defaults or {})
    previous_by_id = {device.id: device for device in previous}
    existing_by_id = existing.device_executors if isinstance(existing, ExecutorSet) else {}
    previous_first = existing.chosen if isinstance(existing, ExecutorSet) else {}
    with ExitStack() as pending:

        def create(backend, present, device=None):
            if backend in missing:
                return _UnavailableExecutor(
                    backend,
                    _FORMATS[backend],
                    Availability(
                        False,
                        f"Selected {backend.upper()} {missing[backend]} is unavailable",
                        DEVICE_ABSENT,
                    ),
                )
            executor = _build_executor(backend, present, device)
            pending.callback(close_executor, executor)
            return executor

        aliases = _backend_aliases(
            first,
            previous_first,
            existing,
            create,
            missing,
            existing.missing if isinstance(existing, ExecutorSet) else {},
        )
        unique_devices = {device.id: device for device in current_devices}
        bindings = _device_bindings(
            unique_devices.values(), aliases, previous_by_id, existing_by_id, create
        )
        automatic = gpu_for(tuple(unique_devices.values()), None)
        if automatic is not None:
            aliases["gpu"] = bindings[automatic]
        built = ExecutorSet(
            {key: aliases[key] for key in BACKENDS}, current_devices, bindings, first, missing
        )
        pending.pop_all()
    close_replaced(previous_executors, built)
    return built


def _executor_objects(executors) -> dict[int, object]:
    """Every distinct executor a set holds, keyed by object identity."""
    if executors is None:
        return {}
    held = list(executors.values())
    if isinstance(executors, ExecutorSet):
        held.extend(executors.device_executors.values())
    return {id(executor): executor for executor in held}


def close_replaced(previous, current) -> None:
    """Close each executor the rebuild dropped.

    Rebuilding on every hotplug is routine, and an executor that is merely
    dereferenced keeps its ONNX Runtime session, OpenVINO compiled model or
    ncnn ``Net`` — and the device memory behind it — until the collector
    happens to run.  A replaced executor is finished with, so it is told so.
    """
    kept = _executor_objects(current)
    for key, executor in _executor_objects(previous).items():
        if key not in kept:
            close_executor(executor)


def close_executors(executors) -> None:
    """Close every executor a set holds, at service stop."""
    for executor in _executor_objects(executors).values():
        close_executor(executor)
