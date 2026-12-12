"""GPU executor via ONNX Runtime with CUDA or ROCm execution providers.

The CPU execution provider is deliberately never used: OmniTensor has no
CPU backend by design, so a machine whose onnxruntime build only offers
CPUExecutionProvider reports the GPU backend unavailable instead of
silently loading the host CPU.
"""

from __future__ import annotations

import time
from pathlib import Path

from .base import (
    DEFAULT_MAX_CACHED_MODELS,
    FORMAT_UNSUPPORTED,
    RUNTIME_UNUSABLE,
    Availability,
    CachingExecutor,
    InferenceResult,
    close_executor,
    most_actionable,
    require_available,
    supports_model,
)

GPU_PROVIDERS = ("CUDAExecutionProvider", "ROCMExecutionProvider")


def external_data_paths(model_path: str) -> tuple[str, ...]:
    """The sibling weight files an ONNX graph may keep its tensors in.

    A model above the 2 GB protobuf limit stores its initializers beside the
    graph -- ``model.onnx_data``, ``model.onnx.data``, and the other spellings
    the exporters use, all of which begin with the graph's own filename.  The
    graph file alone is then a poor identity: it does not change when the
    weights are replaced, so a revalidated cache entry keeps serving the model
    the operator retired.  Every such sibling is reported so the cache
    revalidates against them too.
    """
    path = Path(model_path)
    try:
        siblings = sorted(
            str(entry)
            for entry in path.parent.iterdir()
            if entry.name.startswith(path.name) and entry.name != path.name
        )
    except OSError:
        # Unreadable directory: the model's own stat still decides the entry,
        # and the cache refuses to hold anything it cannot revalidate.
        return ()
    return tuple(siblings)


def _import_onnxruntime():  # pragma: no cover - trivial import shim
    try:
        import onnxruntime  # noqa: PLC0415

        return onnxruntime
    except ImportError:
        return None


class GpuExecutor(CachingExecutor):
    backend = "gpu"
    model_formats = frozenset({"onnx"})
    device_absent_reason = "No GPU render node detected"
    runtime_missing_reason = "onnxruntime is not installed"

    def __init__(
        self,
        device_present: bool,
        runtime=None,
        *,
        max_cached_models: int = DEFAULT_MAX_CACHED_MODELS,
        clock=time.monotonic,
    ):
        super().__init__(
            device_present,
            runtime if runtime is not None else _import_onnxruntime(),
            max_cached_models=max_cached_models,
            clock=clock,
        )

    def _providers(self) -> list[str]:
        return [
            provider
            for provider in self._runtime.get_available_providers()
            if provider in GPU_PROVIDERS
        ]

    def _runtime_health(self) -> Availability:
        if not self._providers():
            return Availability(
                False,
                "onnxruntime has no CUDA or ROCm execution provider; the CPU provider is not used",
                RUNTIME_UNUSABLE,
            )
        return Availability(True)

    def run(self, model_path: str, inputs: list) -> InferenceResult:
        require_available(self)
        with self._models.running():
            session = self._session_for(model_path)
            feed = {
                session_input.name: value
                for session_input, value in zip(session.get_inputs(), inputs, strict=True)
            }
            return self._timed(lambda: session.run(None, feed))

    def _session_for(self, model_path: str):
        return self._models.get_or_build(
            model_path,
            lambda: self._runtime.InferenceSession(model_path, providers=self._providers()),
            companion_paths=external_data_paths(model_path),
        )


class CompositeGpuExecutor:
    """One ``gpu`` backend, several runtimes.

    Tries sub-executors in construction order (Vulkan/ncnn first, ONNX
    Runtime second) so a machine with any Vulkan driver serves GPU work
    without CUDA or ROCm. Every call names the model format the manifest
    declares; a file name never chooses the runtime.
    """

    backend = "gpu"

    def __init__(self, executors: list):
        self._executors = [executor for executor in executors if executor is not None]
        self.model_formats = frozenset().union(
            *(executor.model_formats for executor in self._executors),
        )

    def availability(self) -> Availability:
        return self._availability_of(self._executors)

    @property
    def device_name(self) -> str | None:
        """The product name the first runtime that can name this card reports."""
        for executor in self._executors:
            name = getattr(executor, "device_name", None)
            if isinstance(name, str) and name:
                return name
        return None

    @staticmethod
    def _availability_of(executors: list) -> Availability:
        reasons = []
        codes = []
        for executor in executors:
            availability = executor.availability()
            if availability.available:
                return Availability(True)
            reasons.append(availability.reason)
            codes.append(availability.code)
        return Availability(
            False,
            "; ".join(reasons) or "No GPU runtime configured",
            # One backend, several runtimes: the lane a user can still fix wins
            # over one they cannot, so "install ncnn" is not hidden behind
            # "no ONNX Runtime provider".
            most_actionable(codes),
        )

    def availability_for(self, model: dict | None) -> Availability:
        compatible = [executor for executor in self._executors if supports_model(executor, model)]
        if not compatible:
            return Availability(
                False, "No GPU runtime supports the model format", FORMAT_UNSUPPORTED
            )
        return self._availability_of(compatible)

    def _executor_for(self, model_format: str, model_path: str):
        for executor in self._executors:
            if model_format in executor.model_formats and executor.availability().available:
                return executor
        raise RuntimeError(f"No available GPU runtime for model: {model_path}")

    def run_for_format(
        self,
        model_format: str,
        model_path: str,
        inputs: list,
    ) -> InferenceResult:
        """Run the lane selected by the manifest's declared model format."""
        return self._executor_for(model_format, model_path).run(model_path, inputs)

    def close(self) -> None:
        """Close every runtime this composite owns."""
        for executor in self._executors:
            close_executor(executor)
