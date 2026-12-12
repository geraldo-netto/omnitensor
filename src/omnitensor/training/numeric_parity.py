"""Bounded numeric parity fixtures and the Linux Vulkan producer adapter."""

from __future__ import annotations

import math
import struct
from contextlib import closing
from pathlib import Path

from omnitensor.preparation import file_digest

from ..atomicio import read_json_bounded
from ..executors.vulkan import VulkanDeviceRequest, VulkanGpuExecutor, select_vulkan_device
from .contracts import TrainingError
from .numeric_promotion import NativeParityEvidence, NumericTrainingReport

MAX_FIXTURE_BYTES = 4 * 1024 * 1024
MAX_SAMPLES = 128
FLOAT32_MAX = float.fromhex("0x1.fffffep127")


def _number(value: object) -> float:
    if type(value) not in (int, float) or not -FLOAT32_MAX <= value <= FLOAT32_MAX:
        raise TrainingError("fixture-invalid", "sample components must be finite float32 values")
    return struct.unpack("f", struct.pack("f", value))[0]


def fixture_samples(path: Path, report: NumericTrainingReport) -> tuple[tuple[float, ...], ...]:
    """Read 2..128 complete feature rows bound to this exact report."""
    document = read_json_bounded(path, MAX_FIXTURE_BYTES)
    if not isinstance(document, dict) or set(document) != {"version", "reportSha256", "samples"}:
        raise TrainingError("fixture-invalid", "expected version, reportSha256 and samples")
    if type(document["version"]) is not int or document["version"] != 1:
        raise TrainingError("fixture-invalid", "unsupported parity fixture version")
    if document["reportSha256"] != report.report_sha256:
        raise TrainingError("fixture-invalid", "fixture names a different training report")
    return _sample_rows(document["samples"], report.input_shape)


def _sample_rows(samples, shape):
    if len(shape) != 2 or shape[0] != 1:
        raise TrainingError("fixture-invalid", "numeric fixtures require a single NC row")
    if not isinstance(samples, list) or not 2 <= len(samples) <= MAX_SAMPLES:
        raise TrainingError("fixture-invalid", "expected 2..128 numeric samples")
    result = []
    for row in samples:
        if not isinstance(row, list) or len(row) != shape[1]:
            raise TrainingError("fixture-invalid", "sample width disagrees with training report")
        result.append(tuple(_number(component) for component in row))
    if len(set(result)) != len(result):
        raise TrainingError("fixture-invalid", "parity rows must be distinct")
    return tuple(result)


def output_error(expected, observed) -> float:
    import numpy as np  # noqa: PLC0415

    left = np.asarray(expected, dtype=np.float64)
    right = np.asarray(observed, dtype=np.float64)
    if left.ndim and left.shape[0] == 1 and right.shape == left.shape[1:]:
        right = right.reshape(left.shape)
    if left.size == 0 or left.shape != right.shape:
        raise TrainingError("parity-invalid", "native output shape differs from portable output")
    error = float(np.max(np.abs(left - right)))
    if not math.isfinite(error):
        raise TrainingError("parity-invalid", "nonfinite numeric output")
    return error


def _compare_outputs(session, executor, model, input_name, row):
    import numpy as np  # noqa: PLC0415

    value = np.asarray(row, dtype=np.float32)
    portable = session.run(None, {input_name: value.reshape(1, -1)})
    native = executor.run(str(model), [value]).outputs
    if not portable or len(portable) != len(native):
        raise TrainingError("parity-invalid", "native output count differs from portable output")
    return max(output_error(a, b) for a, b in zip(portable, native, strict=True))


class NumericVulkanParity:
    def __init__(self, fixture: Path, device: VulkanDeviceRequest):
        self.fixture = fixture
        self.device = device
        self.device_name = ""

    def verify(self, report, compiled) -> NativeParityEvidence:
        import ncnn  # noqa: PLC0415
        import onnxruntime  # noqa: PLC0415
        from vulkanocr.proof import proof_sampler  # noqa: PLC0415

        if compiled.accelerator != "gpu" or compiled.model_format != "ncnn":
            raise TrainingError(
                "parity-invalid", "numeric Vulkan parity requires an ncnn GPU graph"
            )
        samples = fixture_samples(self.fixture, report)
        device = select_vulkan_device(ncnn, self.device)
        session = onnxruntime.InferenceSession(
            str(report.model_path), providers=["CPUExecutionProvider"]
        )
        (input_meta,) = session.get_inputs()
        if tuple(input_meta.shape) != report.input_shape or input_meta.type != "tensor(float)":
            raise TrainingError("parity-invalid", "ONNX input differs from report")
        with closing(
            VulkanGpuExecutor(True, runtime=ncnn, requested_device=device.index)
        ) as executor:

            def evaluate(row):
                return _compare_outputs(session, executor, compiled.primary, input_meta.name, row)

            evaluate(samples[0])
            with proof_sampler([device], busy_paths=[]) as capture:
                maximum = max(evaluate(row) for row in samples)
            proof = capture.finished_result()
            if proof.scope != "process" or not proof.activity_observed:
                raise TrainingError(
                    "parity-invalid", "no process GPU activity on the selected device"
                )
        self.device_name = device.name
        return NativeParityEvidence(
            len(samples), maximum, file_digest(report.model_path), file_digest(compiled.primary)
        )
