"""Numeric producer fixture, output-shape, ownership and CLI boundaries (OMNI-0258)."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from omnitensor.preparation import file_digest
from omnitensor.training import numeric_parity, numeric_promote_cli
from omnitensor.training.contracts import TrainingError


def report_stub():
    return SimpleNamespace(report_sha256="b" * 64, input_shape=(1, 2))


def fixture_doc():
    return {"version": 1, "reportSha256": "b" * 64, "samples": [[0, 0], [1, 2]]}


@pytest.mark.parametrize(
    "changes",
    [
        {"version": True},
        {"extra": 0},
        {"reportSha256": "c" * 64},
        {"samples": []},
        {"samples": [[1, 2]] * 129},
        {"samples": [[1, 2], [3]]},
        {"samples": [[1, 2], [True, 1]]},
        {"samples": [[0, 0], [1e-49, 0]]},
        {"samples": [[0, 0], [1e39, 2]]},
        {"samples": [[1, 2], ["2", 1]]},
    ],
)
def test_bad_parity_fixture_refused(tmp_path, changes):
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps({**fixture_doc(), **changes}))
    with pytest.raises(TrainingError):
        numeric_parity.fixture_samples(path, report_stub())


@given(st.floats(width=32, allow_nan=False, allow_infinity=False))
def test_float32_component_round_trip(value):
    assert numeric_parity._number(value) == value


def test_only_single_batch_dimension_may_be_omitted():
    assert numeric_parity.output_error([[1, 2]], [1, 3]) == 1
    assert numeric_parity.output_error([[0]], [[0]]) == 0
    for wrong in ([[1], [2]], [1], float("nan")):
        with pytest.raises(TrainingError):
            numeric_parity.output_error([[1, 2]], wrong)
    with pytest.raises(TrainingError):
        numeric_parity.output_error([0.0], [float("nan")])
    with pytest.raises(TrainingError):
        numeric_parity._sample_rows([[0], [1]], (1, 1, 1))


def arguments(root):
    return [
        str(root / "report.json"),
        "--fixture",
        str(root / "fixture.json"),
        "--artifact-id",
        "verification-model",
        "--version",
        "1.0.0",
        "--gpu-device",
        "gpu-renderD128",
        "--artifact-root",
        str(root / "artifacts"),
        "--bindings-root",
        str(root / "bindings"),
        "--key-root",
        str(root / "keys"),
        "--trust-root",
        str(root / "trust"),
    ]


def test_promote_failure_returns_nonzero_without_binding(tmp_path, capsys):
    assert numeric_promote_cli.promote_main(arguments(tmp_path)) == 1
    assert "numeric promotion failed" in capsys.readouterr().err
    assert not (tmp_path / "bindings").exists()


def test_oversized_report_refused_before_reading_model(tmp_path, capsys):
    (tmp_path / "report.json").write_bytes(
        b"x" * (numeric_promote_cli.MAX_NUMERIC_REPORT_BYTES + 1)
    )
    assert numeric_promote_cli.promote_main(arguments(tmp_path)) == 1
    assert "size limit" in capsys.readouterr().err
    assert not (tmp_path / "keys").exists()


def test_oversized_report_limit_includes_its_exact_boundary(tmp_path, capsys):
    (tmp_path / "report.json").write_bytes(b" " * numeric_promote_cli.MAX_NUMERIC_REPORT_BYTES)
    assert numeric_promote_cli.promote_main(arguments(tmp_path)) == 1
    assert "model.onnx" in capsys.readouterr().err


def test_promote_reports_success_and_releases_workspace(tmp_path, monkeypatch, capsys):
    workspaces = []

    def finish(args, workspace):
        workspaces.append(workspace)
        assert args.gpu_device == "gpu-renderD128"
        return {"device": "verified"}

    monkeypatch.setattr(numeric_promote_cli, "_promote", finish)
    assert numeric_promote_cli.promote_main(arguments(tmp_path)) == 0
    assert json.loads(capsys.readouterr().out) == {"device": "verified"}
    assert not workspaces[0].exists()


@pytest.mark.skipif("OMNITENSOR_NUMERIC_GPU" not in os.environ, reason="requires named native GPU")
@pytest.mark.parametrize(
    "weights", [(1.0, 2.0), (1.00045, -1.0)], ids=["exact", "omni-0094-float32"]
)
def test_real_numeric_promotion_compiles_compares_signs_and_binds(tmp_path, capsys, weights):
    from omnitensor.training.storage import OnnxStorageExporter, StorageRiskModel

    portable = tmp_path / "model.onnx"
    OnnxStorageExporter().export(StorageRiskModel(weights, 0.0, (0.0, 0.0), (1.0, 2.0)), portable)
    report = {
        "version": 1,
        "recipe": "backblaze-smart-risk-v1",
        "quality": {"fixture": True},
        "model": {"format": "onnx", "filename": portable.name, "sha256": file_digest(portable)},
        "tensorContract": {"inputs": [{"shape": [1, 2], "dtype": "float32", "layout": "NC"}]},
        "outputContract": {"kind": "raw"},
        "targets": dict.fromkeys(("gpu", "tpu", "npu"), "uncompiled"),
    }
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report))
    (tmp_path / "fixture.json").write_text(
        json.dumps({**fixture_doc(), "reportSha256": file_digest(report_path)})
    )
    argv = arguments(tmp_path)
    argv[argv.index("--gpu-device") + 1] = os.environ["OMNITENSOR_NUMERIC_GPU"]
    assert numeric_promote_cli.promote_main(argv) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["device"]
    binding = json.loads(Path(result["bindingPath"]).read_bytes())
    proof = binding["requirements"]["models"][0]["nativeEvidence"]
    assert proof["samples"] == 2
    assert proof["maximumAbsoluteError"] <= 1e-4
    assert proof["reportSha256"] == file_digest(report_path)
    assert (Path(result["variants"][0]["installedAt"]).parent / "provenance.json").is_file()


class _Session:
    def __init__(self, path, providers):
        assert providers == ["CPUExecutionProvider"]

    @staticmethod
    def get_inputs():
        return [SimpleNamespace(shape=(1, 2), type="tensor(float)", name="x")]

    @staticmethod
    def run(_outputs, feeds):
        return [feeds["x"].sum(axis=1)]


class _Capture:
    def __init__(self, world):
        self.world = world

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def finished_result(self):
        return SimpleNamespace(scope=self.world.scope, activity_observed=self.world.activity)


def _fake_ncnn():
    names = ("AMD Radeon 610M", "AMD Radeon RX 6600 XT")
    ids = ((0x1002, 0x164E), (0x1002, 0x73FF))
    return SimpleNamespace(
        get_gpu_count=lambda: 2,
        get_gpu_info=lambda index: SimpleNamespace(
            device_name=lambda: names[index],
            type=lambda: (1, 0)[index],
            vendor_id=lambda: ids[index][0],
            device_id=lambda: ids[index][1],
        ),
    )


class _ParityWorld:
    """ncnn, ONNX Runtime and the GPU-activity sampler, fabricated.

    What is held is the device the comparison runs on: the request the
    promotion CLI resolved from a render node, never an index typed by hand.
    """

    def __init__(self, *, activity=True, scope="process"):
        self.selected = []
        self.sampled = []
        self.closed = False
        self.activity = activity
        self.scope = scope

    def sampler(self, devices, busy_paths):
        self.sampled = [device.name for device in devices]
        return _Capture(self)

    def executor(self, present, *, runtime, requested_device):
        self.selected.append(requested_device)
        world = self

        class Executor:
            @staticmethod
            def run(_model, inputs):
                return SimpleNamespace(outputs=[inputs[0].sum(keepdims=True)])

            @staticmethod
            def close():
                world.closed = True

        return Executor()

    def install(self, monkeypatch):
        import sys

        proof = SimpleNamespace(proof_sampler=self.sampler)
        monkeypatch.setitem(sys.modules, "ncnn", _fake_ncnn())
        monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=_Session))
        monkeypatch.setitem(sys.modules, "vulkanocr", SimpleNamespace(proof=proof))
        monkeypatch.setitem(sys.modules, "vulkanocr.proof", proof)
        monkeypatch.setattr(numeric_parity, "VulkanGpuExecutor", self.executor)


def _parity_inputs(tmp_path):
    portable = tmp_path / "model.onnx"
    portable.write_bytes(b"portable")
    native = tmp_path / "model.ncnn.param"
    native.write_bytes(b"native")
    report = SimpleNamespace(report_sha256="b" * 64, input_shape=(1, 2), model_path=portable)
    compiled = SimpleNamespace(accelerator="gpu", model_format="ncnn", primary=native)
    fixture = tmp_path / "fixture.json"
    fixture.write_text(json.dumps(fixture_doc()), encoding="utf-8")
    return fixture, report, compiled


def test_parity_runs_on_the_card_the_request_names(monkeypatch, tmp_path):
    from omnitensor.executors.vulkan import VulkanDeviceRequest

    world = _ParityWorld()
    world.install(monkeypatch)
    fixture, report, compiled = _parity_inputs(tmp_path)
    parity = numeric_parity.NumericVulkanParity(fixture, VulkanDeviceRequest(0x1002, 0x73FF, 0))

    evidence = parity.verify(report, compiled)

    assert world.selected == [1], "the RX 6600 XT is ncnn index 1 on this desk"
    assert world.sampled == ["AMD Radeon RX 6600 XT"]
    assert parity.device_name == "AMD Radeon RX 6600 XT"
    assert evidence.samples == 2
    assert evidence.maximum_absolute_error == 0
    assert world.closed


@pytest.mark.parametrize(("activity", "scope"), [(False, "process"), (True, "device")])
def test_parity_without_process_activity_on_that_card_is_refused(
    monkeypatch, tmp_path, activity, scope
):
    from omnitensor.executors.vulkan import VulkanDeviceRequest

    _ParityWorld(activity=activity, scope=scope).install(monkeypatch)
    fixture, report, compiled = _parity_inputs(tmp_path)
    parity = numeric_parity.NumericVulkanParity(fixture, VulkanDeviceRequest(0x1002, 0x73FF, 0))

    with pytest.raises(TrainingError, match="no process GPU activity"):
        parity.verify(report, compiled)


def test_parity_refuses_a_graph_that_is_not_an_ncnn_gpu_graph(monkeypatch, tmp_path):
    from omnitensor.executors.vulkan import VulkanDeviceRequest

    _ParityWorld().install(monkeypatch)
    fixture, report, compiled = _parity_inputs(tmp_path)
    parity = numeric_parity.NumericVulkanParity(fixture, VulkanDeviceRequest(0x1002, 0x73FF, 0))

    with pytest.raises(TrainingError, match="requires an ncnn GPU graph"):
        parity.verify(report, SimpleNamespace(accelerator="npu", model_format="ncnn"))


def test_promotion_resolves_the_card_before_anything_loads(monkeypatch, tmp_path, capsys):
    from omnitensor.discovery import Device

    card = Device(
        id="gpu-renderD128",
        backend="gpu",
        name="AMD GPU",
        kind="dri",
        vendor="0x1002",
        hardware_id="0x73ff",
    )
    asked = []
    monkeypatch.setattr(
        numeric_promote_cli, "chosen_gpu", lambda named: asked.append(named) or card
    )

    def stop(*_args, **kwargs):
        raise ValueError("stopped after choosing")

    monkeypatch.setattr(numeric_promote_cli, "load_or_create_publisher_identity", stop)
    (tmp_path / "report.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.onnx").write_bytes(b"m")
    argv = [
        argument
        for argument in arguments(tmp_path)
        if argument not in ("--gpu-device", "gpu-renderD128")
    ]

    assert numeric_promote_cli.promote_main(argv) == 1
    assert asked == [None]
    assert "comparing on gpu-renderD128 (AMD GPU, drives no display)" in capsys.readouterr().err
