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
        "0",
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
        assert args.gpu_device == 0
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
