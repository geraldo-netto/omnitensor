"""OMNI-0104: an enhancement is published to the folder chosen for this run."""

from __future__ import annotations

import io
from pathlib import Path

import numpy
import pytest
from PIL import Image

from omnitensor.executors.base import Availability, InferenceResult
from omnitensor.lowlight import LowLightWorkspaceError, validate_low_light_workspace
from omnitensor.lowlight_image import prepare_low_light_input
from omnitensor.lowlight_publication import (
    STAGES,
    EncodedImage,
    LowLightProgress,
    enhance_to_folder,
)


class FakeExecutor:
    backend = "gpu"
    model_formats = frozenset({"ncnn"})

    def __init__(self):
        self.calls = 0

    def availability(self):
        return Availability(True)

    def run(self, model_path, inputs):
        self.calls += 1
        output = numpy.full((3, 256, 256), 0.5, dtype=numpy.float32)
        return InferenceResult([output], 3.0)


def png(reconstructed):
    buffer = io.BytesIO()
    Image.frombytes("RGB", (reconstructed.width, reconstructed.height), reconstructed.rgb).save(
        buffer, format="PNG"
    )
    return EncodedImage(buffer.getvalue(), ".png")


def setup(tmp_path: Path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    chosen = tmp_path / "chosen-for-this-run"
    chosen.mkdir()
    source = inputs / "night.jpg"
    Image.new("RGB", (4, 3), (10, 20, 30)).save(source)
    prepared = prepare_low_light_input(validate_low_light_workspace(inputs, chosen), source)
    return inputs, chosen, prepared


def run(tmp_path, folder=None, **options):
    inputs, chosen, prepared = setup(tmp_path)
    executor = FakeExecutor()
    result = enhance_to_folder(
        executor=executor,
        model_path="model.param",
        prepared=prepared,
        input_folder=inputs,
        output_folder=folder or chosen,
        encode=options.pop("encode", png),
        **options,
    )
    return result, executor, inputs, chosen


def test_the_image_lands_in_the_folder_chosen_for_this_run(tmp_path):
    result, executor, inputs, chosen = run(tmp_path)

    assert result.path == chosen.resolve() / "night.png"
    assert Image.open(result.path).size == (4, 3)
    assert result.document()["outputPath"] == str(result.path)
    assert result.document()["cpuFallback"] is False
    assert result.document()["encodedBytes"] == result.path.stat().st_size
    assert executor.calls == 1
    assert [entry.name for entry in inputs.iterdir()] == ["night.jpg"]


def test_two_runs_can_choose_two_folders(tmp_path):
    inputs, first, prepared = setup(tmp_path)
    second = tmp_path / "second"
    second.mkdir()
    for folder in (first, second):
        enhance_to_folder(
            executor=FakeExecutor(),
            model_path="model.param",
            prepared=prepared,
            input_folder=inputs,
            output_folder=folder,
            encode=png,
        )
    assert (first / "night.png").exists() and (second / "night.png").exists()


def test_an_existing_file_is_never_overwritten(tmp_path):
    inputs, chosen, prepared = setup(tmp_path)
    existing = chosen / "night.png"
    existing.write_bytes(b"somebody's earlier result")

    with pytest.raises(LowLightWorkspaceError) as excinfo:
        enhance_to_folder(
            executor=FakeExecutor(),
            model_path="model.param",
            prepared=prepared,
            input_folder=inputs,
            output_folder=chosen,
            encode=png,
        )

    assert excinfo.value.code == "output-exists"
    assert existing.read_bytes() == b"somebody's earlier result"
    assert [entry.name for entry in chosen.iterdir()] == ["night.png"]


def test_the_output_folder_must_be_disjoint_and_the_gpu_is_not_touched_first(tmp_path):
    inputs, _chosen, prepared = setup(tmp_path)
    executor = FakeExecutor()

    with pytest.raises(LowLightWorkspaceError) as excinfo:
        enhance_to_folder(
            executor=executor,
            model_path="model.param",
            prepared=prepared,
            input_folder=inputs,
            output_folder=inputs,
            encode=png,
        )

    assert excinfo.value.code == "folders-overlap"
    assert executor.calls == 0


def test_progress_names_every_stage_in_order(tmp_path):
    seen: list[LowLightProgress] = []
    run(tmp_path, progress=seen.append)

    assert [item.stage for item in seen] == list(STAGES)
    assert [(item.step, item.steps) for item in seen] == [(1, 3), (2, 3), (3, 3)]


@pytest.mark.parametrize("stage_index", [0, 1, 2])
def test_a_cancelled_run_leaves_nothing_in_the_folder(tmp_path, stage_index):
    asked = []

    def cancelled():
        asked.append(1)
        return len(asked) == stage_index + 1

    inputs, chosen, prepared = setup(tmp_path)
    with pytest.raises(LowLightWorkspaceError) as excinfo:
        enhance_to_folder(
            executor=FakeExecutor(),
            model_path="model.param",
            prepared=prepared,
            input_folder=inputs,
            output_folder=chosen,
            encode=png,
            cancelled=cancelled,
        )

    assert excinfo.value.code == "cancelled"
    assert list(chosen.iterdir()) == []


def test_a_failing_encoder_leaves_nothing_and_a_bad_one_is_refused(tmp_path):
    def broken(_reconstructed):
        raise RuntimeError("codec fell over")

    inputs, chosen, prepared = setup(tmp_path)
    kwargs = {
        "executor": FakeExecutor(),
        "model_path": "model.param",
        "prepared": prepared,
        "input_folder": inputs,
        "output_folder": chosen,
    }
    with pytest.raises(RuntimeError, match="codec"):
        enhance_to_folder(**kwargs, encode=broken)
    for bad in (lambda _r: b"raw", lambda _r: EncodedImage(b"x", "png")):
        with pytest.raises(LowLightWorkspaceError) as excinfo:
            enhance_to_folder(**kwargs, encode=bad)
        assert excinfo.value.code == "output-invalid"
    assert list(chosen.iterdir()) == []
