"""Offline image and time-series holdout boundaries for OMNI-0259."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image

from omnitensor.training import source_forecasts as forecasts
from omnitensor.training import source_images as images


def image_entry(path, color):
    with Image.new("RGB", (4, 2), color) as image:
        image.save(path)
    return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_image_digest_alias_cannot_inflate_the_holdout(tmp_path):
    entry = image_entry(tmp_path / "source.png", "red")
    alias = {**entry, "path": "alias.png"}
    with pytest.raises(ValueError, match="distinct image bytes"):
        images.ImageFixtures(tmp_path, [entry, alias], images.clip_pixels)


def test_image_fixture_rejects_replaced_bytes_and_outside_paths(tmp_path):
    entry = image_entry(tmp_path / "source.png", "red")
    fixtures = images.ImageFixtures(tmp_path, [entry], images.clip_pixels)
    image_entry(tmp_path / "source.png", "blue")
    with pytest.raises(ValueError, match="digest"):
        fixtures.tensor("source.png")
    for escape in ("../outside", str(tmp_path / "source.png")):
        with pytest.raises(ValueError, match="relative"):
            fixtures.tensor(escape)


def test_limited_image_rejects_oversize_or_conflicting_digest(tmp_path, monkeypatch):
    entry = image_entry(tmp_path / "source.png", "red")
    with pytest.raises(ValueError, match="conflicting"):
        images.ImageFixtures(tmp_path, [entry, {**entry, "sha256": "0" * 64}], images.clip_pixels)
    monkeypatch.setattr(images, "MAX_IMAGE_EDGE", 2)
    fixtures = images.ImageFixtures(tmp_path, [entry], images.clip_pixels)
    with pytest.raises(ValueError, match="dimension"):
        fixtures.tensor(entry["path"])


def test_enhancement_and_clip_decode_pinned_rgb(tmp_path):
    entry = image_entry(tmp_path / "source.png", (255, 0, 0))
    fixtures = images.ImageFixtures(tmp_path, [entry], images.enhancement_pixels)
    pixels = fixtures.tensor(entry["path"])
    assert pixels.shape == (1, 3, 256, 256)
    assert np.all(pixels[0, 0] == 1) and np.all(pixels[0, 1:] == 0)
    assert np.array_equal(fixtures.load(entry["path"]), pixels.ravel())
    clip = images.ImageFixtures(tmp_path, [entry], images.clip_pixels).tensor(entry["path"])
    assert clip.shape == (1, 3, 224, 224)
    assert clip[0, 0].mean() == pytest.approx((1 - 0.48145466) / 0.26862954, rel=1e-5)


def test_image_runners_use_the_same_reviewed_tensor(tmp_path):
    import torch
    from onnx import TensorProto, helper, save_model

    tensor = np.array([[-1.0, 2.0]], dtype=np.float32)
    fixtures = SimpleNamespace(tensor=lambda _: tensor)

    def loader(_):
        return torch.nn.Identity()

    assert images.TorchImageRunner(None, fixtures=fixtures, loader=loader).embed_image(
        "sample"
    ) == [-1, 2]
    assert images.TorchImageRunner(None, fixtures=fixtures, loader=loader, clamp=True).enhance(
        "sample"
    ) == [0, 1]

    def contract(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2])

    graph = helper.make_graph(
        [helper.make_node("Identity", ["image"], ["result"])],
        "image",
        [contract("image")],
        [contract("result")],
    )
    path = tmp_path / "image.onnx"
    save_model(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path
    )
    assert images.OnnxImageRunner(path, fixtures=fixtures).embed_image("sample") == [-1, 2]


def forecast_request(start=512):
    samples = [{"atMs": 1 + 10 * i, "value": float(i % 11)} for i in range(544)]
    return SimpleNamespace(
        document={"holdout": {"samples": samples, "evaluationStart": start}}, sha256="f" * 64
    )


@given(st.one_of(st.integers(min_value=0, max_value=30), st.integers(min_value=513, max_value=800)))
def test_forecast_split_rejects_invalid_target_count(start):
    with pytest.raises(ValueError, match="split"):
        forecasts.forecast_holdout(forecast_request(start))


@pytest.mark.parametrize("at", [9, 21, 1000])
def test_forecast_rejects_irregular_intervals(at):
    request = forecast_request()
    request.document["holdout"]["samples"][1]["atMs"] = at
    with pytest.raises(ValueError, match="interval"):
        forecasts.forecast_holdout(request)


def test_chronological_baseline_cannot_train_on_held_out_targets():
    request = forecast_request()
    original, baseline = forecasts.forecast_holdout(request)
    request.document["holdout"]["samples"][512]["value"] = 9999
    changed, refit = forecasts.forecast_holdout(request)
    assert original.contexts[0] == changed.contexts[0]
    assert original.targets[0] != changed.targets[0]
    assert baseline.predict(original.contexts[0]) == refit.predict(changed.contexts[0])
    assert changed.contexts[1][-1] == changed.targets[0]


@pytest.mark.parametrize("recipe_id", ["amazon-chronos-bolt-tiny", "ibm-granite-ttm-r2"])
def test_forecast_wiring_uses_recipe_loader_and_scalar(recipe_id, monkeypatch, tmp_path):
    import sys

    import torch

    class Candidate(torch.nn.Module):
        def forward(self, context=None, past_values=None):
            if context is not None:
                values = context[:, :9].reshape(1, 9, 1).expand(1, 9, 64)
                return SimpleNamespace(quantile_preds=values)
            assert tuple(past_values.shape) == (1, 512, 1)
            return SimpleNamespace(prediction_outputs=past_values[:, :96, :])

    def from_pretrained(root, **kwargs):
        assert root == tmp_path
        assert kwargs["local_files_only"] and kwargs["use_safetensors"]
        if recipe_id.startswith("amazon"):
            assert kwargs["attn_implementation"] == "eager"
        return Candidate()

    loader = SimpleNamespace(from_pretrained=from_pretrained)
    monkeypatch.setitem(
        sys.modules, "chronos.chronos_bolt", SimpleNamespace(ChronosBoltModelForForecasting=loader)
    )
    monkeypatch.setitem(
        sys.modules,
        "tsfm_public.models.tinytimemixer.modeling_tinytimemixer",
        SimpleNamespace(TinyTimeMixerForPrediction=loader),
    )
    output_name = "quantile_preds" if recipe_id.startswith("amazon") else "prediction_outputs"
    source = SimpleNamespace(
        root=tmp_path, recipe=SimpleNamespace(producer={"sourceOutputName": output_name})
    )
    request = forecast_request()
    request.document["recipeId"] = recipe_id

    def inspect(recipe, root, output, holdout, factory, portable, baseline, exporter):
        runner = factory(source)
        expected = 4 if output_name == "quantile_preds" else 0
        assert runner.predict(holdout.contexts[0]) == expected
        assert portable is forecasts.PortableForecastRunner
        return recipe

    monkeypatch.setattr(forecasts, "produce_foundation_forecast", inspect)
    assert forecasts.produce_forecast(recipe_id, tmp_path, tmp_path, request) == recipe_id


@pytest.mark.parametrize("width", [1, 2])
def test_portable_forecast_requires_one_scalar(tmp_path, width):
    from onnx import TensorProto, helper, save_model

    x = helper.make_tensor_value_info("context", TensorProto.FLOAT, [1, 512])
    y = helper.make_tensor_value_info("forecast", TensorProto.FLOAT, [1, width])
    tensor = helper.make_tensor("v", TensorProto.FLOAT, [1, width], [3] * width)
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["forecast"], value=tensor)], "result", [x], [y]
    )
    path = tmp_path / "model.onnx"
    save_model(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path
    )
    runner = forecasts.PortableForecastRunner(path)
    if width == 1:
        assert runner.predict((0.0,) * 512) == 3.0
    else:
        with pytest.raises(ValueError, match="single scalar"):
            runner.predict((0.0,) * 512)


def test_image_producers_keep_source_and_target_fixtures_separate(monkeypatch, tmp_path):
    def entry(i):
        return {"path": f"{i}.png", "sha256": f"{i:064x}"}

    entries = [entry(i) for i in range(10)]
    request = SimpleNamespace(
        directory=tmp_path,
        sha256="f" * 64,
        document={
            "licenseId": "CC0-1.0",
            "holdout": {"images": entries, "labelEmbeddings": [[1.0] * 512, [0.5] * 512]},
        },
    )
    monkeypatch.setattr(images, "produce_clip_source", lambda *args: args)
    _, _, _, holdout, source, portable = images.produce_clip(None, None, None, request)
    assert holdout.image_refs == tuple(e["path"] for e in entries)
    assert source.keywords["fixtures"] is portable.keywords["fixtures"]
    request.document["holdout"] = {
        "pairs": [{"input": entries[i], "target": entries[i + 1]} for i in range(4)]
    }
    monkeypatch.setattr(images, "produce_retinexformer_source", lambda *args: args)
    paths = (tmp_path / "recipe", tmp_path / "source", tmp_path / "output")
    recipe, root, output, holdout, source, portable, targets = images.produce_retinex(
        *paths, request
    )
    assert (recipe, root, output) == paths
    assert isinstance(source.keywords["loader"], images.PinnedRetinexformerLoader)
    assert isinstance(targets, images.ImageFixtures)
    assert isinstance(source.keywords["fixtures"], images.ImageFixtures)
    assert source.keywords["clamp"]
    assert source.keywords["fixtures"] is portable.keywords["fixtures"]
    assert targets is not source.keywords["fixtures"]
    assert holdout.input_refs == ("0.png", "1.png", "2.png", "3.png")
    assert holdout.target_refs == ("1.png", "2.png", "3.png", "4.png")


@pytest.mark.parametrize("factory", [forecasts.PortableForecastRunner, images.OnnxImageRunner])
def test_source_comparison_requests_cpu_onnx_explicitly(factory, tmp_path, monkeypatch):
    import onnxruntime

    calls = []

    def session(path, *, providers):
        calls.append((path, providers))
        return object()

    monkeypatch.setattr(onnxruntime, "InferenceSession", session)
    model = tmp_path / "portable.onnx"
    kwargs = {"fixtures": object()} if factory is images.OnnxImageRunner else {}
    factory(model, **kwargs)
    assert calls == [(str(model), ["CPUExecutionProvider"])]


def test_clip_crops_the_center_of_a_tall_image_before_normalizing():
    # The red borders fall outside the central square, exposing a stretched
    # whole-image resize or an off-centre crop despite a valid output shape.
    pixels = np.full((896, 448, 3), (255, 0, 0), dtype=np.uint8)
    pixels[224:672] = (0, 255, 0)
    with Image.fromarray(pixels) as image:
        result = images.clip_pixels(image)
    assert result.dtype == np.float32
    assert result.shape == (1, 3, 224, 224)
    np.testing.assert_allclose(result[0, :, 10, 10], (-1.79226, 2.07488, -1.48022), atol=0.0001)
    np.testing.assert_array_equal(result[0, :, 10, 10], result[0, :, 210, 210])
