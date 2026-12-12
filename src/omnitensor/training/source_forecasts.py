"""Offline scalar exports of pinned Chronos Bolt and Granite TinyTimeMixer models."""

from functools import partial

from omnitensor.forecasting import fit_forecaster

from .foundation_forecast_production import (
    FORECAST_CONTEXT_WIDTH,
    MAX_FORECAST_SAMPLES,
    MIN_FORECAST_SAMPLES,
    ForecastHoldout,
    TorchFoundationForecastOnnxExporter,
    produce_foundation_forecast,
    select_median_quantile,
    select_point_forecast,
)

LINEAR_LAGS = 8


class LinearBaseline:
    def __init__(self, values):
        contexts = [values[end - LINEAR_LAGS : end] for end in range(LINEAR_LAGS, len(values))]
        self._model = fit_forecaster(contexts, values[LINEAR_LAGS:], ("observed",), LINEAR_LAGS)

    def predict(self, context):
        return self._model.predict(context[-LINEAR_LAGS:])


def forecast_holdout(request):
    data = request.document["holdout"]
    samples = data["samples"]
    start = data["evaluationStart"]
    if not MIN_FORECAST_SAMPLES <= len(samples) - start <= MAX_FORECAST_SAMPLES:
        raise ValueError("forecast evaluation split must leave 32..512 targets")
    times = tuple(sample["atMs"] for sample in samples)
    step = times[1] - times[0]
    if step <= 0 or any(b - a != step for a, b in zip(times, times[1:], strict=False)):
        raise ValueError("forecast samples must have a fixed positive interval")
    values = tuple(sample["value"] for sample in samples)
    contexts = tuple(
        values[end - FORECAST_CONTEXT_WIDTH : end] for end in range(start, len(values))
    )
    holdout = ForecastHoldout(contexts, values[start:], times[start:], request.sha256)
    return holdout, LinearBaseline(values[:start])


def _load_chronos(source):
    from chronos.chronos_bolt import ChronosBoltModelForForecasting  # noqa: PLC0415

    return ChronosBoltModelForForecasting.from_pretrained(
        source.root, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()


def _load_granite(source):
    import torch  # noqa: PLC0415
    from tsfm_public.models.tinytimemixer.modeling_tinytimemixer import (  # noqa: PLC0415
        TinyTimeMixerForPrediction,
    )

    class UnivariateTinyTimeMixer(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, context):
            return self.model(past_values=context.unsqueeze(-1))

    model = TinyTimeMixerForPrediction.from_pretrained(
        source.root, local_files_only=True, use_safetensors=True
    )
    return UnivariateTinyTimeMixer(model).eval()


class SourceForecastRunner:
    def __init__(self, source, *, loader, selector):
        self._model = loader(source)
        self._output = source.recipe.producer["sourceOutputName"]
        self._selector = selector

    def predict(self, context):
        import torch  # noqa: PLC0415

        with torch.inference_mode():
            result = self._model(torch.tensor([context], dtype=torch.float32))
            return self._selector(getattr(result, self._output).tolist())


class PortableForecastRunner:
    def __init__(self, path):
        import onnxruntime  # noqa: PLC0415

        self._session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def predict(self, context):
        import numpy as np  # noqa: PLC0415

        tensor = np.asarray([context], dtype=np.float32)
        result = self._session.run(None, {"context": tensor})[0]
        if result.shape != (1, 1):
            raise ValueError("portable forecast must return a single scalar")
        return float(result[0, 0])


def produce_forecast(recipe, source_root, output, request):
    holdout, baseline = forecast_holdout(request)
    if request.document["recipeId"] == "amazon-chronos-bolt-tiny":
        loader, selector = _load_chronos, select_median_quantile
    else:
        loader, selector = _load_granite, select_point_forecast
    return produce_foundation_forecast(
        recipe,
        source_root,
        output,
        holdout,
        partial(SourceForecastRunner, loader=loader, selector=selector),
        PortableForecastRunner,
        baseline,
        TorchFoundationForecastOnnxExporter(loader),
    )
