"""Produce a portable model from verified local sources and a reviewed holdout."""

import argparse
import json
import sys
from pathlib import Path

from ..storelock import store_lock
from .recipe_registry import bundled_model_recipe_root
from .source_embeddings import produce_embeddings
from .source_forecasts import produce_forecast
from .source_images import produce_clip, produce_retinex
from .source_request import SourceRequest

PRODUCERS = dict.fromkeys(("all-minilm-l6-v2", "bge-small-en-v1-5"), produce_embeddings)
PRODUCERS.update({"clip-vit-b-32-image": produce_clip, "retinexformer-lol-v1": produce_retinex})
PRODUCERS.update(
    dict.fromkeys(("amazon-chronos-bolt-tiny", "ibm-granite-ttm-r2"), produce_forecast)
)


def produce(request_path: Path, source_root: Path, output: Path):
    request = SourceRequest.load(request_path)
    recipe_id = request.document["recipeId"]
    recipe = bundled_model_recipe_root() / f"{recipe_id}.json"
    with store_lock(output, ".source-production.lock"):
        return PRODUCERS[recipe_id](recipe, source_root, output, request)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = produce(args.request, args.source_root, args.output)
    except Exception as error:  # noqa: BLE001 - native exporter exceptions vary by backend
        print(f"source production failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"model": str(result.model_path), "report": str(result.report_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
