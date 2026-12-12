"""Produce a portable model from verified local sources and a reviewed holdout."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from ..atomicio import read_bytes_bounded
from ..registry import validate_document
from ..storelock import store_lock
from .recipe_registry import bundled_model_recipe_root
from .source_embeddings import produce_embeddings

MAX_REQUEST_BYTES = 16 * 1024 * 1024
PRODUCERS = dict.fromkeys(("all-minilm-l6-v2", "bge-small-en-v1-5"), produce_embeddings)


def produce(request_path: Path, source_root: Path, output: Path):
    # The validated document and the report identity come from the same read.
    raw = read_bytes_bounded(request_path, MAX_REQUEST_BYTES)
    request = json.loads(raw)
    if validate_document("source-producer-request.schema.json", request):
        raise ValueError("invalid version 1 source producer request")
    recipe_id = request["recipeId"]
    recipe = bundled_model_recipe_root() / f"{recipe_id}.json"
    with store_lock(output, ".source-production.lock"):
        return PRODUCERS[recipe_id](
            recipe, source_root, output, request, hashlib.sha256(raw).hexdigest()
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = produce(args.request, args.source_root, args.output)
    except (OSError, ValueError, RuntimeError, ImportError, RecursionError) as error:
        print(f"source production failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"model": str(result.model_path), "report": str(result.report_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
