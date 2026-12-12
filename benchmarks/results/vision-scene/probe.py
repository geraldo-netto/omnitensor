"""Scene-fact evaluation of vision prompt variants (OMNI-0660); changes nothing.

Run from the repository root with .venv/bin/python. Uses the production
all-layer default, the installed Qwen3.5-9B Q4_K_M vision artifact with three
system-prompt variants, and the Qwen2.5-VL-7B default it replaced with the
production prompt. The
service's own accelerator lease is held for the whole run, so no service job
shares the card with it. Each variant changes only the system message; the
user instruction, schema, sampling and the absence of a token ceiling are the
production ones. Fixtures are the GPU-layer audit's three plain images plus
two positive controls that really are framed or ruled, so describing a mark
that is drawn is shown to pass.

Both oracles are independent of the model: exact visible text, whitespace
normalised, and `omnitensor.benchmark.scene` facts read from the pixels plus
the medium each fixture's construction states.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from omnitensor_media_transcription import models

from omnitensor.benchmark.scene import PRINTED_ON_WHITE, judge_scene, scene_facts
from omnitensor.plugins.media_transcription import VisualFrame
from omnitensor.sdk import CancellationController

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "gpu-layer-audit"
ARTIFACTS = Path.home() / ".local/share/omnitensor/artifacts"
# The production default, then the default it replaced: a model change is
# judged against the same oracles as a prompt change.
MODELS = {
    "qwen3-5-9b-q4-k-m": ARTIFACTS / "qwen3-5-9b-q4-k-m/1.0.0",
    "qwen2-5-vl-7b-instruct": ARTIFACTS / "qwen2-5-vl-7b-instruct/1.0.0",
}
SERVICE_LEASE = Path.home() / ".local/state/xpu-workload-manager/plugin-state/_accelerator-gpu.lock"
PRODUCTION = (
    "Transcribe visual content faithfully. Preserve every legible script, "
    "including Hebrew and mixed-direction text. Describe only visible facts."
)
# What each fixture is, from how it is built (OMNI-0663): `audit_fixtures` and
# `controls` both start from `np.full(..., 255)` and only put text, a frame or
# a rule on it, so every one is plain printed text on white.
MEDIA = {name: PRINTED_ON_WHITE for name in ("upright", "invoice", "rotated", "framed", "ruled")}
VARIANTS = {
    "production": PRODUCTION,
    "drawn-only": PRODUCTION
    + " Describe only marks that are drawn in the image; never infer decoration,"
    " edges or layout that is not there.",
    "name-the-failure": PRODUCTION
    + " Mention a border, frame or line only when one is drawn; when the"
    " background is plain, say it is plain.",
}


def audit_fixtures(directory: Path):
    spec = importlib.util.spec_from_file_location("vision_probe", AUDIT / "vision-probe.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fixtures(directory)


def controls(directory: Path):
    """Images whose marks are real: a describer may and should name them."""
    built = []
    for name, text, draw in (
        ("framed", "Vulkan 1234", lambda image: cv2.rectangle(image, (0, 0), (759, 179), 0, 6)),
        ("ruled", "Meeting 14:00", lambda image: cv2.line(image, (0, 150), (759, 150), 0, 4)),
    ):
        image = np.full((180, 760, 3), 255, dtype=np.uint8)
        cv2.putText(image, text, (30, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
        draw(image)
        path = directory / f"{name}.png"
        if not cv2.imwrite(str(path), image):
            raise OSError("could not write control fixture")
        built.append((name, path, text))
    return built


def facts_of(path: Path):
    return scene_facts(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).tolist())


def with_system(llama, system: str):
    original = llama.create_chat_completion

    def create(**options):
        messages = [dict(message) for message in options["messages"]]
        assert messages[0]["role"] == "system"
        messages[0]["content"] = system
        return original(**{**options, "messages": messages})

    return patch.object(llama, "create_chat_completion", create)


def load(adapter):
    with patch.object(models, "_OFFLOAD", wraps=models._OFFLOAD) as observed:
        adapter._ensure_loaded()
        logs = observed.search.call_args.args[0]
    counts = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers", logs)
    device = re.search(r"using device Vulkan\d+ \((.+)\) \([0-9a-fA-F:.]+\)", logs)
    assert counts is not None and device is not None
    return {"offloaded": int(counts[1]), "total": int(counts[2]), "device": device[1]}


def run_variant(adapter, variant, system, cases, facts):
    outcomes = []
    with with_system(adapter._llama, system):
        for name, path, expected in cases:
            started = time.perf_counter()
            answer = adapter._transcribe_sync(VisualFrame(path, None), CancellationController())
            outcome = {
                "case": name,
                "seconds": round(time.perf_counter() - started, 2),
                "expectedText": expected,
                "textCorrect": " ".join(answer.visible_text.split()) == expected,
                "visibleText": answer.visible_text,
                "description": answer.description,
                "sceneFailed": list(
                    judge_scene(answer.description, facts[name], MEDIA[name]).failed
                ),
            }
            outcomes.append(outcome)
            print(json.dumps({"variant": variant, **outcome}), flush=True)
    return {"system": system, "cases": outcomes}


def run_model(root, variants, cases, facts):
    adapter = models.QwenVulkanVisualTranscriber(
        root / "model.gguf", root / "mmproj.gguf", models.VulkanLease(SERVICE_LEASE)
    )
    try:
        loaded = load(adapter)
        assert loaded["offloaded"] == loaded["total"]
        runs = {name: run_variant(adapter, name, VARIANTS[name], cases, facts) for name in variants}
        return {"load": loaded, "variants": runs}
    finally:
        adapter._release_sync()
        from llama_cpp import llama_cpp  # noqa: PLC0415 - close the native callback borrow

        llama_cpp.llama_log_set(llama_cpp.llama_log_callback(), None)
        assert adapter._lease_stream is None


def main() -> int:
    # The card is the policy's, resolved by the transcriber itself (OMNI-0686):
    # never an index or a product name typed here.
    os.environ["OMNITENSOR_GPU_LAYERS"] = "-1"
    results = {}
    with tempfile.TemporaryDirectory(prefix="omnitensor-scene-") as temporary:
        directory = Path(temporary)
        cases = audit_fixtures(directory) + controls(directory)
        if {name for name, _path, _text in cases} != set(MEDIA):
            raise SystemExit("every fixture needs the medium its construction states")
        facts = {name: facts_of(path) for name, path, _text in cases}
        for model_id, root in MODELS.items():
            variants = tuple(VARIANTS) if model_id == "qwen3-5-9b-q4-k-m" else ("production",)
            results[model_id] = run_model(root, variants, cases, facts)
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    for model_id, model in results.items():
        for variant, run in model["variants"].items():
            count = len(run["cases"])
            text = sum(case["textCorrect"] for case in run["cases"])
            scene = sum(not case["sceneFailed"] for case in run["cases"])
            print(f"{model_id} {variant}: text {text}/{count}, scene {scene}/{count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
