"""Fixed, local 20/all-layer vision experiment; no service settings are changed.

Run from the repository root with .venv/bin/python. The temporary directory
owns images and the lease file. Each native adapter is released before the
next load. After release, the global native logger is reset while the adapter
still owns its callback, ending llama.cpp's borrow before Python can reclaim
it. No decode runs concurrently with release. The experiment has three fixed input images;
outputs retain the production model's own stop/context limits.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from omnitensor_media_transcription import models

from omnitensor.plugins.media_transcription import VisualFrame
from omnitensor.sdk import CancellationController

RESULT_ROOT = Path(__file__).resolve().parent
ARTIFACT_ROOT = Path.home() / ".local/share/omnitensor/artifacts"
VISION_ROOT = ARTIFACT_ROOT / "qwen3-5-9b-q4-k-m/1.0.0"
MEMORY_ROOT = Path("/sys/class/drm/card1/device")


def fixtures(directory):
    cases = []
    for name, lines, turns in (
        ("upright", ("Vulkan 1234",), 0),
        ("invoice", ("Invoice EUR 4235", "Due 2026-09-30"), 0),
        ("rotated", ("Meeting 14:00",), 1),
    ):
        image = np.full((180, 760, 3), 255, dtype=np.uint8)
        for row, line in enumerate(lines):
            cv2.putText(image, line, (30, 65 + row * 65), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
        path = directory / f"{name}.png"
        if not cv2.imwrite(str(path), np.rot90(image, turns).copy()):
            raise OSError("could not write experiment fixture")
        cases.append((name, path, " ".join(lines)))
    return cases


def memory():
    return {
        name: int((MEMORY_ROOT / name).read_text())
        for name in ("mem_info_vram_used", "mem_info_gtt_used")
    }


def load(adapter):
    started = time.perf_counter()
    with patch.object(models, "_OFFLOAD", wraps=models._OFFLOAD) as observed:
        adapter._ensure_loaded()
        logs = observed.search.call_args.args[0]
    counts = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers", logs)
    device = re.search(r"using device Vulkan\d+ \((.+)\) \([0-9a-fA-F:.]+\)", logs)
    assert counts is not None and device is not None
    return {
        "seconds": time.perf_counter() - started,
        "offloaded": int(counts[1]),
        "total": int(counts[2]),
        "device": device[1],
        "loadedSystemMemoryBytes": memory(),
    }


def measure(adapter, cases):
    results = []
    for name, path, expected in cases:
        started = time.perf_counter()
        answer = adapter._transcribe_sync(VisualFrame(path, None), CancellationController())
        result = {
            "case": name,
            "seconds": time.perf_counter() - started,
            "expected": expected,
            "correct": " ".join(answer.visible_text.split()) == expected,
            "answer": asdict(answer),
            "observedSystemMemoryBytes": memory(),
        }
        results.append(result)
        print(json.dumps(result), flush=True)
    return results


def main():
    result_path = RESULT_ROOT / "vision.json"
    results = []
    # The card is the policy's, resolved by the transcriber itself (OMNI-0686):
    # never an index or a product name typed here.
    with tempfile.TemporaryDirectory(prefix="omnitensor-layer-vision-") as temporary:
        directory = Path(temporary)
        cases = fixtures(directory)
        lease_path = directory / "accelerator.lease"
        lease_path.touch()
        for layers in (-1, 20):
            os.environ["OMNITENSOR_GPU_LAYERS"] = str(layers)
            adapter = models.QwenVulkanVisualTranscriber(
                VISION_ROOT / "model.gguf",
                VISION_ROOT / "mmproj.gguf",
                models.VulkanLease(lease_path),
            )
            try:
                loaded = load(adapter)
                expected = loaded["total"] if layers == -1 else min(layers, loaded["total"])
                assert loaded["offloaded"] == expected
                print(json.dumps({"requestedLayers": layers, "load": loaded}), flush=True)
                outcomes = measure(adapter, cases)
                results.append({"requestedLayers": layers, "load": loaded, "cases": outcomes})
            finally:
                adapter._release_sync()
                from llama_cpp import llama_cpp  # noqa: PLC0415 - close the native callback borrow

                llama_cpp.llama_log_set(llama_cpp.llama_log_callback(), None)
                assert adapter._llama is None
                assert adapter._handler is None
                assert adapter._lease_stream is None
                result_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"results: {result_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
