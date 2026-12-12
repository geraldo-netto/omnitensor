"""Offline source and ONNX runners for checksum-bound image holdouts."""

import hashlib
from functools import partial
from io import BytesIO
from pathlib import Path

from ..atomicio import read_bytes_bounded
from .clip_production import (
    CLIP_IMAGE_SIZE,
    MAX_IMAGE_EDGE,
    ClipHoldout,
    clip_resize_geometry,
    load_cpu_clip_visual,
    normalize_clip_rgb,
    produce_clip_source,
)
from .retinexformer_production import (
    RETINEXFORMER_IMAGE_SIZE,
    PinnedRetinexformerLoader,
    RetinexformerHoldout,
    produce_retinexformer_source,
)

MAX_IMAGE_BYTES = 64 * 1024 * 1024


class ImageFixtures:
    def __init__(self, directory, entries, preprocess):
        self._directory = directory
        self._hashes = {}
        self._preprocess = preprocess
        seen_digests = set()
        for entry in entries:
            previous = self._hashes.setdefault(entry["path"], entry["sha256"])
            if previous != entry["sha256"]:
                raise ValueError("one image path has conflicting digests")
            if entry["sha256"] in seen_digests:
                raise ValueError("holdout samples must have distinct image bytes")
            seen_digests.add(entry["sha256"])

    def tensor(self, reference):
        from PIL import Image  # noqa: PLC0415 - optional producer dependency

        path = (self._directory / reference).resolve()
        if Path(reference).is_absolute() or not path.is_relative_to(self._directory):
            raise ValueError("fixture path must be relative to the request directory")
        expected = self._hashes[reference]
        raw = read_bytes_bounded(path, MAX_IMAGE_BYTES)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("image digest differs from the reviewed fixture")
        with Image.open(BytesIO(raw)) as image:
            if max(image.size) > MAX_IMAGE_EDGE:
                raise ValueError("image exceeds the producer dimension limit")
            with image.convert("RGB") as rgb:
                return self._preprocess(rgb)

    def load(self, reference):
        return self.tensor(reference).ravel()


def clip_pixels(image):
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    width, height, left, top = clip_resize_geometry(*image.size)
    size = CLIP_IMAGE_SIZE
    scale_x, scale_y = image.width / width, image.height / height
    box = (left * scale_x, top * scale_y, (left + size) * scale_x, (top + size) * scale_y)
    with image.resize((size, size), Image.Resampling.BICUBIC, box=box) as crop:
        values = normalize_clip_rgb(crop.tobytes())
    return np.asarray(values, dtype=np.float32).reshape(1, 3, size, size)


def enhancement_pixels(image):
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    size = RETINEXFORMER_IMAGE_SIZE
    with image.resize((size, size), Image.Resampling.BICUBIC) as resized:
        pixels = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)
    return pixels.reshape(1, 3, size, size) / 255.0


class TorchImageRunner:
    def __init__(self, source, *, fixtures, loader, clamp=False):
        self._module = loader(source)
        self._fixtures = fixtures
        self._clamp = clamp

    def _infer(self, reference):
        import torch  # noqa: PLC0415

        with torch.inference_mode():
            tensor = torch.from_numpy(self._fixtures.tensor(reference))
            output = self._module(tensor)
            if self._clamp:
                output = output.clamp(0, 1)
            return output.float().ravel().tolist()

    embed_image = enhance = _infer


class OnnxImageRunner:
    def __init__(self, path, *, fixtures):
        import onnxruntime  # noqa: PLC0415

        self._session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._fixtures = fixtures

    def _infer(self, reference):
        tensor = self._fixtures.tensor(reference)
        return self._session.run(None, {"image": tensor})[0].ravel().tolist()

    embed_image = enhance = _infer


def produce_clip(recipe, source_root, output, request):
    data = request.document["holdout"]
    fixtures = ImageFixtures(request.directory, data["images"], clip_pixels)
    holdout = ClipHoldout(
        tuple(entry["path"] for entry in data["images"]),
        tuple(tuple(vector) for vector in data["labelEmbeddings"]),
        request.document["licenseId"],
        request.sha256,
    )
    return produce_clip_source(
        recipe,
        source_root,
        output,
        holdout,
        partial(TorchImageRunner, fixtures=fixtures, loader=load_cpu_clip_visual),
        partial(OnnxImageRunner, fixtures=fixtures),
    )


def produce_retinex(recipe, source_root, output, request):
    pairs = request.document["holdout"]["pairs"]
    fixtures = ImageFixtures(request.directory, (p["input"] for p in pairs), enhancement_pixels)
    targets = ImageFixtures(request.directory, (p["target"] for p in pairs), enhancement_pixels)
    holdout = RetinexformerHoldout(
        tuple(pair["input"]["path"] for pair in pairs),
        tuple(pair["target"]["path"] for pair in pairs),
        request.document["licenseId"],
        request.sha256,
    )
    return produce_retinexformer_source(
        recipe,
        source_root,
        output,
        holdout,
        partial(
            TorchImageRunner, fixtures=fixtures, loader=PinnedRetinexformerLoader(), clamp=True
        ),
        partial(OnnxImageRunner, fixtures=fixtures),
        targets,
    )
