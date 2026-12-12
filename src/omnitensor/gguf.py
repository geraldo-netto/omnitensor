"""Read a GGUF file's declared shape without loading it.

Full-offload estimates need the file size and the KV geometry of the layers
that retain tokens. The header declares the head counts, dimensions and
attention layout without requiring an accelerator allocation.

So this reads the header and stops. It never touches tensor data, refuses a
file whose header is not plausibly a header, and is bounded everywhere a
length is read from the file itself: this parses bytes that arrived from
somewhere else, and a length field is the first thing to lie.

The format is the published GGUF v2/v3 layout: a magic, a version, two counts,
then that many key/value pairs, each a length-prefixed key, a type tag, and a
value of that type.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

# Nothing here needs more than the front of the file, and a header this large
# is a file that is not what it claims.
# Token vocabularies and merge tables live in this header, and for a modern
# tokenizer they are megabytes on their own.
MAX_HEADER_BYTES = 48 * 1024 * 1024
MAX_KEY_BYTES = 1024
MAX_STRING_BYTES = 64 * 1024
MAX_ENTRIES = 4096
MAX_ARRAY_ITEMS = 65_536

_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32 = 0, 1, 2, 3, 4, 5
_FLOAT32, _BOOL, _STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = 6, 7, 8, 9, 10, 11, 12

_FIXED = {
    _UINT8: ("<B", 1),
    _INT8: ("<b", 1),
    _UINT16: ("<H", 2),
    _INT16: ("<h", 2),
    _UINT32: ("<I", 4),
    _INT32: ("<i", 4),
    _FLOAT32: ("<f", 4),
    _BOOL: ("<?", 1),
    _UINT64: ("<Q", 8),
    _INT64: ("<q", 8),
    _FLOAT64: ("<d", 8),
}


@dataclass(frozen=True, slots=True)
class _Skipped:
    """An array too long to be worth holding: its shape, not its contents."""

    kind: int
    count: int


class GgufError(ValueError):
    """This file is not a GGUF file, or not one this can read."""


@dataclass(frozen=True, slots=True)
class ModelShape:
    """What a model's own header says about its size.

    ``file_bytes`` is what the weights occupy on a card once fully offloaded —
    the whole file for a full-offload estimate.
    """

    name: str
    architecture: str
    file_bytes: int
    full_elements_per_token: int
    window_elements_per_token: int = 0
    window_tokens: int = 0

    def cache_elements(self, context: int) -> int:
        return self.full_elements_per_token * context + self.window_elements_per_token * min(
            context, self.window_tokens
        )


def _integer(value: object, key: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise GgufError(f"GGUF file declares no usable {key}")
    return value


def _head_total(heads: int | list[int], blocks: int, period: int = 1) -> int:
    if isinstance(heads, int):
        return heads * (blocks // period)
    return sum(heads[period - 1 : blocks : period])


def _marked_heads(heads: int | list[int], mask: list, blocks: int, owned: int) -> int:
    if len(mask) != blocks or any(type(flag) is not bool for flag in mask):
        raise GgufError("invalid GGUF attention layer mask")
    if isinstance(heads, int):
        return heads * sum(mask[:owned])
    return sum(count for count, marked in zip(heads[:owned], mask[:owned], strict=True) if marked)


def _cached_heads(meta: dict, arch: str, heads: int | list[int], blocks: int) -> tuple[int, int]:
    """Total heads retaining full-context and sliding-window KV respectively."""
    if arch in ("qwen35", "qwen35moe", "qwen3next"):
        mask = meta.get("attention.recurrent_layers")
        if isinstance(mask, list):
            return _head_total(heads, blocks) - _marked_heads(heads, mask, blocks, blocks), 0
        period = _integer(meta.get("full_attention_interval", 4), "full_attention_interval")
        return _head_total(heads, blocks, period), 0
    shared = _integer(meta.get("attention.shared_kv_layers", 0), "shared_kv_layers", 0)
    if shared > blocks:
        raise GgufError("more shared KV layers than blocks")
    owned = blocks - shared
    total = _head_total(heads, owned)
    if "attention.sliding_window" not in meta:
        return total, 0
    pattern = meta.get("attention.sliding_window_pattern", 6 if arch == "gemma3" else None)
    if isinstance(pattern, list):
        sliding = _marked_heads(heads, pattern, blocks, owned)
        return total - sliding, sliding
    full = 0 if pattern is None else _head_total(heads, owned, _integer(pattern, "window pattern"))
    return full, total - full


def _kv_heads(meta: dict, blocks: int, fallback: int) -> int | list[int]:
    heads = meta.get("attention.head_count_kv", fallback)
    if isinstance(heads, list):
        if len(heads) != blocks:
            raise GgufError("KV head counts differ in length from block_count")
        return [_integer(value, "head_count_kv", 0) for value in heads]
    return _integer(heads, "head_count_kv")


def read_shape(path: Path | str) -> ModelShape:
    """The shape declared by the GGUF file at ``path``."""
    path = Path(path)
    metadata = read_metadata(path)
    architecture = str(metadata.get("general.architecture", "")).strip()
    if not architecture:
        raise GgufError("GGUF file declares no architecture")

    prefix = architecture + "."
    meta = {k[len(prefix) :]: v for k, v in metadata.items() if k.startswith(prefix)}
    blocks = _integer(meta.get("block_count"), "block_count")
    heads = _integer(meta.get("attention.head_count"), "head_count")
    dimension = _integer(meta.get("embedding_length"), "embedding_length") // heads
    full, sliding = _cached_heads(meta, architecture, _kv_heads(meta, blocks, heads), blocks)
    key = _integer(meta.get("attention.key_length", dimension), "key_length")
    value = _integer(meta.get("attention.value_length", dimension), "value_length")
    swa_key = _integer(meta.get("attention.key_length_swa", key), "key_length_swa")
    swa_value = _integer(meta.get("attention.value_length_swa", value), "value_length_swa")
    return ModelShape(
        name=str(metadata.get("general.name", path.stem))[:120],
        architecture=architecture,
        file_bytes=path.stat().st_size,
        full_elements_per_token=full * (key + value),
        window_elements_per_token=sliding * (swa_key + swa_value),
        window_tokens=_integer(meta["attention.sliding_window"], "sliding_window")
        if sliding
        else 0,
    )


def read_metadata(path: Path | str) -> dict:
    """Every metadata pair in the file's header, by key."""
    with Path(path).open("rb") as handle:
        header = handle.read(MAX_HEADER_BYTES)
    return _parse(header)


def _parse(header: bytes) -> dict:
    reader = _Reader(header)
    if reader.take(4) != MAGIC:
        raise GgufError("file does not begin with the GGUF magic")
    version = reader.unpack("<I", 4)
    if version not in SUPPORTED_VERSIONS:
        raise GgufError(f"unsupported GGUF version: {version}")
    reader.unpack("<Q", 8)  # tensor count, not needed here
    entries = reader.unpack("<Q", 8)
    if entries > MAX_ENTRIES:
        raise GgufError("GGUF header declares implausibly many entries")
    metadata: dict = {}
    for _index in range(entries):
        key = reader.string(MAX_KEY_BYTES)
        metadata[key] = reader.value()
    return metadata


class _Reader:
    """A cursor over the header that refuses to read past what it was given."""

    __slots__ = ("_at", "_data")

    def __init__(self, data: bytes):
        self._data = data
        self._at = 0

    def take(self, count: int) -> bytes:
        if count < 0 or self._at + count > len(self._data):
            raise GgufError("GGUF header ends inside a value")
        chunk = self._data[self._at : self._at + count]
        self._at += count
        return chunk

    def unpack(self, layout: str, size: int):
        return struct.unpack(layout, self.take(size))[0]

    def string(self, limit: int) -> str:
        length = self.unpack("<Q", 8)
        if length > limit:
            raise GgufError("GGUF header holds an implausibly long string")
        return self.take(length).decode("utf-8", "replace")

    def _skip(self, kind: int, count: int) -> None:
        if kind == _STRING:
            for _index in range(count):
                self.take(self.unpack("<Q", 8))
            return
        if kind == _ARRAY:
            for _index in range(count):
                self._array()
            return
        fixed = _FIXED.get(kind)
        if fixed is None:
            raise GgufError(f"unsupported GGUF value type: {kind}")
        self.take(fixed[1] * count)

    def value(self):
        kind = self.unpack("<I", 4)
        if kind == _STRING:
            return self.string(MAX_STRING_BYTES)
        if kind == _ARRAY:
            return self._array()
        fixed = _FIXED.get(kind)
        if fixed is None:
            raise GgufError(f"unsupported GGUF value type: {kind}")
        return self.unpack(*fixed)

    def _array(self):
        kind = self.unpack("<I", 4)
        count = self.unpack("<Q", 8)
        if count > MAX_ARRAY_ITEMS:
            # A token vocabulary, in every real file: hundreds of thousands of
            # strings that no question here is about. Stepped over rather than
            # refused — the entries after it are the ones being read for — and
            # reported as its shape so a caller sees that something was there.
            self._skip(kind, count)
            return _Skipped(kind, count)
        if kind == _STRING:
            return [self.string(MAX_STRING_BYTES) for _index in range(count)]
        if kind == _ARRAY:
            return [self._array() for _index in range(count)]
        fixed = _FIXED.get(kind)
        if fixed is None:
            raise GgufError(f"unsupported GGUF value type: {kind}")
        return [self.unpack(*fixed) for _index in range(count)]


__all__ = ["GgufError", "ModelShape", "read_metadata", "read_shape"]
