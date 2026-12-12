"""One verified offline request and the directory that owns its fixture files."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ..atomicio import read_bytes_bounded
from ..registry import validate_document

MAX_REQUEST_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class SourceRequest:
    document: dict
    directory: Path
    sha256: str

    @classmethod
    def load(cls, path: Path):
        raw = read_bytes_bounded(path, MAX_REQUEST_BYTES)
        document = json.loads(raw)
        if validate_document("source-producer-request.schema.json", document):
            raise ValueError("invalid version 1 source producer request")
        return cls(document, path.parent.resolve(), hashlib.sha256(raw).hexdigest())
