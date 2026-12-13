"""Declared artifacts read in place from the model library (owner decision 2026-12-13).

The service resolves a plugin's declared artifact from the verified artifact
store first, and from the library directories named by
`OMNITENSOR_MODEL_LIBRARY` when the store does not hold it, so a model a
person already keeps on another disk runs from there without being copied.
A library file serves a reference only when a catalogue in `generation-models/`
pins a model with that exact version and SHA-256, the file carries the
published filename and size, and its bytes hash to the pin.

Hashing reads every byte, and library models run to tens of gigabytes, so a
verified digest is remembered on disk, keyed by path, size, modification time
and inode: a restart trusts a file that has not changed since it was read, and
a file replaced underneath gets a new key and is read again.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path

from .atomicio import write_json_atomic
from .model_library import (
    CatalogueError,
    CatalogueFile,
    ModelLibraryError,
    catalogue_files,
    locate,
)
from .plugins.artifacts import ArtifactReference, ArtifactResolution
from .preparation import file_digest

_DIGESTS_VERSION = 1


class LibraryDigests:
    """SHA-256 of library files, remembered on disk by what identifies the bytes."""

    def __init__(self, path: Path, digest: Callable[[Path], str] = file_digest) -> None:
        self._path = Path(path)
        self._digest = digest
        self._known: dict[str, dict] | None = None

    def __call__(self, path: Path) -> str:
        status = path.stat()
        key = str(path)
        identity = {
            "size": status.st_size,
            "mtimeNs": status.st_mtime_ns,
            "inode": status.st_ino,
            "device": status.st_dev,
        }
        known = self._load()
        remembered = known.get(key)
        if remembered is not None and {k: remembered.get(k) for k in identity} == identity:
            return remembered["sha256"]
        sha256 = self._digest(path)
        known[key] = {**identity, "sha256": sha256}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(
            self._path,
            {"version": _DIGESTS_VERSION, "files": known},
            prefix=".library-digests-",
        )
        return sha256

    def _load(self) -> dict[str, dict]:
        if self._known is None:
            self._known = _read_digests(self._path)
        return self._known


def _read_digests(path: Path) -> dict[str, dict]:
    """The remembered digests, or none when the file is absent or not ours."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(document, dict) or document.get("version") != _DIGESTS_VERSION:
        return {}
    files = document.get("files")
    if not isinstance(files, dict):
        return {}
    return {
        key: value
        for key, value in files.items()
        if isinstance(key, str) and isinstance(value, dict) and isinstance(value.get("sha256"), str)
    }


class LibraryArtifacts:
    """Resolve a declared reference to a verified file in the library directories."""

    def __init__(
        self,
        roots: Sequence[Path],
        digests: Callable[[Path], str],
        *,
        catalogues: Path | None = None,
    ) -> None:
        self._roots = tuple(Path(root) for root in roots)
        self._digests = digests
        self._catalogues = catalogues

    def resolve(self, reference: ArtifactReference) -> ArtifactResolution:
        if not self._roots:
            return _missing("no model library is configured")
        try:
            pinned = self._pinned(reference)
        except CatalogueError as error:
            return _missing(f"the model catalogues cannot be read: {error}")
        if pinned is None:
            return _missing(
                f"no catalogue pins {reference.id}@{reference.version} with this sha256"
            )
        if reference.declared_companions:
            # A worker finds companions beside the model under the names the
            # manifest gives them; the library keeps each under its published
            # filename, so only the store can lay them out (OMNI-0724).
            return _missing(
                f"{reference.id} declares companions, which only the artifact store lays out"
            )
        return self._verified(pinned)

    def _pinned(self, reference: ArtifactReference) -> CatalogueFile | None:
        return next(
            (
                item
                for item in catalogue_files(self._catalogues)
                if item.role == "model"
                and item.sha256 == reference.sha256
                and item.version == reference.version
            ),
            None,
        )

    def _verified(self, pinned: CatalogueFile) -> ArtifactResolution:
        roots = tuple(root for root in self._roots if root.is_dir())
        if not roots:
            where = os.pathsep.join(map(str, self._roots))
            return _missing(f"no model library directory is reachable: {where}")
        try:
            (match,) = locate((pinned,), roots)
            for candidate in match.candidates:
                if self._digests(candidate) == pinned.sha256:
                    return ArtifactResolution(True, candidate, "", pinned.size_bytes)
        except (ModelLibraryError, OSError) as error:
            return _missing(f"the model library cannot be read: {error}")
        if match.candidates:
            return _missing(f"{pinned.filename} in the model library has another sha256")
        return _missing(f"{pinned.filename} is {match.state} in the model library")


def _missing(reason: str) -> ArtifactResolution:
    return ArtifactResolution(False, None, reason, 0)


__all__ = ["LibraryArtifacts", "LibraryDigests"]
