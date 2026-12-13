"""Model files a person already has, found by what the catalogue pins.

A model library is a set of directories of upstream files exactly as they were
downloaded — `<any subdirectory>/<published filename>` — kept outside the
artifact store and never written to by this service. The catalogues in
`generation-models/` pin each model's published filename, size and SHA-256;
a library file counts as that model only when all three agree. A file with the
right name and other bytes is reported as wrong rather than used.

Where the library is, is machine configuration: `OMNITENSOR_MODEL_LIBRARY`
names its directories, separated by `:` like `PATH`, and nothing in the
shipped source does. The library feeds the commands that size, measure, and
install models (`probe_cli`, `bench_cli`, the installers, by path), and the
running service reads a declared model from it in place when the artifact
store does not hold that model (`library_artifacts`).

    omnitensor-model-library            # what the library holds, by catalogue id
    omnitensor-model-library --verify   # and whether the bytes are the pinned ones
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from omnitensor.preparation import file_digest

MODEL_LIBRARY_VARIABLE = "OMNITENSOR_MODEL_LIBRARY"

_PACKAGE_DIR = Path(__file__).resolve().parent
# Where `pyproject.toml` force-includes `generation-models` in the wheel.
PACKAGED_CATALOGUE_ROOT = _PACKAGE_DIR / "generation-models"
SOURCE_CATALOGUE_ROOT = _PACKAGE_DIR.parents[1] / "generation-models"
_HEX = frozenset("0123456789abcdef")


class CatalogueError(ValueError):
    """A catalogue that does not pin what a library lookup needs."""


class ModelLibraryError(LookupError):
    """A catalogued model the library cannot supply, and why."""


@dataclass(frozen=True, slots=True)
class CatalogueFile:
    """One pinned file of one catalogued model."""

    model_id: str
    version: str
    role: str
    filename: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class LibraryMatch:
    """Where a catalogued file sits in the library, judged by name and size.

    ``candidates`` are the files whose name and size agree; their bytes are
    not read here, so ``present`` is a claim about name and size only.
    """

    file: CatalogueFile
    state: str
    candidates: tuple[Path, ...]


def library_roots(environ: Mapping[str, str] | None = None) -> tuple[Path, ...]:
    """The configured library directories, in order; empty when this machine names none."""
    value = (os.environ if environ is None else environ).get(MODEL_LIBRARY_VARIABLE, "")
    return tuple(Path(part).expanduser() for part in value.split(os.pathsep) if part.strip())


def generation_models_root() -> Path:
    """The catalogue directory: the checkout's while there is one, else the wheel's."""
    return SOURCE_CATALOGUE_ROOT if SOURCE_CATALOGUE_ROOT.is_dir() else PACKAGED_CATALOGUE_ROOT


def catalogue_files(root: Path | None = None) -> tuple[CatalogueFile, ...]:
    """Every pinned file of every catalogue under ``root``, in file order."""
    directory = generation_models_root() if root is None else Path(root)
    files: list[CatalogueFile] = []
    owners: dict[str, str] = {}
    for path in sorted(directory.glob("*.json")):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise CatalogueError(f"{path.name}: cannot be read: {error}") from error
        found = files_of(document, path.name)
        model_id = found[0].model_id
        if model_id in owners:
            raise CatalogueError(f"{path.name} and {owners[model_id]} both catalogue {model_id}")
        owners[model_id] = path.name
        files.extend(found)
    return tuple(files)


def files_of(document: object, label: str) -> tuple[CatalogueFile, ...]:
    """The pinned files one catalogue document declares.

    A catalogue pins one ``source`` (the model) or several role-tagged
    ``sources`` (a model and its projector).
    """
    if not isinstance(document, dict):
        raise CatalogueError(f"{label}: a catalogue is an object")
    model_id = _text(document.get("id"), label, "id")
    version = _text(document.get("version"), label, "version")
    if "sources" in document:
        entries = document["sources"]
        if not isinstance(entries, list) or not entries:
            raise CatalogueError(f"{label}: sources must be a non-empty list")
    else:
        source = document.get("source")
        entries = [{**source, "role": "model"}] if isinstance(source, dict) else [source]
    return tuple(_file(model_id, version, entry, label) for entry in entries)


def _file(model_id: str, version: str, entry: object, label: str) -> CatalogueFile:
    if not isinstance(entry, dict):
        raise CatalogueError(f"{label}: a source is an object")
    filename = _text(entry.get("filename"), label, "filename")
    if Path(filename).name != filename or filename in {".", ".."}:
        raise CatalogueError(f"{label}: filename {filename!r} is a path, not a name")
    sha256 = _text(entry.get("sha256"), label, "sha256")
    if len(sha256) != 64 or set(sha256) - _HEX:
        raise CatalogueError(f"{label}: {filename} has no lowercase SHA-256")
    size = entry.get("sizeBytes")
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise CatalogueError(f"{label}: {filename} has no positive sizeBytes")
    role = _text(entry.get("role"), label, "role")
    return CatalogueFile(model_id, version, role, filename, sha256, size)


def _text(value: object, label: str, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise CatalogueError(f"{label}: {name} must be a non-empty string")
    return value


def _library_files(libraries: Sequence[Path]) -> dict[str, list[Path]]:
    """Every regular file under each library directory by name, hidden directories skipped.

    A downloader keeps unfinished parts in a hidden directory; those bytes are
    not a model yet, whatever they are called. Directories are searched in the
    order given, so the first one's copy of a file is the first candidate.
    """
    by_name: dict[str, list[Path]] = {}
    for library in map(Path, libraries):
        if not library.is_dir():
            raise ModelLibraryError(f"model library {library} is not a directory")
        for directory, subdirectories, names in os.walk(library):
            subdirectories[:] = sorted(name for name in subdirectories if not name.startswith("."))
            for name in sorted(names):
                path = Path(directory) / name
                if not name.startswith(".") and path.is_file():
                    by_name.setdefault(name, []).append(path)
    return by_name


def locate(files: Iterable[CatalogueFile], libraries: Sequence[Path]) -> tuple[LibraryMatch, ...]:
    """Judge every catalogued file against the library directories by name and size."""
    by_name = _library_files(libraries)
    return tuple(_match(item, by_name.get(item.filename, [])) for item in files)


def _match(item: CatalogueFile, named: Sequence[Path]) -> LibraryMatch:
    sized = tuple(path for path in named if path.stat().st_size == item.size_bytes)
    if sized:
        return LibraryMatch(item, "present", sized)
    return LibraryMatch(item, "size-differs" if named else "absent", ())


def verified_path(match: LibraryMatch, digest: Callable[[Path], str] = file_digest) -> Path | None:
    """The first candidate whose every byte is the pinned file, or None."""
    return next((path for path in match.candidates if digest(path) == match.file.sha256), None)


def library_model(
    model_id: str,
    libraries: Sequence[Path],
    catalogues: Path | None = None,
    *,
    digest: Callable[[Path], str] = file_digest,
) -> Path:
    """The library's copy of a catalogued model, read in full and verified."""
    models = [item for item in catalogue_files(catalogues) if item.model_id == model_id]
    model = next((item for item in models if item.role == "model"), None)
    if model is None:
        raise ModelLibraryError(f"no catalogue names {model_id}")
    (match,) = locate((model,), libraries)
    where = os.pathsep.join(map(str, libraries))
    if match.state != "present":
        raise ModelLibraryError(
            f"{model_id}: {model.filename} of {model.size_bytes} bytes is {match.state} in {where}"
        )
    path = verified_path(match, digest)
    if path is None:
        raise ModelLibraryError(
            f"{model_id}: {model.filename} in {where} does not have the pinned sha256"
        )
    return path


def library_models(
    libraries: Sequence[Path], catalogues: Path | None = None
) -> tuple[tuple[str, Path], ...]:
    """Catalogued language models the library holds, by name and size only."""
    models = (item for item in catalogue_files(catalogues) if item.role == "model")
    return tuple(
        (match.file.model_id, match.candidates[0])
        for match in locate(models, libraries)
        if match.candidates
    )


def _uncatalogued(files: Sequence[CatalogueFile], libraries: Sequence[Path]) -> tuple[Path, ...]:
    """Library files of a catalogued kind that no catalogue names."""
    suffixes = {Path(item.filename).suffix for item in files}
    named = {item.filename for item in files}
    return tuple(
        path
        for name, paths in sorted(_library_files(libraries).items())
        if name not in named and Path(name).suffix in suffixes
        for path in paths
    )


HEADINGS = ("catalogue id", "role", "file", "bytes", "state", "path")


def _rows(matches: Sequence[LibraryMatch], verify: bool) -> list[tuple[str, ...]]:
    rows = []
    for match in matches:
        state, where = match.state, (match.candidates[0] if match.candidates else None)
        if verify and match.candidates:
            where = verified_path(match)
            state = "verified" if where is not None else "digest-mismatch"
            where = where or match.candidates[0]
        item = match.file
        rows.append(
            (item.model_id, item.role, item.filename, str(item.size_bytes), state, str(where or ""))
        )
    return rows


def _table(rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(row[column]) for row in (HEADINGS, *rows)) for column in range(len(HEADINGS))]

    def line(row: Sequence[str]) -> str:
        return "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True))

    return "\n".join([line(HEADINGS), line(["-" * width for width in widths]), *map(line, rows)])


def parser() -> argparse.ArgumentParser:
    built = argparse.ArgumentParser(
        prog="omnitensor-model-library",
        description="Which catalogued model files the configured library holds. Reads only.",
    )
    built.add_argument(
        "--library",
        type=Path,
        action="append",
        default=None,
        help=f"a library directory; repeat for more (default: ${MODEL_LIBRARY_VARIABLE})",
    )
    built.add_argument("--catalogue", type=Path, default=None, help="catalogue directory")
    built.add_argument(
        "--verify",
        action="store_true",
        help="read every byte of every present file and compare its SHA-256",
    )
    return built


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    libraries = tuple(arguments.library or library_roots())
    if not libraries:
        print(
            f"no model library: set {MODEL_LIBRARY_VARIABLE} or pass --library",
            file=sys.stderr,
        )
        return 2
    try:
        files = catalogue_files(arguments.catalogue)
        matches = locate(files, libraries)
        stray = _uncatalogued(files, libraries)
    except (CatalogueError, ModelLibraryError) as error:
        print(error)
        return 1
    rows = _rows(matches, arguments.verify)
    print(_table(rows))
    if stray:
        print()
        print("in the library but named by no catalogue (not usable until catalogued):")
        for path in stray:
            print(f"  {path}")
    return 1 if any(row[4] == "digest-mismatch" for row in rows) else 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
