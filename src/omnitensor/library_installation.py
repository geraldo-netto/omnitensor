"""Install one chosen GGUF and its pinned projector from the local model library."""

import argparse
from pathlib import Path

from .model_library import (
    CatalogueError,
    ModelLibraryError,
    catalogue_files,
    library_roots,
    locate,
    verified_path,
)
from .plugins.artifact_installation import ArtifactInstallationError, ArtifactInstaller
from .plugins.artifacts import ArtifactReference


def install_library_model(model_id, libraries, store, catalogues=None):
    files = [item for item in catalogue_files(catalogues) if item.model_id == model_id]
    roles = {item.role: item for item in files}
    if set(roles) not in ({"model"}, {"model", "projector"}) or len(roles) != len(files):
        raise ModelLibraryError("expected one catalogued model with an optional projector")
    model = roles["model"]
    if not model.filename.lower().endswith(".gguf"):
        raise ModelLibraryError("this installer requires a GGUF model")
    paths = _verified_paths(files, libraries)
    projector = roles.get("projector")
    pins = (("mmproj.gguf", projector.sha256),) if projector else ()
    reference = ArtifactReference(model_id, model.version, "gguf", model.sha256, pins)
    companions = {"mmproj.gguf": paths["projector"]} if projector else {}
    return ArtifactInstaller(store).install(reference, paths["model"], companions=companions)


def _verified_paths(files, libraries):
    paths = {}
    for match in locate(files, libraries):
        path = verified_path(match)
        if path is None:
            raise ModelLibraryError(f"no verified library file for {match.file.filename}")
        paths[match.file.role] = path
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--library", type=Path, action="append", default=None)
    parser.add_argument("--artifact-root", type=Path, required=True)
    args = parser.parse_args(argv)
    libraries = tuple(args.library or library_roots())
    if not libraries:
        parser.error("set the model library or pass --library")
    try:
        installation = install_library_model(args.model, libraries, args.artifact_root)
    except (CatalogueError, ModelLibraryError, ArtifactInstallationError, OSError) as error:
        parser.exit(1, f"installation failed: {error}\n")
    print(installation.path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
