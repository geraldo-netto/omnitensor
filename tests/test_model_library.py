"""A directory of model files a person already has, found by what the catalogue pins.

The catalogue in `generation-models/` names each model's published filename,
size and SHA-256. A model library is a directory where those files already sit
exactly as they were downloaded, so a model that is there does not have to be
fetched again — but only the bytes the catalogue pins count as that model, and
a file with the right name and the wrong bytes is said to be wrong, not used.
"""

from __future__ import annotations

import hashlib
import json
import os
import string
import tomllib
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from omnitensor import model_library, probe_cli
from omnitensor.benchmark import bench_cli
from omnitensor.model_library import (
    MODEL_LIBRARY_VARIABLE,
    CatalogueError,
    CatalogueFile,
    ModelLibraryError,
    catalogue_files,
    library_model,
    library_models,
    library_roots,
    locate,
)

ROOT = Path(__file__).parents[1]
SHIPPED = ROOT / "generation-models"
REVISION = "0123456789abcdef0123456789abcdef01234567"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source(filename: str, data: bytes, role: str | None = None) -> dict:
    entry = {
        "uri": f"https://huggingface.co/acme/m/resolve/{REVISION}/{filename}",
        "filename": filename,
        "sha256": digest(data),
        "sizeBytes": len(data),
    }
    if role is not None:
        entry = {"role": role, "revision": REVISION, **entry}
    return entry


def catalogue(model_id: str, **files) -> dict:
    return {
        "catalogVersion": 1,
        "id": model_id,
        "version": "1.0.0",
        "license": {"spdx": "Apache-2.0", "termsUri": "https://x", "attribution": "x"},
        "upstream": {"uri": f"https://huggingface.co/acme/m/tree/{REVISION}", "revision": REVISION},
        **files,
        "providers": [],
    }


def write_catalogue(root: Path, name: str, document: dict) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")


def put(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


WEIGHTS = b"the weights of a small model"
PROJECTOR = b"projector"
OTHER_PROJECTOR = b"another model's projector!"


@pytest.fixture
def catalogues(tmp_path) -> Path:
    root = tmp_path / "generation-models"
    write_catalogue(root, "small", catalogue("small-q4", source=source("Small-Q4.gguf", WEIGHTS)))
    write_catalogue(
        root,
        "seeing",
        catalogue(
            "seeing-q4",
            sources=[
                source("Seeing-Q4.gguf", WEIGHTS + b"!", "model"),
                source("mmproj-F16.gguf", PROJECTOR, "projector"),
            ],
        ),
    )
    return root


class TestWhereTheLibraryIs:
    def test_it_is_machine_configuration_and_unset_means_none(self):
        assert library_roots({}) == ()
        assert library_roots({MODEL_LIBRARY_VARIABLE: ""}) == ()

    def test_a_configured_library_is_expanded(self):
        assert library_roots({MODEL_LIBRARY_VARIABLE: "~/models"}) == (
            Path("~/models").expanduser(),
        )

    def test_several_directories_are_named_like_path_in_order(self):
        value = os.pathsep.join(["/disk1/models", "", "~/more"])

        assert library_roots({MODEL_LIBRARY_VARIABLE: value}) == (
            Path("/disk1/models"),
            Path("~/more").expanduser(),
        )

    def test_the_shipped_catalogue_is_the_one_found_in_a_checkout(self):
        assert model_library.generation_models_root() == SHIPPED


class TestReadingTheCatalogue:
    def test_a_single_source_is_the_model(self, catalogues):
        files = {(item.model_id, item.role, item.filename) for item in catalogue_files(catalogues)}

        assert ("small-q4", "model", "Small-Q4.gguf") in files

    def test_every_file_of_a_multi_file_model_keeps_its_role(self, catalogues):
        files = {(item.model_id, item.role, item.filename) for item in catalogue_files(catalogues)}

        assert ("seeing-q4", "model", "Seeing-Q4.gguf") in files
        assert ("seeing-q4", "projector", "mmproj-F16.gguf") in files

    def test_a_catalogue_without_a_pinned_digest_is_refused(self, tmp_path):
        broken = source("Small-Q4.gguf", WEIGHTS)
        del broken["sha256"]
        write_catalogue(tmp_path, "broken", catalogue("small-q4", source=broken))

        with pytest.raises(CatalogueError, match="broken.json"):
            catalogue_files(tmp_path)

    def test_two_catalogues_claiming_one_id_are_refused(self, tmp_path):
        write_catalogue(tmp_path, "a", catalogue("small-q4", source=source("A.gguf", WEIGHTS)))
        write_catalogue(tmp_path, "b", catalogue("small-q4", source=source("B.gguf", WEIGHTS)))

        with pytest.raises(CatalogueError, match="small-q4"):
            catalogue_files(tmp_path)

    @given(
        name=st.text(alphabet=string.ascii_letters + "/.", min_size=1, max_size=12).filter(
            lambda text: "/" in text or text in {".", ".."}
        )
    )
    def test_a_filename_that_is_a_path_is_refused(self, name):
        """The library is searched by name; a name that walks directories is not one."""
        document = catalogue("small-q4", source={**source("x", WEIGHTS), "filename": name})

        with pytest.raises(CatalogueError):
            model_library.files_of(document, "probe.json")

    @given(value=st.text(alphabet="0123456789abcdefABCDEFxyz", min_size=0, max_size=70))
    def test_only_a_lowercase_sha256_is_a_digest(self, value):
        document = catalogue("small-q4", source={**source("x.gguf", WEIGHTS), "sha256": value})
        valid = len(value) == 64 and set(value) <= set("0123456789abcdef")

        if valid:
            assert model_library.files_of(document, "probe.json")[0].sha256 == value
        else:
            with pytest.raises(CatalogueError):
                model_library.files_of(document, "probe.json")


class TestFindingFilesInTheLibrary:
    def test_a_file_is_found_by_its_published_name_in_any_subdirectory(self, catalogues, tmp_path):
        library = tmp_path / "library"
        where = put(library / "whatever-the-person-called-it/Small-Q4.gguf", WEIGHTS)

        matches = {
            match.file.model_id: match for match in locate(catalogue_files(catalogues), (library,))
        }

        assert matches["small-q4"].state == "present"
        assert matches["small-q4"].candidates == (where,)

    def test_a_file_that_is_not_there_is_absent(self, catalogues, tmp_path):
        (tmp_path / "library").mkdir()

        states = {
            match.file.filename: match.state
            for match in locate(catalogue_files(catalogues), (tmp_path / "library",))
        }

        assert set(states.values()) == {"absent"}

    def test_the_right_name_at_the_wrong_size_is_not_the_model(self, catalogues, tmp_path):
        put(tmp_path / "library/Small-Q4.gguf", WEIGHTS + b"truncated download? no, longer")

        matches = {
            match.file.model_id: match
            for match in locate(catalogue_files(catalogues), (tmp_path / "library",))
        }

        assert matches["small-q4"].state == "size-differs"
        assert matches["small-q4"].candidates == ()

    def test_two_models_projectors_of_one_name_are_told_apart_by_size(self, catalogues, tmp_path):
        """Every multimodal upload calls its projector `mmproj-F16.gguf`."""
        library = tmp_path / "library"
        put(library / "other/mmproj-F16.gguf", OTHER_PROJECTOR)
        ours = put(library / "seeing/mmproj-F16.gguf", PROJECTOR)

        matches = {
            match.file.filename: match for match in locate(catalogue_files(catalogues), (library,))
        }

        assert matches["mmproj-F16.gguf"].candidates == (ours,)

    def test_a_download_in_progress_is_not_looked_inside(self, catalogues, tmp_path):
        """A downloader's hidden part directory holds bytes that are not a model yet."""
        put(tmp_path / "library/m/.download-parts/Small-Q4.gguf", WEIGHTS)

        matches = {
            match.file.model_id: match
            for match in locate(catalogue_files(catalogues), (tmp_path / "library",))
        }

        assert matches["small-q4"].state == "absent"

    def test_a_library_that_is_not_a_directory_is_said_to_be_missing(self, catalogues, tmp_path):
        with pytest.raises(ModelLibraryError, match="not a directory"):
            locate(catalogue_files(catalogues), (tmp_path / "nowhere",))


class TestUsingAModelFromTheLibrary:
    def test_the_pinned_bytes_are_returned(self, catalogues, tmp_path):
        where = put(tmp_path / "library/small/Small-Q4.gguf", WEIGHTS)

        assert library_model("small-q4", (tmp_path / "library",), catalogues) == where

    def test_the_right_name_and_size_with_other_bytes_is_refused(self, catalogues, tmp_path):
        put(tmp_path / "library/Small-Q4.gguf", b"X" * len(WEIGHTS))

        with pytest.raises(ModelLibraryError, match="sha256"):
            library_model("small-q4", (tmp_path / "library",), catalogues)

    def test_of_two_same_sized_copies_the_one_with_the_pinned_bytes_wins(
        self, catalogues, tmp_path
    ):
        put(tmp_path / "library/a/Small-Q4.gguf", b"X" * len(WEIGHTS))
        good = put(tmp_path / "library/b/Small-Q4.gguf", WEIGHTS)

        assert library_model("small-q4", (tmp_path / "library",), catalogues) == good

    def test_an_id_no_catalogue_names_is_refused_by_name(self, catalogues, tmp_path):
        (tmp_path / "library").mkdir()

        with pytest.raises(ModelLibraryError, match="no catalogue names unknown-model"):
            library_model("unknown-model", (tmp_path / "library",), catalogues)

    def test_a_catalogued_model_missing_from_the_library_says_which_file(
        self, catalogues, tmp_path
    ):
        (tmp_path / "library").mkdir()

        with pytest.raises(ModelLibraryError, match="Small-Q4.gguf"):
            library_model("small-q4", (tmp_path / "library",), catalogues)

    def test_only_language_models_are_offered_for_sizing(self, catalogues, tmp_path):
        library = tmp_path / "library"
        weights = put(library / "small/Small-Q4.gguf", WEIGHTS)
        put(library / "seeing/mmproj-F16.gguf", PROJECTOR)

        assert library_models((library,), catalogues) == (("small-q4", weights),)


class TestTheListing:
    def run(self, capsys, *argv: str) -> tuple[int, str, str]:
        code = model_library.main(list(argv))
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    def test_with_no_library_configured_it_names_the_setting(self, catalogues, capsys, monkeypatch):
        monkeypatch.delenv(MODEL_LIBRARY_VARIABLE, raising=False)

        code, _out, err = self.run(capsys, "--catalogue", str(catalogues))

        assert code == 2
        assert MODEL_LIBRARY_VARIABLE in err

    def test_every_catalogued_file_is_listed_with_where_it_is(self, catalogues, tmp_path, capsys):
        library = tmp_path / "library"
        where = put(library / "small/Small-Q4.gguf", WEIGHTS)

        code, out, _err = self.run(
            capsys, "--library", str(library), "--catalogue", str(catalogues)
        )

        assert code == 0
        lines = out.splitlines()
        assert any(
            "small-q4" in line and "present" in line and str(where) in line for line in lines
        )
        assert any(
            "seeing-q4" in line and "projector" in line and "absent" in line for line in lines
        )

    def test_verify_reads_every_byte_and_fails_on_a_wrong_file(self, catalogues, tmp_path, capsys):
        library = tmp_path / "library"
        put(library / "small/Small-Q4.gguf", WEIGHTS)
        put(library / "seeing/Seeing-Q4.gguf", b"Y" * (len(WEIGHTS) + 1))

        code, out, _err = self.run(
            capsys, "--library", str(library), "--catalogue", str(catalogues), "--verify"
        )

        assert code == 1
        assert any("small-q4" in line and "verified" in line for line in out.splitlines())
        assert any("seeing-q4" in line and "digest-mismatch" in line for line in out.splitlines())

    def test_files_no_catalogue_names_are_listed_so_nobody_assumes_they_are_usable(
        self, catalogues, tmp_path, capsys
    ):
        library = tmp_path / "library"
        stray = put(library / "new/Uncatalogued-Q4.gguf", b"stray")
        put(library / "new/Unfinished-Q4.gguf.part", b"half")
        put(library / "new/download.py", b"print()")

        _code, out, _err = self.run(
            capsys, "--library", str(library), "--catalogue", str(catalogues)
        )

        assert str(stray) in out
        assert "Unfinished" not in out
        assert "download.py" not in out

    def test_it_is_installed_as_a_command(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

        assert project["project"]["scripts"]["omnitensor-model-library"] == (
            "omnitensor.model_library:main"
        )


class TestTheShippedCatalogue:
    """Every catalogue is read by the same code, so a malformed one is a failure here."""

    def test_every_shipped_catalogue_reads_and_ids_are_unique(self):
        files = catalogue_files(SHIPPED)

        assert {item.model_id for item in files} >= {
            "qwen3-5-9b-iq4-xs",
            "qwen3-5-9b-q4-k-m",
            "qwen3-5-4b-q4-k-m",
            "gemma-4-31b-it-qat-q4-0",
            "glm-4-7-flash-q4-k-m",
            "qwen3-30b-a3b-instruct-2507-q4-k-m",
            "qwen3-coder-30b-a3b-instruct-q4-k-m",
            "qwen3-next-80b-a3b-instruct-q4-k-m",
            "qwen3-coder-next-q4-k-m",
        }

    @pytest.mark.parametrize("path", sorted(SHIPPED.glob("*.json")), ids=lambda path: path.stem)
    def test_every_source_is_pinned_to_the_upstream_revision(self, path):
        document = json.loads(path.read_text(encoding="utf-8"))
        revision = document["upstream"]["revision"]
        entries = document.get("sources") or [document["source"]]

        assert len(revision) == 40
        assert revision in document["upstream"]["uri"]
        for entry in entries:
            # A conversion published elsewhere pins its own revision.
            assert entry.get("revision", revision) in entry["uri"]
            assert entry["uri"].endswith("/" + entry["filename"])

    @pytest.mark.parametrize(
        "name",
        [
            "qwen3-5-4b",
            "gemma-4-31b",
            "glm-4-7-flash",
            "qwen3-30b-a3b-instruct-2507",
            "qwen3-coder-30b-a3b",
            "qwen3-next-80b-a3b",
            "qwen3-coder-next",
        ],
    )
    def test_a_library_catalogue_claims_no_acceptance_it_has_not_had(self, name):
        """Catalogued so the bytes are known; nobody has measured a workload on them."""
        document = json.loads((SHIPPED / f"{name}.json").read_text(encoding="utf-8"))

        assert "qualification" not in document
        assert {provider["status"] for provider in document["providers"]} <= {
            "requires-local-workload-acceptance",
            "disabled-until-separately-qualified",
        }
        assert not any(provider["default"] for provider in document["providers"])
        assert document["license"]["spdx"] in {"Apache-2.0", "MIT"}


class TestSizingLibraryModels:
    def test_the_probe_lists_catalogued_library_models_by_catalogue_id(
        self, catalogues, tmp_path, monkeypatch
    ):
        library = tmp_path / "library"
        put(library / "small/Small-Q4.gguf", WEIGHTS)
        monkeypatch.setattr(probe_cli, "read_shape", lambda path: f"shape of {Path(path).name}")

        found = probe_cli.library_artifacts((library,), catalogues)

        assert found == (("small-q4", "shape of Small-Q4.gguf"),)


class TestMeasuringALibraryModel:
    def test_an_installed_artifact_wins_over_the_library(self, catalogues, tmp_path, monkeypatch):
        installed = put(tmp_path / "store/small-q4/1.0.0/model.gguf", b"installed")
        put(tmp_path / "library/Small-Q4.gguf", WEIGHTS)
        monkeypatch.setattr(bench_cli, "read_shape", lambda path: path)

        assert (
            bench_cli.model_path(
                tmp_path / "store", "small-q4", (tmp_path / "library",), catalogues=catalogues
            )
            == installed
        )

    def test_a_model_not_installed_is_taken_from_the_library_once_verified(
        self, catalogues, tmp_path
    ):
        where = put(tmp_path / "library/small/Small-Q4.gguf", WEIGHTS)

        assert (
            bench_cli.model_path(
                tmp_path / "store", "small-q4", (tmp_path / "library",), catalogues=catalogues
            )
            == where
        )

    def test_with_no_library_a_missing_model_names_the_store(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="store"):
            bench_cli.model_path(tmp_path / "store", "small-q4", ())

    def test_a_library_file_with_other_bytes_is_not_measured(self, catalogues, tmp_path):
        put(tmp_path / "library/Small-Q4.gguf", b"X" * len(WEIGHTS))

        with pytest.raises(ModelLibraryError, match="sha256"):
            bench_cli.model_path(
                tmp_path / "store", "small-q4", (tmp_path / "library",), catalogues=catalogues
            )

    def test_the_bench_takes_several_library_directories(self, tmp_path):
        named = ["--library", str(tmp_path / "a"), "--library", str(tmp_path / "b")]

        assert bench_cli.parser().parse_args(named).library == [tmp_path / "a", tmp_path / "b"]


def test_a_catalogue_file_is_a_value():
    item = CatalogueFile("m", "1.0.0", "model", "M.gguf", "0" * 64, 1)

    assert item == CatalogueFile("m", "1.0.0", "model", "M.gguf", "0" * 64, 1)


def test_install_chosen_gguf_with_its_own_projector(tmp_path, catalogues, monkeypatch, capsys):
    from omnitensor import library_installation as install

    lib = tmp_path / "models"
    store = tmp_path / "artifacts"
    put(lib / "small" / "Small-Q4.gguf", WEIGHTS)
    small = install.install_library_model("small-q4", (lib,), store, catalogues)
    assert small.path.read_bytes() == WEIGHTS
    put(lib / "seeing" / "Seeing-Q4.gguf", WEIGHTS + b"!")
    projector = put(lib / "seeing" / "mmproj-F16.gguf", b"X" * len(PROJECTOR))
    with pytest.raises(ModelLibraryError, match="verified"):
        install.install_library_model("seeing-q4", (lib,), store, catalogues)
    assert not (store / "seeing-q4" / "1.0.0").exists()
    projector.write_bytes(PROJECTOR)
    monkeypatch.setattr(install, "catalogue_files", lambda _: catalogue_files(catalogues))
    args = ["--model", "seeing-q4", "--library", str(lib), "--artifact-root", str(store)]
    assert install.main(args) == 0
    installed = Path(capsys.readouterr().out.strip())
    assert installed.read_bytes() == WEIGHTS + b"!"
    assert (installed.parent / "mmproj.gguf").read_bytes() == PROJECTOR
    with pytest.raises(SystemExit) as exc:
        install.main([*args, "--model", "absent"])
    assert exc.value.code == 1
