"""A declared model read in place from the model library (owner decision 2026-12-13).

The service used to run only what was copied into the artifact store, so a
library of tens of gigabytes on another disk had to be copied before a
workload could select it. These pin that the store still wins, that a library
file serves only the catalogue's exact pin, and that its digest is read once
per file rather than once per service start.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from omnitensor import composition
from omnitensor.artifact_readiness import ArtifactResolver
from omnitensor.library_artifacts import LibraryArtifacts, LibraryDigests
from omnitensor.model_library import MODEL_LIBRARY_VARIABLE
from omnitensor.plugins.artifacts import ArtifactReference, ArtifactResolution

WEIGHTS = b"the weights of a large model"
REVISION = "0123456789abcdef0123456789abcdef01234567"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def reference(data: bytes = WEIGHTS, **overrides) -> ArtifactReference:
    fields = {"id": "large-q4", "version": "1.0.0", "format": "gguf", "sha256": digest(data)}
    fields.update(overrides)
    return ArtifactReference(**fields)


@pytest.fixture
def catalogues(tmp_path) -> Path:
    root = tmp_path / "generation-models"
    root.mkdir()
    document = {
        "catalogVersion": 1,
        "id": "large-q4",
        "version": "1.0.0",
        "license": {"spdx": "Apache-2.0", "termsUri": "https://x", "attribution": "x"},
        "upstream": {"uri": "https://x", "revision": REVISION},
        "source": {
            "uri": f"https://huggingface.co/acme/m/resolve/{REVISION}/Large-Q4.gguf",
            "filename": "Large-Q4.gguf",
            "sha256": digest(WEIGHTS),
            "sizeBytes": len(WEIGHTS),
        },
        "providers": [],
    }
    (root / "large.json").write_text(json.dumps(document), encoding="utf-8")
    return root


def put(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class CountingDigest:
    def __init__(self):
        self.read: list[Path] = []

    def __call__(self, path: Path) -> str:
        self.read.append(path)
        return digest(path.read_bytes())


def library(tmp_path, catalogues, *roots, counting=None) -> LibraryArtifacts:
    digests = LibraryDigests(tmp_path / "state/library-digests.json", counting or CountingDigest())
    return LibraryArtifacts(roots, digests, catalogues=catalogues)


class TestReadingAModelInPlace:
    def test_the_pinned_file_is_served_from_where_it_sits(self, tmp_path, catalogues):
        where = put(tmp_path / "disk1/large/Large-Q4.gguf", WEIGHTS)

        found = library(tmp_path, catalogues, tmp_path / "disk1").resolve(reference())

        assert found == ArtifactResolution(True, where, "", len(WEIGHTS))

    def test_every_named_directory_is_searched(self, tmp_path, catalogues):
        (tmp_path / "empty").mkdir()
        where = put(tmp_path / "disk2/Large-Q4.gguf", WEIGHTS)

        found = library(tmp_path, catalogues, tmp_path / "empty", tmp_path / "disk2").resolve(
            reference()
        )

        assert found.path == where

    def test_a_directory_that_is_not_mounted_is_passed_over(self, tmp_path, catalogues):
        where = put(tmp_path / "disk2/Large-Q4.gguf", WEIGHTS)

        found = library(tmp_path, catalogues, tmp_path / "unmounted", tmp_path / "disk2").resolve(
            reference()
        )

        assert found.path == where

    def test_with_no_directory_reachable_it_says_which_were_named(self, tmp_path, catalogues):
        found = library(tmp_path, catalogues, tmp_path / "unmounted").resolve(reference())

        assert not found.ready
        assert "unmounted" in found.reason

    def test_with_no_library_configured_nothing_is_served(self, tmp_path, catalogues):
        found = library(tmp_path, catalogues).resolve(reference())

        assert found == ArtifactResolution(False, None, "no model library is configured", 0)

    def test_the_right_name_with_other_bytes_is_refused(self, tmp_path, catalogues):
        put(tmp_path / "disk1/Large-Q4.gguf", b"X" * len(WEIGHTS))

        found = library(tmp_path, catalogues, tmp_path / "disk1").resolve(reference())

        assert not found.ready
        assert "another sha256" in found.reason

    def test_a_file_that_is_absent_is_said_to_be(self, tmp_path, catalogues):
        (tmp_path / "disk1").mkdir()

        found = library(tmp_path, catalogues, tmp_path / "disk1").resolve(reference())

        assert not found.ready
        assert "absent" in found.reason

    def test_a_reference_no_catalogue_pins_is_not_served(self, tmp_path, catalogues):
        put(tmp_path / "disk1/Large-Q4.gguf", WEIGHTS)
        moved = reference(b"other bytes")

        found = library(tmp_path, catalogues, tmp_path / "disk1").resolve(moved)

        assert not found.ready
        assert "no catalogue pins" in found.reason

    def test_another_version_of_the_same_bytes_is_not_served(self, tmp_path, catalogues):
        put(tmp_path / "disk1/Large-Q4.gguf", WEIGHTS)

        found = library(tmp_path, catalogues, tmp_path / "disk1").resolve(
            reference(version="2.0.0")
        )

        assert not found.ready

    def test_a_model_with_companions_is_left_to_the_store(self, tmp_path, catalogues):
        """A worker finds companions beside the model under the manifest's names."""
        put(tmp_path / "disk1/Large-Q4.gguf", WEIGHTS)

        found = library(tmp_path, catalogues, tmp_path / "disk1").resolve(
            reference(companions=(("mmproj.gguf", digest(b"projector")),))
        )

        assert not found.ready
        assert "companions" in found.reason


class TestReadingEachFileOnce:
    def test_a_second_service_start_does_not_read_the_file_again(self, tmp_path, catalogues):
        put(tmp_path / "disk1/Large-Q4.gguf", WEIGHTS)
        first, second = CountingDigest(), CountingDigest()

        library(tmp_path, catalogues, tmp_path / "disk1", counting=first).resolve(reference())
        found = library(tmp_path, catalogues, tmp_path / "disk1", counting=second).resolve(
            reference()
        )

        assert found.ready
        assert len(first.read) == 1
        assert second.read == []

    def test_a_file_replaced_underneath_is_read_again(self, tmp_path, catalogues):
        where = put(tmp_path / "disk1/Large-Q4.gguf", WEIGHTS)
        counting = CountingDigest()
        served = library(tmp_path, catalogues, tmp_path / "disk1", counting=counting)
        served.resolve(reference())

        where.write_bytes(b"Y" * len(WEIGHTS))
        os.utime(where, ns=(1, 1))
        found = served.resolve(reference())

        assert not found.ready
        assert len(counting.read) == 2

    @pytest.mark.parametrize(
        "content",
        ["", "not json", json.dumps({"version": 99, "files": {}}), json.dumps({"version": 1})],
    )
    def test_a_digest_record_that_is_not_ours_is_read_as_none(self, tmp_path, catalogues, content):
        put(tmp_path / "disk1/Large-Q4.gguf", WEIGHTS)
        put(tmp_path / "state/library-digests.json", content.encode())
        counting = CountingDigest()

        found = library(tmp_path, catalogues, tmp_path / "disk1", counting=counting).resolve(
            reference()
        )

        assert found.ready
        assert len(counting.read) == 1

    @given(st.dictionaries(st.text(max_size=5), st.one_of(st.none(), st.integers(), st.text())))
    def test_any_files_record_reads_without_failing(self, files):
        from omnitensor import library_artifacts  # noqa: PLC0415

        path = Path(os.environ.get("TMPDIR", "/tmp")) / f"omni-digests-{os.getpid()}.json"
        path.write_text(json.dumps({"version": 1, "files": files}), encoding="utf-8")
        try:
            assert library_artifacts._read_digests(path) == {}
        finally:
            path.unlink()


class Store:
    """An artifact store that holds nothing, or one reference."""

    def __init__(self, holds: ArtifactReference | None = None, path: Path | None = None):
        self._holds, self._path = holds, path

    def resolve(self, wanted):
        if wanted == self._holds:
            return ArtifactResolution(True, self._path, "", 1)
        return ArtifactResolution(False, None, f"artifact not installed: {wanted.id}", 0)


class TestTheStoreComesFirst:
    def test_a_model_the_store_holds_is_served_from_the_store(self, tmp_path, catalogues):
        put(tmp_path / "disk1/Large-Q4.gguf", WEIGHTS)
        stored = tmp_path / "store/large-q4/1.0.0/model.gguf"
        resolver = ArtifactResolver(
            tmp_path / "store",
            Store(reference(), stored),
            workloads_of=dict,
            library=library(tmp_path, catalogues, tmp_path / "disk1"),
        )

        assert resolver.resolve_plugin(reference()).path == stored

    def test_a_model_only_the_library_holds_is_served_from_the_library(
        self, tmp_path, catalogues
    ):
        where = put(tmp_path / "disk1/Large-Q4.gguf", WEIGHTS)
        resolver = ArtifactResolver(
            tmp_path / "store",
            Store(),
            workloads_of=dict,
            library=library(tmp_path, catalogues, tmp_path / "disk1"),
        )

        assert resolver.resolve_plugin(reference()).path == where

    def test_found_in_neither_names_both_reasons(self, tmp_path, catalogues):
        (tmp_path / "disk1").mkdir()
        resolver = ArtifactResolver(
            tmp_path / "store",
            Store(),
            workloads_of=dict,
            library=library(tmp_path, catalogues, tmp_path / "disk1"),
        )

        found = resolver.resolve_plugin(reference())

        assert not found.ready
        assert "artifact not installed" in found.reason
        assert "model library" in found.reason

    def test_without_a_library_the_store_answers_alone(self, tmp_path):
        resolver = ArtifactResolver(tmp_path / "store", Store(), workloads_of=dict)

        assert resolver.resolve_plugin(reference()).reason == "artifact not installed: large-q4"


class TestTheServiceIsToldWhereTheLibraryIs:
    def test_the_environment_names_the_directories(self, tmp_path):
        value = os.pathsep.join([str(tmp_path / "a"), str(tmp_path / "b")])

        environment = composition.ServiceEnvironment.read({MODEL_LIBRARY_VARIABLE: value})

        assert environment.model_libraries == (tmp_path / "a", tmp_path / "b")
        assert environment.service_options()["model_libraries"] == (tmp_path / "a", tmp_path / "b")

    def test_the_storage_adapters_read_the_library(self, tmp_path, catalogues, monkeypatch):
        where = put(tmp_path / "disk1/Large-Q4.gguf", WEIGHTS)
        monkeypatch.setattr(
            composition,
            "LibraryArtifacts",
            lambda roots, digests: LibraryArtifacts(roots, digests, catalogues=catalogues),
        )
        options = {
            "workloads_path": tmp_path / "workloads",
            "artifact_root": tmp_path / "store",
            "model_libraries": (tmp_path / "disk1",),
            "library_digests_path": tmp_path / "state/library-digests.json",
            "workloads": {"none": object()},
            "grants": object(),
        }

        _workloads, artifacts, _grants = composition._storage_adapters(options)

        assert artifacts.resolve_plugin(reference()).path == where

    def test_with_no_library_the_storage_adapters_read_only_the_store(self, tmp_path):
        options = {
            "workloads_path": tmp_path / "workloads",
            "artifact_root": tmp_path / "store",
            "workloads": {"none": object()},
            "grants": object(),
        }

        _workloads, artifacts, _grants = composition._storage_adapters(options)

        assert not artifacts.resolve_plugin(reference()).ready
