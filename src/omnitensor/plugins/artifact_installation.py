"""Verified artifact installation with atomic activation and rollback."""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from omnitensor.atomicio import (
    JsonTooLargeError,
    read_json_bounded,
    remove_durable,
    write_json_atomic,
)
from omnitensor.atomicio import fsync_directory as _fsync_directory
from omnitensor.storelock import store_lock

from ..stable_error import StableError
from .artifact_trust import (
    ArtifactProvenance,
    ArtifactTrustVerifier,
    artifact_provenance_document,
)
from .artifacts import (
    ArtifactReference,
    ArtifactResolution,
    ArtifactResolver,
    artifact_filename,
    artifact_reference_error,
    companion_filenames,
    permitted_companion_filenames,
)

_ACTIVATION_FILE = "activation.json"
_ARTIFACT_METADATA_FILE = "artifact.json"
# Written by the installer itself, so they are not part of the artifact's own
# file set when deciding whether two installs describe the same thing.
_GENERATED_FILES = frozenset({"artifact.json", "provenance.json"})
_MAX_METADATA_BYTES = 64 * 1024
_DOCUMENT_VERSION = 1
_READ_CHUNK_BYTES = 1024 * 1024


class ArtifactInstallationError(StableError, RuntimeError):
    """Stable installation failure safe to surface through orchestration."""


class PinnedArtifactInstallationError(RuntimeError):
    """Stable refusal shared by the pinned-artifact installation commands."""


@dataclass(frozen=True, slots=True)
class PinnedSourceErrors:
    """Command-specific wording for the shared pinned-source verifier."""

    unavailable: str
    not_regular: str
    size_mismatch: str
    digest_mismatch: str


@dataclass(frozen=True, slots=True)
class ArtifactActivation:
    """One active version and its single deterministic rollback target."""

    active: ArtifactReference | None
    rollback: ArtifactReference | None


@dataclass(frozen=True, slots=True)
class ArtifactInstallation:
    """Successful activation result."""

    reference: ArtifactReference
    path: Path
    previous: ArtifactReference | None


@dataclass(frozen=True, slots=True)
class ArtifactInstallRequest:
    reference: ArtifactReference
    source: Path
    companions: Mapping[str, Path]
    provenance: ArtifactProvenance | None


def verify_pinned_source(
    path: Path,
    digest: str,
    exact_size: int | None,
    *,
    errors: PinnedSourceErrors,
    error_type: type[PinnedArtifactInstallationError] = PinnedArtifactInstallationError,
    digest_file: Callable[[Path], str] | None = None,
) -> None:
    """Verify one absolute pinned source while retaining command error wording."""
    candidate = Path(path)
    try:
        status = candidate.stat()
    except OSError as error:
        raise error_type(errors.unavailable) from error
    if not candidate.is_absolute() or not candidate.is_file():
        raise error_type(errors.not_regular)
    if exact_size is not None and status.st_size != exact_size:
        raise error_type(errors.size_mismatch)
    if digest_file is None:
        # Local import avoids preparation -> ArtifactInstaller -> preparation
        # at module import time while retaining a convenient canonical default.
        # Deferred: `preparation` imports this module, so a top-level import
        # here would be a cycle at load time.
        from omnitensor.preparation import file_digest  # noqa: PLC0415

        digest_file = file_digest

    if digest_file(candidate) != digest:
        raise error_type(errors.digest_mismatch)


def installed_artifact_document(
    reference: ArtifactReference,
    path: Path,
    *,
    include_companions: bool,
) -> dict[str, object]:
    """Build the stable public receipt entry shared by pinned installers."""
    document: dict[str, object] = {
        "id": reference.id,
        "version": reference.version,
        "format": reference.format,
        "sha256": reference.sha256,
        "path": str(path),
    }
    if include_companions:
        document["companions"] = reference.declared_companions
    return document


def run_installation_cli(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None,
    invoke: Callable[[argparse.Namespace], object],
    *,
    errors: tuple[type[BaseException], ...],
) -> None:
    """Run a pinned installer CLI with the shared compact JSON/error contract."""
    arguments = parser.parse_args(argv)
    try:
        document = invoke(arguments)
    except errors as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(document, sort_keys=True, separators=(",", ":")))


def _store_locked(method):
    @functools.wraps(method)
    def locked(installer, *args, **kwargs):
        with artifact_store_lock(installer._root):
            return method(installer, *args, **kwargs)

    return locked


def artifact_reference_document(reference: ArtifactReference) -> dict[str, object]:
    """Stable JSON representation used by activation and cache metadata."""
    return {
        "id": reference.id,
        "version": reference.version,
        "format": reference.format,
        "sha256": reference.sha256,
    }


def artifact_reference_from_document(document: object) -> ArtifactReference:
    """Parse an exact stored reference or reject corrupt state."""
    if not isinstance(document, dict) or set(document) != {"id", "version", "format", "sha256"}:
        raise ArtifactInstallationError("metadata-invalid", "artifact reference has invalid fields")
    reference = ArtifactReference(
        id=document["id"],
        version=document["version"],
        format=document["format"],
        sha256=document["sha256"],
    )
    invalid = artifact_reference_error(reference)
    if invalid:
        raise ArtifactInstallationError("metadata-invalid", invalid)
    return reference


def _recorded_companions(version_root: Path) -> tuple[dict, str]:
    """The digests an installed artifact recorded for its companions.

    A record this cannot read is not a record of nothing.  A document that had
    been truncated, replaced with an array, or rewritten with
    `"companions": null` used to answer "nothing to check" — so the very swap
    the digests exist to catch was reported as a healthy artifact.  An absent
    `companions` key is different: that is a store written before companions
    were recorded at all, and there is genuinely nothing to compare against.
    """
    metadata_path = version_root / _ARTIFACT_METADATA_FILE
    try:
        document = read_json_bounded(metadata_path, _MAX_METADATA_BYTES)
    except FileNotFoundError:
        return {}, ""
    except (OSError, ValueError, JsonTooLargeError) as error:
        return {}, f"artifact metadata is unreadable: {error}"
    if not isinstance(document, dict):
        return {}, "artifact metadata is not a metadata document"
    if "companions" not in document:
        return {}, ""
    recorded = document["companions"]
    if not isinstance(recorded, dict):
        return {}, "artifact metadata records no usable companion digests"
    return recorded, ""


def _require_companion_digests(reference: ArtifactReference, staged: Mapping[str, str]) -> None:
    for name, digest in reference.companions:
        if staged.get(name) != digest:
            raise ArtifactInstallationError(
                "companion-mismatch", f"staged companion does not match the declared digest: {name}"
            )


class ArtifactInstaller:
    """Import verified files into an immutable version store."""

    def __init__(
        self,
        root: Path,
        *,
        trust_verifier: ArtifactTrustVerifier | None = None,
    ):
        self._root = Path(root).resolve()
        self._trust_verifier = trust_verifier

    @_store_locked
    def install(
        self,
        reference: ArtifactReference,
        source: Path,
        *,
        companions: Mapping[str, Path] | None = None,
        provenance: ArtifactProvenance | None = None,
    ) -> ArtifactInstallation:
        """Stage and verify ``source`` before atomically activating its version.

        ``companions`` carries the files a format needs beside its primary one.
        An ncnn ``.param`` is only the graph, so installing it alone yields an
        artifact that resolves ready and cannot execute; every companion the
        format declares is therefore required, copied, and digested here.
        """
        request = ArtifactInstallRequest(reference, source, dict(companions or {}), provenance)
        self._validate_install_inputs(reference, request.companions)
        return self._stage_install(request)

    @contextlib.contextmanager
    def installing_batch(
        self, requests: Sequence[ArtifactInstallRequest]
    ) -> Iterator[tuple[ArtifactInstallation, ...]]:
        """Hold store ownership across installation and the caller's binding write."""
        with artifact_store_lock(self._root), contextlib.ExitStack() as undo:
            results = []
            for request in requests:
                self._validate_install_inputs(request.reference, request.companions)
                self._remember_version(request.reference, undo)
                results.append(self._stage_install(request))
            yield tuple(results)
            undo.pop_all()

    def _remember_version(self, reference: ArtifactReference, undo: contextlib.ExitStack) -> None:
        root = self._artifact_root(reference.id)
        destination = root / reference.version
        previous = self.activation(reference.id)
        had_pointer = (root / _ACTIVATION_FILE).exists()
        introduced = not destination.exists() and not destination.is_symlink()

        def restore() -> None:
            if had_pointer:
                if self.activation(reference.id) != previous:
                    self._write_activation(reference.id, previous)
            else:
                remove_durable(root / _ACTIVATION_FILE)
            if introduced and destination.exists():
                shutil.rmtree(destination)
                _fsync_directory(root)

        undo.callback(restore)

    @staticmethod
    def _validate_install_inputs(
        reference: ArtifactReference, supplied: Mapping[str, Path]
    ) -> None:
        invalid = artifact_reference_error(reference)
        if invalid:
            raise ArtifactInstallationError("reference-invalid", invalid)
        required = companion_filenames(reference.format)
        missing = [name for name in required if name not in supplied]
        if missing:
            raise ArtifactInstallationError(
                "companion-missing",
                f"{reference.format} requires {', '.join(missing)} beside its primary file",
            )
        unexpected = sorted(set(supplied) - permitted_companion_filenames(reference.format))
        if unexpected:
            # An unlisted file would be installed and digested but never read,
            # which reads as protection that is not actually load-bearing.
            raise ArtifactInstallationError(
                "companion-unexpected",
                f"{reference.format} accepts no companion named {unexpected[0]}",
            )

    def _stage_install(self, request: ArtifactInstallRequest) -> ArtifactInstallation:
        reference = request.reference
        source = request.source
        supplied = request.companions
        provenance = request.provenance
        artifact_root = self._artifact_root(reference.id)
        current = self.activation(reference.id)
        stage = Path(tempfile.mkdtemp(prefix=".install-", dir=artifact_root))
        try:
            staged_path = stage / artifact_filename(reference.format)
            self._copy_verified(Path(source), staged_path, reference.sha256)
            companion_digests = self._stage_companions(stage, supplied)
            _require_companion_digests(reference, companion_digests)
            self._verify_trust(reference, provenance)
            if self._trust_verifier is not None:
                write_json_atomic(
                    stage / "provenance.json",
                    artifact_provenance_document(reference, provenance),
                    prefix=".artifact-provenance-",
                )
            write_json_atomic(
                stage / _ARTIFACT_METADATA_FILE,
                {
                    "version": _DOCUMENT_VERSION,
                    "artifact": artifact_reference_document(reference),
                    "companions": companion_digests,
                },
                prefix=".artifact-metadata-",
            )
            _fsync_directory(stage)
            active_path = self._activate_version(stage, artifact_root, reference)
            self._verify_stored_trust(reference, active_path.parent)
            previous = current.active if current.active != reference else current.rollback
            next_state = ArtifactActivation(reference, previous)
            try:
                self._write_activation(reference.id, next_state)
            except OSError as error:
                raise ArtifactInstallationError(
                    "activation-failed",
                    f"could not persist active version: {error}",
                ) from error
            return ArtifactInstallation(reference, active_path, current.active)
        finally:
            _remove_stage(stage)

    def _stage_companions(self, stage: Path, companions: Mapping[str, Path]) -> dict[str, str]:
        """Copy each companion into the stage, returning the digest observed.

        The digest is computed from the bytes that landed rather than taken on
        trust, so what is recorded describes what was actually installed.
        """
        digests: dict[str, str] = {}
        for name, path in sorted(companions.items()):
            destination = stage / name
            try:
                digest = _copy_digested(Path(path), destination)
            except OSError as error:
                raise ArtifactInstallationError(
                    "companion-unreadable", f"could not read companion {name}: {error}"
                ) from error
            digests[name] = digest
        return digests

    def verify_companions(self, version_root: Path) -> str:
        """Re-check installed companions against the digests recorded for them.

        The manifest pins only the primary file, so this is what notices a
        weights file replaced after installation.  It does not make the
        publisher accountable for those bytes — only the manifest could — so it
        is reported as an integrity check, not as provenance.
        """
        # Local import avoids preparation -> ArtifactInstaller at module load.
        # Deferred: `preparation` imports this module, so a top-level import
        # here would be a cycle at load time.
        from omnitensor.preparation import file_digest  # noqa: PLC0415

        recorded, unreadable = _recorded_companions(Path(version_root))
        if unreadable:
            return unreadable
        for name, expected in sorted(recorded.items()):
            path = Path(version_root) / name
            if not path.is_file():
                return f"companion file is missing: {name}"
            try:
                observed = file_digest(path)
            except OSError as error:
                return f"companion file is unreadable: {name}: {error}"
            if observed != expected:
                return f"companion file does not match its recorded digest: {name}"
        return ""

    def verify_declared_companions(self, version_root: Path, reference) -> str:
        """Check installed companions against what the *manifest* declares.

        `verify_companions` compares the store against its own record, which
        catches a file replaced after installation.  This compares it against
        the publisher's, which is the only thing that can catch one substituted
        before installation — the store would have recorded the substitute and
        happily re-verified it ever after.
        """
        # Deferred: `preparation` imports this module, so a top-level import
        # here would be a cycle at load time.
        from omnitensor.preparation import file_digest  # noqa: PLC0415

        for name, expected in sorted(reference.declared_companions.items()):
            path = Path(version_root) / name
            if not path.is_file():
                return f"companion file the manifest declares is missing: {name}"
            try:
                observed = file_digest(path)
            except OSError as error:
                return f"companion file is unreadable: {name}: {error}"
            if observed != expected:
                return f"companion file does not match the digest its manifest declares: {name}"
        return ""

    def activation(self, artifact_id: str) -> ArtifactActivation:
        """Read strict activation state; absence means no version is active."""
        artifact_root = self._artifact_path(artifact_id)
        path = artifact_root / _ACTIVATION_FILE
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return ArtifactActivation(None, None)
        except (OSError, ValueError) as error:
            raise ArtifactInstallationError(
                "activation-state-invalid",
                f"cannot read {path}: {error}",
            ) from error
        return _parse_activation(document, artifact_id)

    def resolve_active(self, artifact_id: str) -> ArtifactResolution:
        """Resolve the active pointer through the same immutable digest gate."""
        active = self.activation(artifact_id).active
        if active is None:
            return ArtifactResolution(
                False, None, f"artifact has no active version: {artifact_id}", 0
            )
        trust = self._stored_trust(active)
        if trust:
            return ArtifactResolution(False, None, trust, 0)
        version_root = self._artifact_path(active.id) / active.version
        companion = self.verify_companions(version_root)
        if companion:
            return ArtifactResolution(False, None, companion, 0)
        return ArtifactResolver([self._root]).resolve(active)

    def resolve(self, reference: ArtifactReference) -> ArtifactResolution:
        """Resolve one manifest-declared reference, digest and companions included.

        The service asks by reference when a manifest pins a digest, so this
        path only runs for a profile that actually declares a model — which is
        why it went unexercised until one did.
        """
        trust = self._stored_trust(reference)
        if trust:
            return ArtifactResolution(False, None, trust, 0)
        version_root = self._artifact_path(reference.id) / reference.version
        companion = self.verify_companions(version_root)
        if companion:
            return ArtifactResolution(False, None, companion, 0)
        declared = self.verify_declared_companions(version_root, reference)
        if declared:
            return ArtifactResolution(False, None, declared, 0)
        return ArtifactResolver([self._root]).resolve(reference)

    @_store_locked
    def uninstall(self, reference: ArtifactReference) -> bool:
        """Remove one installed version and undo the activation that named it.

        The compensating action for a producer that installs several variants
        and fails part-way: without it the artifacts that already landed stay
        in the store with no binding referencing them, nothing ever cleans them
        and a retry reinstalls beside them. Returns ``False`` when there was
        nothing of that version to remove.
        """
        artifact_root = self._artifact_root(reference.id)
        destination = artifact_root / reference.version
        current = self.activation(reference.id)
        if current.active == reference:
            # Point at whatever it displaced, which may be nothing at all.
            self._write_activation(reference.id, ArtifactActivation(current.rollback, None))
        elif current.rollback == reference:
            self._write_activation(reference.id, ArtifactActivation(current.active, None))
        if not destination.exists():
            return False
        shutil.rmtree(destination, ignore_errors=True)
        _fsync_directory(artifact_root)
        return True

    @_store_locked
    def rollback(self, artifact_id: str) -> ArtifactInstallation:
        """Atomically swap active and rollback versions after re-verification."""
        current = self.activation(artifact_id)
        if current.active is None or current.rollback is None:
            raise ArtifactInstallationError(
                "rollback-unavailable",
                f"artifact has no rollback version: {artifact_id}",
            )
        trust = self._stored_trust(current.rollback)
        if trust:
            raise ArtifactInstallationError("rollback-invalid", trust)
        resolution = ArtifactResolver([self._root]).resolve(current.rollback)
        if not resolution.ready or resolution.path is None:
            raise ArtifactInstallationError("rollback-invalid", resolution.reason)
        self._write_activation(
            artifact_id,
            ArtifactActivation(current.rollback, current.active),
        )
        return ArtifactInstallation(current.rollback, resolution.path, current.active)

    def _verify_trust(
        self,
        reference: ArtifactReference,
        provenance: ArtifactProvenance | None,
    ) -> None:
        if self._trust_verifier is None:
            return
        decision = self._trust_verifier.verify(reference, provenance)
        if not decision.trusted:
            raise ArtifactInstallationError("artifact-untrusted", decision.reason)

    def _stored_trust(self, reference: ArtifactReference) -> str:
        if self._trust_verifier is None:
            return ""
        version_root = self._root / reference.id / reference.version
        decision = self._trust_verifier.verify_installed(reference, version_root)
        return "" if decision.trusted else decision.reason

    def _verify_stored_trust(self, reference: ArtifactReference, version_root: Path) -> None:
        if self._trust_verifier is None:
            return
        decision = self._trust_verifier.verify_installed(reference, version_root)
        if not decision.trusted:
            raise ArtifactInstallationError("artifact-untrusted", decision.reason)

    def _artifact_path(self, artifact_id: str) -> Path:
        """Where an artifact's versions live, created by nobody.

        Reads go through this rather than :meth:`_artifact_root`: the service
        sees the store read-only, so a read that created the directory of an
        artifact nobody installed failed with EROFS and took the service down
        the first time a manifest declared one.
        """
        probe = ArtifactReference(artifact_id, "0.0.0", "onnx", "0" * 64)
        invalid = artifact_reference_error(probe)
        if invalid:
            raise ArtifactInstallationError("reference-invalid", invalid)
        artifact_root = self._root / artifact_id
        if not artifact_root.exists():
            return artifact_root
        if not artifact_root.is_dir():
            raise ArtifactInstallationError(
                "store-path-invalid", f"artifact directory is invalid: {artifact_id}"
            )
        if artifact_root.resolve() != artifact_root:
            raise ArtifactInstallationError(
                "store-path-invalid",
                f"artifact directory escapes store root: {artifact_id}",
            )
        return artifact_root

    def _artifact_root(self, artifact_id: str) -> Path:
        """Where an artifact's versions live, created for a writer."""
        artifact_root = self._artifact_path(artifact_id)
        self._root.mkdir(parents=True, exist_ok=True)
        try:
            artifact_root.mkdir(exist_ok=True)
        except FileExistsError as error:
            raise ArtifactInstallationError(
                "store-path-invalid", f"artifact directory is invalid: {artifact_id}"
            ) from error
        if artifact_root.resolve() != artifact_root:
            raise ArtifactInstallationError(
                "store-path-invalid",
                f"artifact directory escapes store root: {artifact_id}",
            )
        return artifact_root

    def _copy_verified(self, source: Path, destination: Path, expected_digest: str) -> None:
        try:
            source_fd = _open_regular_file(source)
        except OSError as error:
            raise ArtifactInstallationError(
                "source-invalid", f"cannot open artifact: {error}"
            ) from error
        digest = _copy_to_stage(source_fd, destination)
        if digest != expected_digest:
            destination.unlink()
            raise ArtifactInstallationError("digest-mismatch", "artifact sha256 mismatch")

    def _refuse_changed_companions(
        self,
        stage: Path,
        destination: Path,
        reference: ArtifactReference,
    ) -> None:
        """Refuse to report success for an install this version cannot absorb.

        Compared by digest and not by name.  A version is immutable, so
        reinstalling identical bytes is correctly a no-op — but two files that
        merely share a name are not identical bytes, and returning the
        installed one reported an install that did not happen.  With a
        manifest-declared digest that surfaces much later as "companion file
        does not match the digest its manifest declares", blaming the store
        for what the install quietly refused to do; for an undeclared optional
        companion it never surfaces at all.
        """
        staged = self._file_digests(stage)
        installed = self._file_digests(destination)
        if staged == installed:
            return
        added = sorted(set(staged) - set(installed))
        altered = sorted(
            name for name in set(staged) & set(installed) if staged[name] != installed[name]
        )
        changes = []
        if added:
            changes.append(f"gain {', '.join(added)}")
        if altered:
            changes.append(f"replace {', '.join(altered)}")
        raise ArtifactInstallationError(
            "version-immutable",
            f"{reference.id} {reference.version} is already installed with "
            f"{', '.join(sorted(installed)) or 'no files'}; it cannot "
            f"{' and '.join(changes) or 'change its file set'} without a new version",
        )

    def _file_digests(self, root: Path) -> dict[str, str]:
        """Every artifact file in one directory, by name and content."""
        # Deferred: `preparation` imports this module, so a top-level import
        # here would be a cycle at load time.
        from omnitensor.preparation import file_digest  # noqa: PLC0415

        return {
            path.name: file_digest(path)
            for path in root.iterdir()
            if path.is_file() and path.name not in _GENERATED_FILES
        }

    def _activate_version(
        self,
        stage: Path,
        artifact_root: Path,
        reference: ArtifactReference,
    ) -> Path:
        destination = artifact_root / reference.version
        active_path = destination / artifact_filename(reference.format)
        if destination.exists():
            resolution = ArtifactResolver([self._root]).resolve(reference)
            if resolution.ready and resolution.path is not None:
                # A version is immutable, so reinstalling the same bytes is a
                # no-op rather than an error. Arriving with a *different* set of
                # companions is neither: the artifact has changed, and silently
                # keeping the old one reported an install that did not happen —
                # observed when adding a labels file to an installed model,
                # where the command printed success and changed nothing.
                self._refuse_changed_companions(stage, destination, reference)
                return resolution.path
            raise ArtifactInstallationError(
                "version-conflict",
                f"installed version is not the requested immutable artifact: {reference.version}",
            )
        try:
            os.replace(stage, destination)
        except OSError as error:
            raise ArtifactInstallationError(
                "activation-failed",
                f"could not activate artifact version: {error}",
            ) from error
        _fsync_directory(artifact_root)
        return active_path.resolve()

    def _write_activation(self, artifact_id: str, state: ArtifactActivation) -> None:
        payload = {
            "version": _DOCUMENT_VERSION,
            "artifactId": artifact_id,
            "active": (
                artifact_reference_document(state.active) if state.active is not None else None
            ),
            "rollback": (
                artifact_reference_document(state.rollback) if state.rollback is not None else None
            ),
        }
        write_json_atomic(
            self._artifact_root(artifact_id) / _ACTIVATION_FILE,
            payload,
            prefix=".activation-",
        )


def _parse_activation(document: object, artifact_id: str) -> ArtifactActivation:
    expected = {"version", "artifactId", "active", "rollback"}
    if not isinstance(document, dict) or set(document) != expected:
        raise ArtifactInstallationError("activation-state-invalid", "activation has invalid fields")
    if document["version"] != _DOCUMENT_VERSION or document["artifactId"] != artifact_id:
        raise ArtifactInstallationError(
            "activation-state-invalid", "activation identity is invalid"
        )
    active = (
        artifact_reference_from_document(document["active"])
        if document["active"] is not None
        else None
    )
    rollback = (
        artifact_reference_from_document(document["rollback"])
        if document["rollback"] is not None
        else None
    )
    if active is not None and active.id != artifact_id:
        raise ArtifactInstallationError(
            "activation-state-invalid", "active artifact id does not match"
        )
    if rollback is not None and rollback.id != artifact_id:
        raise ArtifactInstallationError(
            "activation-state-invalid", "rollback artifact id does not match"
        )
    return ArtifactActivation(active, rollback)


def _open_regular_file(path: Path) -> int:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise OSError("artifact source is not a regular file")
    return descriptor


def _remove_stage(stage: Path) -> None:
    if not stage.exists():
        return
    for entry in stage.iterdir():
        with contextlib.suppress(OSError):
            entry.unlink()
    with contextlib.suppress(OSError):
        stage.rmdir()


ARTIFACT_STORE_LOCK_FILE = ".artifact-store.lock"


def artifact_store_lock(root: Path):
    """Serialize activation, rollback, and cache collection across processes."""
    return store_lock(root, ARTIFACT_STORE_LOCK_FILE)


def _copy_digested(source: Path, destination: Path) -> str:
    """Copy a companion file and return the digest of the bytes that landed.

    No expected digest is taken: the manifest pins only the primary file, so
    what is recorded here has to describe what was actually written rather
    than restate a claim made elsewhere.
    """
    return _copy_to_stage(_open_regular_file(source), destination)


def _copy_to_stage(source_fd: int, destination: Path) -> str:
    """Consume the descriptor and remove only a partial file created by this copy."""
    digest = hashlib.sha256()
    with os.fdopen(source_fd, "rb") as input_stream:
        output = destination.open("xb")
        try:
            with output:
                while chunk := input_stream.read(_READ_CHUNK_BYTES):
                    digest.update(chunk)
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
    return digest.hexdigest()
