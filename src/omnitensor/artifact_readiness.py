"""Artifact readiness, declared-reference lookup, and resolution caching."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from .dispatch import declared_artifact_reference
from .gpu_choice import gpu_for
from .plugins.artifacts import (
    ArtifactReference,
    ArtifactResolution,
    artifact_filename,
    companion_filenames,
)
from .registry import Workload
from .scheduler import runnable_model, select_backend


def profile_artifact_ready(
    workload: Workload,
    executors: dict,
    resolve_artifact: Callable[[str], ArtifactResolution],
    selected_backend_of: Callable[[Workload], str] | None = None,
) -> tuple[bool, str]:
    if not workload.models:
        return True, ""
    backend = (
        selected_backend_of(workload)
        if selected_backend_of is not None
        else selected_backend(workload, executors)
    )
    model = runnable_model(workload, backend, executors)
    if model is None:
        return True, ""
    if not model.get("sha256"):
        return False, (
            "the manifest declares this model without a sha256, so the runtime "
            "cannot tell which file it means"
        )
    resolution = resolve_artifact(model["id"])
    if getattr(resolution, "ready", False):
        return True, ""
    return False, getattr(resolution, "reason", "") or "model artifact is not installed"


def selected_backend(workload: Workload, executors: dict) -> str:
    choice = select_backend(workload, executors)
    return choice.backend or (workload.preference[0] if workload.preference else "")


def resolve_artifact(
    artifact_id: str,
    artifact_store,
    declared_reference: Callable[[str], ArtifactReference | None],
    cached_resolution: Callable[[str, ArtifactReference], ArtifactResolution],
) -> ArtifactResolution:
    if artifact_store is None:
        return ArtifactResolution(
            False, None, "no artifact store is configured for this service", 0
        )
    reference = declared_reference(artifact_id)
    if reference is None:
        return ArtifactResolution(False, None, "no manifest declares a sha256 for this artifact", 0)
    return cached_resolution(artifact_id, reference)


def resolve_plugin_artifact(reference: ArtifactReference, artifact_store) -> ArtifactResolution:
    if artifact_store is None:
        return ArtifactResolution(
            False, None, "no artifact store is configured for this service", 0
        )
    return artifact_store.resolve(reference)


def cached_resolution(
    artifact_id: str,
    reference: ArtifactReference,
    artifact_store,
    resolutions: dict[str, tuple],
    stamp: Callable[[str, ArtifactReference], tuple | None],
) -> ArtifactResolution:
    current = stamp(artifact_id, reference)
    if current is None:
        # No stamp means one of the artifact's files could not be read, so
        # there is nothing to revalidate a remembered answer against: an
        # answer kept under "unstampable" would be served forever, whatever
        # arrived on disk later.
        resolutions.pop(artifact_id, None)
        return artifact_store.resolve(reference)
    cached = resolutions.get(artifact_id)
    if cached is not None and cached[0] == current:
        return cached[1]
    resolution = artifact_store.resolve(reference)
    resolutions[artifact_id] = (current, resolution)
    return resolution


def artifact_stamp(
    artifact_root: Path | str | None,
    artifact_id: str,
    reference: ArtifactReference,
) -> tuple | None:
    """Identify every file this artifact is, so a swap invalidates the answer.

    Stamping the primary file alone left ``cached_resolution`` answering
    "ready" after a companion was replaced — the ncnn weights beside a
    ``.param``, the labels list that names what a classifier's numbers mean —
    which is the failure the digest machinery exists to prevent, and which
    ``executors.base._model_revision`` already avoids by stamping companions
    too.  ``None`` means one of the files could not be read, so nothing may be
    remembered about this artifact at all.
    """
    if artifact_root is None:
        # No root means no files to stamp, so nothing may be remembered: the
        # store is the only thing that can answer, every time it is asked.
        return None
    try:
        directory = Path(artifact_root) / artifact_id / reference.version
        filenames = [artifact_filename(reference.format)]
    except (OSError, ValueError):
        return None
    filenames.extend(
        sorted(set(companion_filenames(reference.format)) | set(reference.declared_companions))
    )
    files = []
    for filename in filenames:
        try:
            status = (directory / filename).stat()
        except (OSError, ValueError):
            return None
        files.append((filename, status.st_size, status.st_mtime_ns))
    return (reference, tuple(files))


def declared_reference(
    artifact_id: str,
    workloads: Mapping[str, Workload],
    plugins_provider: Callable[[], Sequence[object]],
) -> ArtifactReference | None:
    for workload in workloads.values():
        for model in workload.models:
            if model["id"] != artifact_id:
                continue
            reference = declared_artifact_reference(workload, model)
            if reference is not None:
                return reference
    for plugin in plugins_provider():
        for entry in plugin.manifest["plugin"]["artifacts"]:
            if entry["id"] == artifact_id:
                return ArtifactReference(
                    entry["id"],
                    entry["version"],
                    entry["format"],
                    entry["sha256"],
                    tuple(sorted((entry.get("companions") or {}).items())),
                    entry.get("sourceUri", ""),
                    entry.get("licenseSpdx", ""),
                )
    return None


def plugin_accelerator_devices(
    devices: Sequence[object],
    chosen: Mapping[str, str | None] | None = None,
) -> dict[str, Path]:
    """The device node a plugin worker of each kind may mount.

    ``chosen`` names a device per kind — the profile's pin or its kind's
    default. A named device that is not present mounts nothing of that kind,
    so the worker is unavailable rather than moved to a device nobody chose.
    Without a name, a GPU is the runtime's own choice and an NPU the first.
    """
    named = chosen or {}
    paths: dict[str, Path] = {}
    wanted_gpu = gpu_for([device for device in devices if device.kind == "dri"], named.get("gpu"))
    npus = [device for device in devices if device.backend == "npu" and device.kind == "accel"]
    wanted_npu = named.get("npu") or (npus[0].id if npus else None)
    for device in devices:
        if device.backend == "gpu" and device.kind == "dri" and device.id == wanted_gpu:
            paths.setdefault("gpu", Path("/dev/dri") / device.id.removeprefix("gpu-"))
        elif device in npus and device.id == wanted_npu:
            paths.setdefault("npu", Path("/dev/accel") / device.id.removeprefix("npu-"))
    return paths


class ArtifactResolver:
    """Answer "where are this artifact's weights", and remember the answer.

    The cache is why this holds state: resolving means hashing a file that is
    usually several gigabytes, and a profile asks on every readiness pass. The
    stamp — reference, size, mtime — is what makes remembering safe; a weights
    file replaced underneath the service changes it and the answer is taken
    again.

    Workloads and the plugin catalog arrive as callables because both are
    built after the resolver they hand to their collaborators. The plugin
    catalog may arrive later still — `reads_plugins_from` — because whoever
    owns the plugin runtime builds it with this resolver in hand.
    """

    __slots__ = ("_library", "_plugins_of", "_resolutions", "_root", "_store", "_workloads_of")

    def __init__(
        self,
        artifact_root: Path | str | None,
        store,
        *,
        workloads_of: Callable[[], Mapping[str, Workload]],
        plugins_of: Callable[[], Sequence[object]] = tuple,
        library=None,
    ) -> None:
        self._root = artifact_root
        # The model library directories (`library_artifacts`), asked only for
        # what the store does not hold: the store stays what a workload runs
        # when it has the model.
        self._library = library
        self._store = store
        self._workloads_of = workloads_of
        self._plugins_of = plugins_of
        self._resolutions: dict[str, tuple] = {}

    def reads_plugins_from(self, plugins_of: Callable[[], Sequence[object]]) -> None:
        """Name the plugin catalog once whoever owns it exists.

        A resolver with no catalog answers for workloads and reports every
        plugin artifact as undeclared, which is the right answer for a runtime
        that has no plugins and the wrong one for a runtime whose plugins were
        built after it.
        """
        self._plugins_of = plugins_of

    @property
    def store(self):
        """The installer, or None when this service has no artifact root."""
        return self._store

    @store.setter
    def store(self, store) -> None:
        # Remembered answers describe the store that gave them, so a different
        # store starts with no answers rather than with somebody else's.
        self._store = store
        self._resolutions.clear()

    def resolve(self, artifact_id: str) -> ArtifactResolution:
        return resolve_artifact(artifact_id, self._store, self.declared_reference, self.cached)

    def resolve_plugin(self, reference: ArtifactReference) -> ArtifactResolution:
        """A plugin's declared artifact, remembered the way a workload's is.

        This used to go straight to the store, which re-reads and re-hashes
        the whole file every time it is asked. Five of the installed workloads
        declare the same 4.8 GiB model, and every one of them asked at
        startup, so a restart hashed twenty-three gigabytes several times over
        before the service could answer anything. The stamp — size and mtime
        of the artifact and each of its companions — is what makes a
        remembered answer safe: a file that is swapped gets a new stamp and is
        hashed again.
        """
        if self._store is None:
            # Fail closed, and say which of the two reasons it is: no store at
            # all is a service configured without one, not an artifact that
            # could not be read.
            return resolve_plugin_artifact(reference, self._store)
        return self.cached(reference.id, reference)

    def cached(self, artifact_id: str, reference: ArtifactReference) -> ArtifactResolution:
        stored = cached_resolution(
            artifact_id, reference, self._store, self._resolutions, self.stamp
        )
        if stored.ready or self._library is None:
            return stored
        found = self._library.resolve(reference)
        if found.ready:
            return found
        return ArtifactResolution(False, None, f"{stored.reason}; model library: {found.reason}", 0)

    def stamp(self, artifact_id: str, reference: ArtifactReference) -> tuple | None:
        return artifact_stamp(self._root, artifact_id, reference)

    def declared_reference(self, artifact_id: str) -> ArtifactReference | None:
        return declared_reference(artifact_id, self._workloads_of(), self._plugins_of)


__all__ = [
    "ArtifactResolver",
    "artifact_stamp",
    "cached_resolution",
    "declared_reference",
    "plugin_accelerator_devices",
    "profile_artifact_ready",
    "resolve_artifact",
    "resolve_plugin_artifact",
    "selected_backend",
]
