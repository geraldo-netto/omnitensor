"""Workload manifest registry.

Loads and validates ``manifest.json`` files against the canonical
``workload-manifest.schema.json``.  The manifest's optional ordered
``acceleratorPreference`` is the routing intent the scheduler consumes;
when omitted the global ``gpu > npu > tpu`` default applies.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import jsonschema

from .atomicio import JsonTooLargeError, read_json_bounded
from .discovery import BACKENDS
from .state import ProfilePolicy

_PACKAGE_DIR = Path(__file__).resolve().parent
_PACKAGED_SCHEMAS = _PACKAGE_DIR / "schemas"
_PACKAGED_WORKLOADS = _PACKAGE_DIR / "workloads"
# Editable/source checkout fallback.  Installed packages never inspect an
# arbitrary site-packages grandparent for a directory named ``schemas``.
_SOURCE_SCHEMAS = _PACKAGE_DIR.parents[1] / "schemas" if _PACKAGE_DIR.parent.name == "src" else None
_SOURCE_WORKLOADS = (
    _PACKAGE_DIR.parents[1] / "workloads" if _PACKAGE_DIR.parent.name == "src" else None
)
LOGGER = logging.getLogger(__name__)

_VALIDATOR_CACHE: dict[str, tuple[tuple[str, int, int], jsonschema.Validator]] = {}

MAX_MANIFEST_BYTES = 64 * 1024
MAX_FORECAST_INPUT_WIDTH = 512

DEFAULT_PREFERENCE = tuple(BACKENDS)
_MODEL_BINDING_FIELDS = frozenset({"accelerator", "acceleratorPreference", "model", "models"})


def canonical_data_roots() -> tuple[Path, ...]:
    """Every directory this build resolves canonical schemas and workloads from.

    A packaged install keeps both inside the package directory, so anything
    that can import ``omnitensor`` can already read them.  An editable or
    source checkout keeps them beside ``src/`` instead, where reaching the
    import path is not enough — a sandboxed worker that mounts only the import
    path sees an installation with no contracts in it at all.  The roots are
    published here so a caller that has to make them reachable asks this
    module rather than re-deriving a layout it would drift from.
    """
    candidates = (_PACKAGED_SCHEMAS, _PACKAGED_WORKLOADS, _SOURCE_SCHEMAS, _SOURCE_WORKLOADS)
    return tuple(sorted({root for root in candidates if root is not None and root.is_dir()}))


def _schema_path(name: str) -> Path:
    packaged = _PACKAGED_SCHEMAS / name
    if packaged.is_file():
        return packaged
    if _SOURCE_SCHEMAS is not None:
        source = _SOURCE_SCHEMAS / name
        if source.is_file():
            return source
    # Naming the directories that were searched separates the two ways this
    # fails, which look identical from the exception alone: a build genuinely
    # missing a contract, and a correct build whose contracts were left
    # outside a sandbox's mounts.  The second is the one that wastes an
    # afternoon, because every copy of the file is present on the host.
    searched = ", ".join(str(root) for root in (_PACKAGED_SCHEMAS, _SOURCE_SCHEMAS) if root)
    raise FileNotFoundError(
        f"canonical schema is not installed: {name} (searched {searched}; "
        "a directory that is missing here but present on the host means this "
        "process cannot reach it, not that the build lacks it)"
    )


def schema_names() -> tuple[str, ...]:
    """Every canonical schema shipped with this build, packaged or in-tree."""
    roots = [_PACKAGED_SCHEMAS]
    if _SOURCE_SCHEMAS is not None:
        roots.append(_SOURCE_SCHEMAS)
    found: set[str] = set()
    for root in roots:
        if root.is_dir():
            found.update(path.name for path in root.glob("*.schema.json"))
    return tuple(sorted(found))


def load_schema(name: str) -> dict:
    # Contracts are deliberately read for each validation.  Operators can
    # atomically update a schema without restarting the long-running service.
    return json.loads(_schema_path(name).read_bytes())


def workload_model_contract_schemas() -> dict[str, dict]:
    """Return both public model-contract definitions from one schema snapshot."""
    model = load_schema("workload-manifest.schema.json")["$defs"]["model"]
    properties = model["properties"]
    return {
        field: copy.deepcopy(properties[field]) for field in ("tensorContract", "outputContract")
    }


def _schema_revision(name: str) -> tuple[str, int, int]:
    """Identify the on-disk schema cheaply enough to check on every call.

    The resolved path is part of the identity: the same contract name resolves
    to the packaged copy or the source checkout depending on the installation.
    """
    path = _schema_path(name)
    status = path.stat()
    return str(path), status.st_mtime_ns, status.st_size


def _validator(name: str) -> jsonschema.Validator:
    """Return a compiled validator, recompiling only when the schema changes.

    Re-reading and recompiling on every D-Bus call and every snapshot tick is
    pure overhead, and it makes correctness depend on the file being readable
    at that instant: an atomic schema replacement is not atomic to a reader
    that stats and opens separately, and a raised error there would break the
    never-raises contract of ``apply_command_text``.  Keeping the last good
    validator makes a transiently unreadable schema a non-event.
    """
    cached = _VALIDATOR_CACHE.get(name)
    try:
        revision = _schema_revision(name)
    except OSError:
        if cached is None:
            raise
        return cached[1]
    if cached is not None and cached[0] == revision:
        return cached[1]
    try:
        validator = jsonschema.Draft202012Validator(load_schema(name))
    except (OSError, ValueError, jsonschema.SchemaError):
        if cached is None:
            raise
        LOGGER.warning("Keeping the last valid %s; the file on disk is unusable", name)
        return cached[1]
    _VALIDATOR_CACHE[name] = (revision, validator)
    return validator


def validate_document(name: str, document: object) -> list[str]:
    """Return human-readable schema violations; empty means valid."""
    return [
        f"{'/'.join(str(part) for part in error.absolute_path) or '/'}: {error.message}"
        for error in _validator(name).iter_errors(document)
    ]


@dataclass(frozen=True)
class Workload:
    id: str
    manifest: dict

    @property
    def accelerator(self) -> str:
        return self.manifest["requirements"]["accelerator"]

    @property
    def preference(self) -> tuple[str, ...]:
        declared = self.manifest["requirements"].get("acceleratorPreference")
        return tuple(declared) if declared else DEFAULT_PREFERENCE

    @property
    def models(self) -> tuple[dict, ...]:
        """Every model this profile declares, whichever spelling states them.

        One representation inside, two on the wire: `model` names a single
        artifact and `models` names one per lane, and normalising here means
        nothing downstream has to know which was written.  An artifact is
        format-specific, so a profile that declares one model can only serve
        the lane its format belongs to, whatever `acceleratorPreference` says.
        """
        requirements = self.manifest["requirements"]
        declared = requirements.get("models")
        if declared:
            return tuple(declared)
        single = requirements.get("model")
        return (single,) if single else ()

    def model_for(self, model_format: str) -> dict | None:
        """The model this profile declares for one format, if it declares one."""
        for model in self.models:
            if model["format"] == model_format:
                return model
        return None

    @property
    def model(self) -> dict | None:
        """The single model, or the first declared one.

        Every entry describes the same network in a different format, and the
        registry refuses a profile whose entries disagree about their input or
        output contract, so the parts of a model that are not the artifact are
        the same whichever entry answers.
        """
        models = self.models
        return models[0] if models else None

    def default_policy(self) -> ProfilePolicy:
        defaults = self.manifest["defaults"]
        return ProfilePolicy(enabled=defaults["enabled"], weight=defaults["weight"])


class ManifestError(ValueError):
    """A manifest failed validation or the registry bounds."""


def _load_manifest(manifest_path: Path, directory_name: str) -> dict:
    """One strictly validated manifest document, or :class:`ManifestError`."""
    try:
        manifest = read_json_bounded(manifest_path, MAX_MANIFEST_BYTES)
    except JsonTooLargeError as error:
        raise ManifestError(
            f"{manifest_path}: manifest exceeds {MAX_MANIFEST_BYTES} bytes"
        ) from error
    except OSError as error:
        raise ManifestError(f"{manifest_path}: unreadable manifest: {error}") from error
    except ValueError as error:
        raise ManifestError(f"{manifest_path}: invalid JSON: {error}") from error
    violations = validate_workload_document(manifest)
    if violations:
        raise ManifestError(f"{manifest_path}: {'; '.join(violations)}")
    if manifest["id"] != directory_name:
        raise ManifestError(f"{manifest_path}: id must match directory name")
    return manifest


def declared_models_error(manifest: dict) -> str | None:
    """Why a profile's declared models cannot describe one network, or ``None``.

    A schema can say each entry is well formed and cannot say the entries
    describe the same thing.  Two entries for one format leave the runtime
    choosing between artifacts with no rule that would not surprise somebody,
    and entries disagreeing about their input or output contract are not one
    network in two formats — they are two networks sharing a profile, and every
    consumer that read the contract before the lane was chosen would be reading
    whichever one happened to be first.
    """
    requirements = manifest.get("requirements", {})
    declared = requirements.get("models")
    if declared is None:
        single = requirements.get("model")
        declared = [] if single is None else [single]
    if not declared:
        return None
    formats = [model["format"] for model in declared]
    duplicated = sorted({name for name in formats if formats.count(name) > 1})
    if duplicated:
        return f"models declare {', '.join(duplicated)} more than once"
    for model in declared:
        invalid = _feature_contract_error(model)
        if invalid is not None:
            return invalid
    for field in ("featureContract", "trainingContract", "tensorContract", "outputContract"):
        stated = [json.dumps(model.get(field), sort_keys=True) for model in declared]
        if len(set(stated)) > 1:
            return f"models disagree about {field}; they must describe one network"
    return None


def _feature_contract_error(model: dict) -> str | None:
    """Reject a sequence contract that disagrees with its enforced tensors."""
    contract = model.get("featureContract")
    if contract is None:
        return None
    feature_names = contract["featureNames"]
    if contract["targetFeature"] != feature_names[0]:
        return "featureContract targetFeature must be the first feature"
    input_width = len(feature_names) * contract["window"]
    if input_width > MAX_FORECAST_INPUT_WIDTH:
        return f"featureContract exceeds {MAX_FORECAST_INPUT_WIDTH} input values"
    expected_input = {
        "shape": [1, input_width],
        "dtype": "float32",
        "layout": "NC",
    }
    if model.get("tensorContract") != {"inputs": [expected_input]}:
        return "featureContract disagrees with tensorContract"
    if model.get("outputContract") != {"kind": "raw"}:
        return "forecast featureContract requires raw output"
    return None


def validate_workload_document(document: object) -> list[str]:
    """Apply the canonical schema and cross-field model invariants together."""
    violations = validate_document("workload-manifest.schema.json", document)
    if violations or not isinstance(document, dict):
        return violations
    disagreement = declared_models_error(document)
    if disagreement is not None:
        return [f"requirements: {disagreement}"]
    unanswerable = entry_points_error(document)
    return [] if unanswerable is None else [f"plugin.entryPoints: {unanswerable}"]


def entry_points_error(manifest: dict) -> str | None:
    """Why a plugin's entry points cannot be addressed or answered, or ``None``.

    A schema says each entry is well formed. It cannot say two entries do not
    share an id, which would make a job's address ambiguous, nor that the
    result schema an entry names is one this build ships, which would leave
    every answer from it unvalidatable (OMNI-0508).
    """
    declared = manifest.get("plugin", {}).get("entryPoints", ())
    identifiers = [entry["id"] for entry in declared]
    duplicated = sorted({name for name in identifiers if identifiers.count(name) > 1})
    if duplicated:
        return f"{', '.join(duplicated)} declared more than once"
    shipped = set(schema_names())
    unknown = sorted({entry["resultSchema"] for entry in declared} - shipped)
    if unknown:
        return f"no canonical schema named {', '.join(unknown)}"
    return None


def load_workloads(root: Path, *, strict: bool = True) -> dict[str, Workload]:
    """Load every ``<id>/manifest.json`` under ``root``, strictly validated.

    With ``strict=False`` an unloadable manifest is logged and skipped instead
    of rejecting the whole catalog.  That is the right behaviour for manifests
    the service does not own: one malformed user manifest should cost the user
    that workload, not every workload plus the service.
    """
    if not root.is_dir():
        return {}
    workloads: dict[str, Workload] = {}
    for directory in sorted(entry for entry in root.iterdir() if entry.is_dir()):
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = _load_manifest(manifest_path, directory.name)
        except ManifestError:
            if strict:
                raise
            LOGGER.warning("Skipping unloadable workload manifest %s", manifest_path)
            continue
        workloads[manifest["id"]] = Workload(id=manifest["id"], manifest=manifest)
    return workloads


def bundled_workloads_path() -> Path:
    """Resolve the immutable workload catalog in an installed package or source checkout."""
    if _PACKAGED_WORKLOADS.is_dir():
        return _PACKAGED_WORKLOADS
    if _SOURCE_WORKLOADS is not None and _SOURCE_WORKLOADS.is_dir():
        return _SOURCE_WORKLOADS
    raise FileNotFoundError("bundled workload catalog is not installed")


def merge_workloads(
    bundled: dict[str, Workload],
    user: dict[str, Workload],
) -> dict[str, Workload]:
    """Merge catalogs with immutable bundled identities taking precedence."""
    merged = dict(bundled)
    for workload_id, workload in user.items():
        merged.setdefault(workload_id, workload)
    return merged


def apply_model_bindings(
    bundled: dict[str, Workload],
    bindings: dict[str, Workload],
) -> dict[str, Workload]:
    """Apply local model variants without letting them replace profile policy.

    A trained artifact has a digest that cannot be known when the package is
    built.  The local binding therefore repeats a bundled manifest with only
    its routing and model fields changed.  Repeating the whole manifest makes
    the existing canonical schema validate it, while this comparison keeps a
    model installer from also changing permissions, defaults, UI, or pipeline
    responsibilities under a trusted built-in identity.
    """
    merged = dict(bundled)
    for profile_id, binding in sorted(bindings.items()):
        base = bundled.get(profile_id)
        if base is None:
            LOGGER.warning("Skipping model binding for unknown profile %s", profile_id)
            continue
        if _binding_changes_profile(base.manifest, binding.manifest):
            LOGGER.warning(
                "Skipping model binding that changes non-model fields for %s", profile_id
            )
            continue
        merged[profile_id] = binding
    return merged


def _binding_changes_profile(base: dict, binding: dict) -> bool:
    """Whether ``binding`` changes anything outside its model/routing slot."""
    normalized = copy.deepcopy(binding)
    base_requirements = base["requirements"]
    bound_requirements = normalized["requirements"]
    for field in _MODEL_BINDING_FIELDS:
        if field in base_requirements:
            bound_requirements[field] = copy.deepcopy(base_requirements[field])
        else:
            bound_requirements.pop(field, None)
    return normalized != base


def load_workload_catalog(
    user_root: Path,
    *,
    bundled_root: Path | None = None,
    model_bindings_root: Path | None = None,
) -> dict[str, Workload]:
    """Load built-in profiles plus user manifests; built-ins win ID collisions.

    Bundled manifests are shipped with the service, so one that fails to load
    is a packaging defect and stays fatal.  User manifests are not, and a
    single bad one must not stop the service from starting.
    """
    resolved_bundled = bundled_root or bundled_workloads_path()
    bundled = load_workloads(resolved_bundled)
    if model_bindings_root is not None:
        bundled = apply_model_bindings(
            bundled,
            load_workloads(model_bindings_root, strict=False),
        )
    return merge_workloads(bundled, load_workloads(user_root, strict=False))
