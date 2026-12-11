from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import sample_manifest, sample_plugin_manifest

from omnitensor.plugins import (
    CURRENT_MANIFEST_VERSION,
    MAX_PROTOCOL_CAPABILITIES,
    MAX_PROTOCOL_CAPABILITY_CHARS,
    ManifestCompatibilityCode,
    PluginCatalog,
    PluginManifestCompatibilityGate,
    PluginRejection,
    PluginRejectionCode,
    PluginSource,
    ResolvedPlugin,
    resolve_plugin_compatibility,
)
from omnitensor.registry import validate_workload_document
from omnitensor.state import PolicyState, PolicyStore, ProfilePolicy


def resolved(manifest, source=PluginSource.EXTERNAL):
    plugin_id = manifest["id"]
    return ResolvedPlugin(
        plugin_id,
        manifest["version"],
        source,
        "omnitensor" if source is PluginSource.BUNDLED else "external-dist",
        None if source is PluginSource.BUNDLED else "1.0.0",
        plugin_id,
        None if source is PluginSource.BUNDLED else "package:Plugin",
        Path(f"/{plugin_id}/manifest.json"),
        manifest,
    )


def forecast_manifest(plugin_id: str) -> dict:
    manifest = sample_plugin_manifest(plugin_id)
    manifest["requirements"]["accelerator"] = "gpu"
    manifest["requirements"]["acceleratorPreference"] = ["gpu"]
    manifest["requirements"]["model"] = {
        "id": "local-forecast-gpu",
        "version": "1.0.0",
        "format": "ncnn",
        "sha256": "b" * 64,
        "fullyQuantized": False,
        "minimumCompilerVersion": "0.0.0",
        "minimumRuntimeVersion": "0.0.0",
        "tensorContract": {"inputs": [{"shape": [1, 2], "dtype": "float32", "layout": "NC"}]},
        "featureContract": {
            "version": 1,
            "recipe": "forecast-v1",
            "featureNames": ["load", "queue"],
            "targetFeature": "load",
            "window": 1,
            "horizon": 1,
            "observationOrder": "oldest-first",
            "flattenOrder": "observations-then-features",
        },
        "outputContract": {"kind": "raw"},
    }
    return manifest


@pytest.mark.parametrize("source", [PluginSource.BUNDLED, PluginSource.EXTERNAL])
def test_gate_refuses_a_version_one_manifest_from_every_source(source):
    manifest = sample_manifest("old-plugin")
    manifest["manifestVersion"] = 1
    del manifest["plugin"]

    decision = PluginManifestCompatibilityGate().check(resolved(manifest, source))

    assert decision.compatible is False
    assert decision.code is ManifestCompatibilityCode.MANIFEST_VERSION
    assert decision.detail == f"runtime requires manifest version {CURRENT_MANIFEST_VERSION}"
    assert validate_workload_document(manifest) != []


def test_every_bundled_workload_is_version_two_and_declares_its_model_artifact():
    """The inventory answers "what does this need" from ``plugin.artifacts``,
    so a bundled profile that routes to a digest-pinned model declares it."""
    manifests = sorted((Path(__file__).parents[1] / "workloads").glob("*/manifest.json"))
    assert manifests
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["manifestVersion"] == CURRENT_MANIFEST_VERSION, path
        assert validate_workload_document(manifest) == [], path
        model = manifest["requirements"]["model"]
        declared = (
            [
                {"id": model["id"], "selectable": True, "version": model["version"]}
                | {"format": model["format"], "sha256": model["sha256"]}
            ]
            if model and model.get("sha256")
            else []
        )
        assert manifest["plugin"]["artifacts"] == declared, path
        assert manifest["plugin"]["entryPoint"] == manifest["id"], path
        decision = PluginManifestCompatibilityGate().check(resolved(manifest, PluginSource.BUNDLED))
        assert decision.code is ManifestCompatibilityCode.COMPATIBLE, path


def test_gate_preserves_valid_forecast_semantics_and_rejects_cross_field_drift():
    valid = forecast_manifest("valid-forecast")
    accepted = PluginManifestCompatibilityGate().check(resolved(valid, PluginSource.BUNDLED))
    assert accepted.compatible is True
    assert (
        accepted.plugin.manifest["requirements"]["model"]["featureContract"]
        == valid["requirements"]["model"]["featureContract"]
    )

    ambiguous = forecast_manifest("ambiguous-forecast")
    ambiguous["requirements"]["model"]["featureContract"]["targetFeature"] = "queue"
    refused = PluginManifestCompatibilityGate().check(resolved(ambiguous))
    assert refused.compatible is False
    assert refused.code is ManifestCompatibilityCode.MANIFEST_INVALID
    assert refused.detail == "manifest violates the runtime schema"


def test_gate_negotiates_highest_protocol_and_capability_intersection():
    manifest = sample_plugin_manifest("modern-plugin")
    manifest["plugin"]["protocol"] = {
        "minimum": 1,
        "maximum": 4,
        "capabilities": ["cancel", "progress"],
    }
    decision = PluginManifestCompatibilityGate(
        protocol_minimum=2,
        protocol_maximum=3,
        capabilities=frozenset({"cancel", "health"}),
    ).check(resolved(manifest))

    assert decision.compatible is True
    assert decision.code is ManifestCompatibilityCode.COMPATIBLE
    assert decision.detail == "manifest and runtime protocols are compatible"
    assert decision.protocol_version == 3
    assert decision.capabilities == frozenset({"cancel"})
    assert decision.plugin is not None
    assert decision.plugin is not resolved(manifest)
    assert decision.plugin.manifest == manifest
    assert decision.plugin.manifest is not manifest


@pytest.mark.parametrize(
    "change, code, detail",
    [
        (
            lambda manifest: manifest.update(manifestVersion=3),
            ManifestCompatibilityCode.MANIFEST_VERSION,
            "runtime requires manifest version 2",
        ),
        (
            lambda manifest: manifest["requirements"].update(runtimeApi=2),
            ManifestCompatibilityCode.RUNTIME_API,
            "runtime API 2 is incompatible with 1",
        ),
        (
            lambda manifest: manifest["plugin"]["protocol"].update(minimum=2, maximum=4),
            ManifestCompatibilityCode.PROTOCOL_VERSION,
            "plugin protocol 2-4 does not overlap runtime 1-1",
        ),
        (
            lambda manifest: manifest.pop("ui"),
            ManifestCompatibilityCode.MANIFEST_INVALID,
            "manifest violates the runtime schema",
        ),
    ],
)
def test_gate_rejects_incompatible_manifests_with_stable_reasons(change, code, detail):
    manifest = sample_plugin_manifest("incompatible-plugin")
    change(manifest)

    decision = PluginManifestCompatibilityGate().check(resolved(manifest))

    assert decision.compatible is False
    assert decision.code is code
    assert decision.detail == detail
    assert decision.plugin is None
    assert decision.protocol_version is None
    assert decision.capabilities == frozenset()


@pytest.mark.parametrize(
    "arguments, error, detail",
    [
        ({"runtime_api": 0}, ValueError, "runtime_api must be a positive integer"),
        ({"runtime_api": True}, ValueError, "runtime_api must be a positive integer"),
        (
            {"protocol_minimum": 2, "protocol_maximum": 1},
            ValueError,
            "protocol range must be ordered",
        ),
        ({"capabilities": set()}, TypeError, "capabilities must be a frozenset"),
        (
            {"capabilities": frozenset({"x" * (MAX_PROTOCOL_CAPABILITY_CHARS + 1)})},
            ValueError,
            f"capabilities must contain at most {MAX_PROTOCOL_CAPABILITIES}",
        ),
        (
            {
                "capabilities": frozenset(
                    str(index) for index in range(MAX_PROTOCOL_CAPABILITIES + 1)
                )
            },
            ValueError,
            f"capabilities must contain at most {MAX_PROTOCOL_CAPABILITIES}",
        ),
    ],
)
def test_gate_configuration_is_bounded(arguments, error, detail):
    with pytest.raises(error, match=detail):
        PluginManifestCompatibilityGate(**arguments)


def test_catalog_resolution_preserves_identity_rejections_and_adds_compatibility():
    compatible = resolved(sample_plugin_manifest("compatible"))
    incompatible_manifest = sample_plugin_manifest("incompatible")
    incompatible_manifest["requirements"]["runtimeApi"] = 9
    incompatible = resolved(incompatible_manifest)
    identity_rejection = PluginRejection(
        "broken", "broken-dist", PluginRejectionCode.MANIFEST_INVALID, "fixture"
    )

    catalog = resolve_plugin_compatibility(
        PluginCatalog((incompatible, compatible), (identity_rejection,))
    )

    assert [plugin.plugin_id for plugin in catalog.plugins] == ["compatible"]
    assert catalog.rejections[0] == identity_rejection
    assert catalog.rejections[1] == PluginRejection(
        "incompatible",
        "external-dist",
        PluginRejectionCode.INCOMPATIBLE,
        "runtime-api-incompatible: runtime API 9 is incompatible with 1",
    )


def test_compatibility_check_does_not_change_persisted_policy_state(tmp_path):
    manifest = sample_manifest("legacy-plugin")
    defaults = {"legacy-plugin": ProfilePolicy(True, 2)}
    store = PolicyStore(tmp_path / "policy.json", defaults)
    expected = PolicyState(
        paused=True,
        profiles={"legacy-plugin": ProfilePolicy(False, 4)},
        revision=7,
    )
    store.save(expected)

    decision = PluginManifestCompatibilityGate().check(resolved(manifest, PluginSource.BUNDLED))

    assert decision.compatible is True
    assert store.load() == expected
    assert manifest["defaults"] == {"enabled": True, "weight": 2}
