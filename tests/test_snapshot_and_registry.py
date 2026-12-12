from __future__ import annotations

import errno
import json
import os
from pathlib import Path

import pytest
from conftest import (
    add_pcie_tpu,
    sample_manifest,
    sample_plugin_manifest,
    snapshot_blocks,
    write_workload,
)

import omnitensor.kernel_telemetry as kernel_telemetry
import omnitensor.plugins.telemetry as plugin_telemetry
import omnitensor.registry as registry
import omnitensor.snapshot as snapshot_module
from omnitensor.discovery import detect_devices
from omnitensor.plugins import PluginTelemetryRegistry
from omnitensor.registry import (
    ManifestError,
    bundled_workloads_path,
    load_workload_catalog,
    load_workloads,
    merge_workloads,
    validate_document,
)
from omnitensor.snapshot import build_snapshot, write_snapshot


def test_snapshot_version_owners_match_the_exact_v1_schema():
    schema = registry.load_schema("runtime-snapshot.schema.json")

    assert snapshot_module.SNAPSHOT_VERSION == schema["properties"]["version"]["const"] == 1
    assert (
        plugin_telemetry.PLUGIN_TELEMETRY_CONTRACT_VERSION
        == snapshot_module.PLUGIN_TELEMETRY_VERSION
        == schema["properties"]["pluginTelemetry"]["properties"]["version"]["const"]
        == 1
    )
    assert (
        kernel_telemetry.AGGREGATE_VERSION
        == schema["properties"]["kernelTelemetry"]["properties"]["version"]["const"]
        == 1
    )


@pytest.mark.parametrize("epoch_seconds", [0.0, -1.0])
def test_snapshot_default_timestamp_floors_at_the_first_epoch_millisecond(
    fake_nodes, monkeypatch, epoch_seconds
):
    add_pcie_tpu(fake_nodes)
    monkeypatch.setattr(snapshot_module.time, "time", lambda: epoch_seconds)

    document = build_snapshot(
        devices=detect_devices(fake_nodes), metrics={}, profiles={}, **snapshot_blocks()
    )

    assert document["generatedAt"] == 1


def test_snapshot_metric_conversion_and_refusal_are_exact(fake_nodes):
    add_pcie_tpu(fake_nodes)
    devices = detect_devices(fake_nodes)

    document = build_snapshot(
        devices=devices,
        metrics={"queueDepth": 7.9, "runningProfiles": "3"},
        profiles={},
        generated_at_ms=1,
        **snapshot_blocks(),
    )

    assert document["metrics"] == {"queueDepth": 7, "runningProfiles": 3}
    with pytest.raises(ValueError) as caught:
        build_snapshot(
            devices=devices,
            metrics={"queueDepth": None},
            profiles={},
            generated_at_ms=1,
            **snapshot_blocks(),
        )
    assert str(caught.value) == "metrics queueDepth is not an integer: None"


def test_omni_0701_a_queue_depth_past_the_old_maximum_is_a_valid_snapshot(fake_nodes):
    """The schema once capped ``metrics.queueDepth`` at 1000000, so a longer
    queue made the whole snapshot invalid and unpublishable."""
    add_pcie_tpu(fake_nodes)

    snapshot = build_snapshot(
        devices=detect_devices(fake_nodes),
        metrics={"queueDepth": 5_000_000, "runningProfiles": 0},
        profiles={},
        generated_at_ms=1,
        **snapshot_blocks(),
    )

    assert snapshot["metrics"]["queueDepth"] == 5_000_000
    assert validate_document("runtime-snapshot.schema.json", snapshot) == []


def test_omni_0702_counts_and_plugins_past_the_old_maxima_are_a_valid_snapshot(fake_nodes):
    """The schema capped ``profiles.*.queued`` and ``queuedJobs`` at 1000000,
    ``activeJobs`` at 1024, ``runningProfiles`` at 128 and the plugin list at
    128, so a bigger runtime could publish nothing at all."""
    add_pcie_tpu(fake_nodes)
    telemetry = PluginTelemetryRegistry()
    for index in range(200):
        telemetry.register(f"plugin-{index}")
    documents = telemetry.documents()
    documents[0]["queuedJobs"] = 5_000_000
    documents[0]["activeJobs"] = 5_000

    snapshot = build_snapshot(
        devices=detect_devices(fake_nodes),
        metrics={"queueDepth": 0, "runningProfiles": 500},
        profiles={"hardware-health": {"status": "running", "queued": 5_000_000, "detail": "x"}},
        generated_at_ms=1,
        **snapshot_blocks(plugin_telemetry=documents),
    )

    assert snapshot["metrics"]["runningProfiles"] == 500
    assert len(snapshot["pluginTelemetry"]["plugins"]) == 200
    assert validate_document("runtime-snapshot.schema.json", snapshot) == []


def test_omni_0705_profiles_past_the_old_256_are_a_valid_snapshot(fake_nodes):
    """The schema capped ``profiles`` at 256 properties, so a runtime with more
    installed profiles could publish no snapshot at all."""
    add_pcie_tpu(fake_nodes)
    profiles = {
        f"profile-{index:03d}": {"status": "idle", "queued": 0, "detail": "x"}
        for index in range(257)
    }

    snapshot = build_snapshot(
        devices=detect_devices(fake_nodes),
        metrics={},
        profiles=profiles,
        generated_at_ms=1,
        **snapshot_blocks(),
    )

    assert len(snapshot["profiles"]) == 257
    assert validate_document("runtime-snapshot.schema.json", snapshot) == []


def test_omni_0708_kernel_series_past_the_old_64_are_a_valid_snapshot(fake_nodes):
    """The schema capped kernel histograms, their buckets and counters at 64,
    so a helper exporting one more published no snapshot at all."""
    add_pcie_tpu(fake_nodes)
    aggregate = kernel_telemetry.KernelAggregate(
        kernel_telemetry.KernelTelemetryState.READY,
        histograms=tuple(
            kernel_telemetry.LatencyHistogram(f"h-{index}", "us", (1,) * 70) for index in range(70)
        ),
        counters=tuple(kernel_telemetry.KernelCounter(f"c-{index}", index) for index in range(70)),
    )

    snapshot = build_snapshot(
        devices=detect_devices(fake_nodes),
        metrics={},
        profiles={},
        generated_at_ms=1,
        **snapshot_blocks(kernel_telemetry=aggregate.document()),
    )

    assert len(snapshot["kernelTelemetry"]["histograms"]) == 70
    assert len(snapshot["kernelTelemetry"]["counters"]) == 70
    assert validate_document("runtime-snapshot.schema.json", snapshot) == []


def test_snapshot_is_contract_valid_and_written_atomically(fake_nodes, tmp_path):
    add_pcie_tpu(fake_nodes)
    devices = detect_devices(fake_nodes)
    snapshot = build_snapshot(
        devices=devices,
        metrics={"queueDepth": 3, "runningProfiles": 1},
        profiles={"hardware-health": {"status": "running", "queued": 3, "detail": "sampling"}},
        generated_at_ms=1_700_000_000_000,
        **snapshot_blocks(),
    )
    assert snapshot["version"] == 1
    assert snapshot["devices"][0]["backend"] == "tpu"
    assert "load" not in snapshot["metrics"]

    target = tmp_path / "state/runtime-snapshot.json"
    write_snapshot(target, snapshot)
    assert json.loads(target.read_text()) == snapshot
    leftovers = [entry for entry in target.parent.iterdir() if entry.name.startswith(".snapshot-")]
    assert leftovers == []


def test_snapshot_optionally_publishes_versioned_bounded_plugin_telemetry(fake_nodes):
    add_pcie_tpu(fake_nodes)
    telemetry = PluginTelemetryRegistry()
    telemetry.register("hardware-health")

    snapshot = build_snapshot(
        devices=detect_devices(fake_nodes),
        metrics={},
        profiles={},
        generated_at_ms=1,
        **snapshot_blocks(plugin_telemetry=telemetry.documents()),
    )

    assert snapshot["pluginTelemetry"] == {
        "version": 1,
        "plugins": telemetry.documents(),
    }
    assert validate_document("runtime-snapshot.schema.json", snapshot) == []


@pytest.mark.parametrize(
    "block", ["inputs", "selectedFiles", "kernelTelemetry", "pluginTelemetry", "policy"]
)
def test_a_snapshot_missing_any_block_is_refused(fake_nodes, block):
    """Every block is required: there is no shorter version-one shape."""
    add_pcie_tpu(fake_nodes)

    snapshot = build_snapshot(
        devices=detect_devices(fake_nodes),
        metrics={},
        profiles={},
        generated_at_ms=1,
        **snapshot_blocks(),
    )
    snapshot.pop(block)

    assert validate_document("runtime-snapshot.schema.json", snapshot) != []


def test_snapshot_publishes_bounded_kernel_telemetry(fake_nodes):
    add_pcie_tpu(fake_nodes)
    kernel = {
        "version": 1,
        "state": "ready",
        "detail": "",
        "collectedAtMs": 1_700_000_000_000,
        "histograms": [
            {"name": "runq_latency_us", "unit": "us", "buckets": [3, 9, 1]},
            {"name": "block_latency_us", "unit": "us", "buckets": [2, 0, 1]},
        ],
        "counters": [],
    }

    snapshot = build_snapshot(
        devices=detect_devices(fake_nodes),
        metrics={},
        profiles={},
        generated_at_ms=1,
        **snapshot_blocks(kernel_telemetry=kernel),
    )

    assert snapshot["kernelTelemetry"] == kernel
    assert validate_document("runtime-snapshot.schema.json", snapshot) == []


def test_snapshot_with_no_devices_is_rejected_by_contract(tmp_path):
    with pytest.raises(ValueError, match="devices"):
        build_snapshot(devices=[], metrics={}, profiles={}, **snapshot_blocks())


@pytest.mark.parametrize("bad", [None, "garbage", 3 + 4j, float("nan"), [1]])
def test_snapshot_raises_value_error_for_non_integer_metrics(fake_nodes, bad):
    add_pcie_tpu(fake_nodes)
    devices = detect_devices(fake_nodes)
    with pytest.raises(ValueError):
        build_snapshot(
            devices=devices, metrics={"queueDepth": bad}, profiles={}, **snapshot_blocks()
        )


def test_registry_wraps_malformed_json_in_manifest_error(tmp_path):
    directory = tmp_path / "broken-workload"
    directory.mkdir()
    (directory / "manifest.json").write_text("{nope")
    with pytest.raises(ManifestError, match="invalid JSON"):
        load_workloads(tmp_path)


def test_registry_wraps_filesystem_errors_in_manifest_error(tmp_path, monkeypatch):
    write_workload(tmp_path, sample_manifest())
    manifest_path = tmp_path / "sample-workload/manifest.json"
    original = Path.open

    def explode(self, *args, **kwargs):
        if self == manifest_path:
            raise OSError(errno.EIO, "device is gone")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", explode)
    with pytest.raises(ManifestError, match="unreadable manifest"):
        registry._load_manifest(manifest_path, "sample-workload")


def test_registry_rejects_an_oversized_manifest_without_reading_it_whole(tmp_path):
    write_workload(tmp_path, sample_manifest())
    manifest_path = tmp_path / "sample-workload/manifest.json"
    manifest_path.write_bytes(b" " * (registry.MAX_MANIFEST_BYTES + 1))
    with pytest.raises(ManifestError, match="exceeds"):
        load_workloads(tmp_path)


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses file permissions")
def test_registry_wraps_unreadable_manifest_in_manifest_error(tmp_path):
    write_workload(tmp_path, sample_manifest())
    (tmp_path / "sample-workload/manifest.json").chmod(0o000)
    with pytest.raises(ManifestError, match="unreadable manifest"):
        load_workloads(tmp_path)


def test_registry_loads_valid_manifests_and_preference(tmp_path):
    write_workload(tmp_path, sample_manifest())
    write_workload(
        tmp_path, sample_manifest("gpu-workload", accelerator="gpu", acceleratorPreference=["gpu"])
    )
    workloads = load_workloads(tmp_path)
    assert sorted(workloads) == ["gpu-workload", "sample-workload"]
    assert workloads["sample-workload"].preference == ("tpu", "npu", "gpu")
    assert workloads["gpu-workload"].preference == ("gpu",)
    assert workloads["gpu-workload"].accelerator == "gpu"


def test_registry_loads_a_strict_plugin_manifest_v2(tmp_path):
    manifest = sample_plugin_manifest()
    manifest["plugin"]["artifacts"] = [
        {
            "id": "sample-model",
            "version": "1.2.3",
            "format": "tflite-edgetpu",
            "sha256": "a" * 64,
            "selectable": True,
        }
    ]
    manifest["plugin"]["permissions"] = ["read:/sys/class/hwmon/*"]
    manifest["plugin"]["triggers"] = ["manual", "periodic"]
    write_workload(tmp_path, manifest)

    workload = load_workloads(tmp_path)["sample-plugin"]

    assert workload.manifest["manifestVersion"] == 2
    assert workload.manifest["plugin"] == manifest["plugin"]


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda manifest: manifest.pop("plugin"), "plugin"),
        (lambda manifest: manifest["plugin"].update({"unknown": True}), "unknown"),
        (lambda manifest: manifest["plugin"].update({"entryPoint": "Bad.Entry"}), "entryPoint"),
        (lambda manifest: manifest["plugin"].update({"triggers": []}), "triggers"),
        (
            lambda manifest: manifest["plugin"].update({"triggers": ["manual", "manual"]}),
            "triggers",
        ),
        (
            lambda manifest: manifest["plugin"].update({"permissions": ["ambient-root"]}),
            "permissions",
        ),
        (lambda manifest: manifest["plugin"]["protocol"].update({"minimum": 0}), "minimum"),
        (
            lambda manifest: manifest["plugin"]["artifacts"].append(
                {
                    "id": "model",
                    "version": "1.0.0",
                    "format": "onnx",
                    "sha256": "bad",
                }
            ),
            "sha256",
        ),
    ],
)
def test_plugin_manifest_v2_rejects_unbounded_or_malformed_contracts(
    tmp_path,
    mutate,
    expected,
):
    manifest = sample_plugin_manifest()
    mutate(manifest)
    write_workload(tmp_path, manifest)
    with pytest.raises(ManifestError, match=expected):
        load_workloads(tmp_path)


def test_registry_refuses_a_version_one_manifest(tmp_path):
    manifest = sample_manifest()
    manifest["manifestVersion"] = 1
    del manifest["plugin"]
    write_workload(tmp_path, manifest)
    with pytest.raises(ManifestError, match="manifestVersion: 2 was expected"):
        load_workloads(tmp_path)


def test_registry_default_preference_when_omitted(tmp_path):
    manifest = sample_manifest()
    del manifest["requirements"]["acceleratorPreference"]
    write_workload(tmp_path, manifest)
    assert load_workloads(tmp_path)["sample-workload"].preference == ("gpu", "npu", "tpu")


@pytest.mark.parametrize(
    ("accelerator", "preference"),
    [
        ("gpu", ["tpu", "npu", "gpu"]),
        ("tpu", ["gpu"]),
        ("npu", ["gpu", "npu"]),
    ],
)
def test_registry_rejects_preference_not_led_by_the_designed_for_accelerator(
    tmp_path,
    accelerator,
    preference,
):
    """The applet's own manifest checker enforces this; so must the schema."""
    manifest = sample_manifest(accelerator=accelerator, acceleratorPreference=preference)
    write_workload(tmp_path, manifest)
    with pytest.raises(ManifestError, match="acceleratorPreference"):
        load_workloads(tmp_path)


@pytest.mark.parametrize(
    ("accelerator", "preference"),
    [
        ("tpu", ["tpu", "npu", "gpu"]),
        ("npu", ["npu", "gpu"]),
        ("gpu", ["gpu"]),
    ],
)
def test_registry_accepts_preference_led_by_the_designed_for_accelerator(
    tmp_path,
    accelerator,
    preference,
):
    manifest = sample_manifest(accelerator=accelerator, acceleratorPreference=preference)
    write_workload(tmp_path, manifest)
    assert load_workloads(tmp_path)["sample-workload"].preference == tuple(preference)


def test_bundled_catalog_leads_every_preference_with_its_own_accelerator():
    """Every shipped manifest must satisfy the rule the applet already applies."""
    for workload in load_workloads(bundled_workloads_path()).values():
        assert workload.preference[0] == workload.accelerator


def test_registry_rejects_invalid_manifest(tmp_path):
    bad = sample_manifest()
    bad["requirements"]["accelerator"] = "edge-tpu"
    write_workload(tmp_path, bad)
    with pytest.raises(ManifestError, match="accelerator"):
        load_workloads(tmp_path)


def test_registry_rejects_id_directory_mismatch(tmp_path):
    manifest = sample_manifest()
    directory = tmp_path / "other-name"
    directory.mkdir()
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ManifestError, match="directory"):
        load_workloads(tmp_path)


def test_registry_missing_root_is_empty(tmp_path):
    assert load_workloads(tmp_path / "missing") == {}


def test_bundled_catalog_matches_the_cinnamon_profiles():
    workloads = load_workloads(bundled_workloads_path())
    assert sorted(workloads) == [
        "build-advisor",
        "desktop-context",
        "document-intelligence",
        "hardware-health",
        "low-light-enhancement",
        "network-peripherals",
        "resource-scheduler",
        "storage-intelligence",
        "visual-library",
    ]


def test_packaged_workload_catalog_wins_over_source_fallback(monkeypatch, tmp_path):
    packaged = tmp_path / "packaged"
    source = tmp_path / "source"
    packaged.mkdir()
    source.mkdir()
    monkeypatch.setattr(registry, "_PACKAGED_WORKLOADS", packaged)
    monkeypatch.setattr(registry, "_SOURCE_WORKLOADS", source)
    assert bundled_workloads_path() == packaged


def test_source_workload_catalog_is_used_in_editable_checkout(monkeypatch, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr(registry, "_PACKAGED_WORKLOADS", tmp_path / "missing")
    monkeypatch.setattr(registry, "_SOURCE_WORKLOADS", source)
    assert bundled_workloads_path() == source


def test_missing_bundled_workload_catalog_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "_PACKAGED_WORKLOADS", tmp_path / "missing")
    monkeypatch.setattr(registry, "_SOURCE_WORKLOADS", None)
    with pytest.raises(FileNotFoundError) as excinfo:
        bundled_workloads_path()
    assert str(excinfo.value) == "bundled workload catalog is not installed"


def test_workload_catalog_adds_user_profiles_but_bundled_ids_win(tmp_path):
    bundled_root = tmp_path / "bundled"
    user_root = tmp_path / "user"
    bundled = sample_manifest("shared-profile")
    user_collision = sample_manifest("shared-profile")
    user_collision["defaults"]["weight"] = 5
    user_only = sample_manifest("user-profile")
    write_workload(bundled_root, bundled)
    write_workload(user_root, user_collision)
    write_workload(user_root, user_only)

    catalog = load_workload_catalog(user_root, bundled_root=bundled_root)

    assert sorted(catalog) == ["shared-profile", "user-profile"]
    assert catalog["shared-profile"].default_policy().weight == 2


def test_combined_catalog_keeps_every_workload_with_no_count_ceiling():
    """OMNI-0705: the merged catalogue has no published or enforced maximum."""
    bundled = {f"bundled-{index}": object() for index in range(128)}
    merged = merge_workloads(bundled, {"user-extra": object()})
    assert len(merged) == 129
    assert "user-extra" in merged


def test_packaged_schema_wins_over_source_fallback(monkeypatch, tmp_path):
    packaged = tmp_path / "package-schemas"
    source = tmp_path / "source-schemas"
    packaged.mkdir()
    source.mkdir()
    name = "contract.schema.json"
    (packaged / name).write_text('{"type":"integer"}')
    (source / name).write_text('{"type":"string"}')
    monkeypatch.setattr(registry, "_PACKAGED_SCHEMAS", packaged)
    monkeypatch.setattr(registry, "_SOURCE_SCHEMAS", source)

    assert validate_document(name, 7) == []
    assert validate_document(name, "wrong")


def test_source_schema_is_used_in_editable_checkout(monkeypatch, tmp_path):
    source = tmp_path / "source-schemas"
    source.mkdir()
    name = "contract.schema.json"
    (source / name).write_text('{"type":"integer"}')
    monkeypatch.setattr(registry, "_PACKAGED_SCHEMAS", tmp_path / "missing")
    monkeypatch.setattr(registry, "_SOURCE_SCHEMAS", source)

    assert validate_document(name, 7) == []


def test_schema_updates_apply_without_restart(monkeypatch, tmp_path):
    packaged = tmp_path / "package-schemas"
    packaged.mkdir()
    name = "contract.schema.json"
    path = packaged / name
    monkeypatch.setattr(registry, "_PACKAGED_SCHEMAS", packaged)
    monkeypatch.setattr(registry, "_SOURCE_SCHEMAS", None)

    path.write_text('{"type":"integer"}')
    assert validate_document(name, 7) == []
    path.write_text('{"type":"string"}')
    assert validate_document(name, 7)


def test_missing_canonical_schema_never_uses_unrelated_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "_PACKAGED_SCHEMAS", tmp_path / "missing")
    monkeypatch.setattr(registry, "_SOURCE_SCHEMAS", None)
    with pytest.raises(FileNotFoundError, match="canonical schema is not installed"):
        registry.load_schema("contract.schema.json")


def test_catalog_skips_one_bad_user_manifest_and_keeps_the_rest(tmp_path, caplog):
    """One invalid user manifest used to crash-loop the whole unit."""
    bundled = tmp_path / "bundled"
    user = tmp_path / "user"
    write_workload(bundled, sample_manifest("bundled-workload"))
    write_workload(user, sample_manifest("good-workload"))
    broken = user / "broken-workload"
    broken.mkdir()
    (broken / "manifest.json").write_text("{nope", encoding="utf-8")

    with caplog.at_level("WARNING"):
        catalog = load_workload_catalog(user, bundled_root=bundled)

    assert sorted(catalog) == ["bundled-workload", "good-workload"]
    assert "broken-workload" in caplog.text


def test_catalog_skips_an_oversized_user_manifest(tmp_path):
    bundled = tmp_path / "bundled"
    user = tmp_path / "user"
    write_workload(bundled, sample_manifest("bundled-workload"))
    write_workload(user, sample_manifest("huge-workload"))
    (user / "huge-workload/manifest.json").write_bytes(b" " * (registry.MAX_MANIFEST_BYTES + 1))

    assert sorted(load_workload_catalog(user, bundled_root=bundled)) == ["bundled-workload"]


def test_catalog_still_rejects_a_bad_bundled_manifest(tmp_path):
    """A bundled manifest is shipped with the service; a bad one is a defect."""
    bundled = tmp_path / "bundled"
    user = tmp_path / "user"
    user.mkdir()
    write_workload(bundled, sample_manifest("bundled-workload"))
    (bundled / "bundled-workload/manifest.json").write_text("{nope", encoding="utf-8")

    with pytest.raises(ManifestError):
        load_workload_catalog(user, bundled_root=bundled)


def test_validators_are_compiled_once_per_schema_revision(monkeypatch, tmp_path):
    """Recompiling per D-Bus call and per two-second snapshot is pure overhead."""
    packaged = tmp_path / "package-schemas"
    packaged.mkdir()
    name = "cached.schema.json"
    path = packaged / name
    monkeypatch.setattr(registry, "_PACKAGED_SCHEMAS", packaged)
    monkeypatch.setattr(registry, "_SOURCE_SCHEMAS", None)
    compiled = []
    original = registry.jsonschema.Draft202012Validator

    def counting(schema):
        compiled.append(schema)
        return original(schema)

    monkeypatch.setattr(registry.jsonschema, "Draft202012Validator", counting)

    path.write_text('{"type":"integer"}')
    for _ in range(5):
        assert validate_document(name, 7) == []
    assert len(compiled) == 1

    path.write_text('{"type":"string"}')
    assert validate_document(name, 7)
    assert len(compiled) == 2


def test_a_transiently_missing_schema_keeps_the_last_good_validator(monkeypatch, tmp_path):
    """apply_command_text must never raise, including mid schema replacement."""
    packaged = tmp_path / "package-schemas"
    packaged.mkdir()
    name = "transient.schema.json"
    path = packaged / name
    monkeypatch.setattr(registry, "_PACKAGED_SCHEMAS", packaged)
    monkeypatch.setattr(registry, "_SOURCE_SCHEMAS", None)

    path.write_text('{"type":"integer"}')
    assert validate_document(name, 7) == []

    path.unlink()
    assert validate_document(name, 7) == []
    assert validate_document(name, "seven")


def test_an_unparsable_replacement_keeps_the_last_good_validator(monkeypatch, tmp_path, caplog):
    packaged = tmp_path / "package-schemas"
    packaged.mkdir()
    name = "corrupt.schema.json"
    path = packaged / name
    monkeypatch.setattr(registry, "_PACKAGED_SCHEMAS", packaged)
    monkeypatch.setattr(registry, "_SOURCE_SCHEMAS", None)

    path.write_text('{"type":"integer"}')
    assert validate_document(name, 7) == []

    path.write_text("{ this is not json")
    with caplog.at_level("WARNING"):
        assert validate_document(name, 7) == []
    assert name in caplog.text


def test_a_schema_that_was_never_readable_still_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "_PACKAGED_SCHEMAS", tmp_path / "missing")
    monkeypatch.setattr(registry, "_SOURCE_SCHEMAS", None)
    with pytest.raises(FileNotFoundError):
        validate_document("never-present.schema.json", 7)


def test_a_manifest_may_declare_a_model_digest(tmp_path):
    manifest = sample_manifest("digest-workload", accelerator="gpu", acceleratorPreference=["gpu"])
    manifest["requirements"]["model"] = {
        "id": "sample-model",
        "version": "1.2.3",
        "format": "ncnn",
        "sha256": "a" * 64,
        "fullyQuantized": True,
        "minimumCompilerVersion": "1.0.0",
        "minimumRuntimeVersion": "1.0.0",
    }
    write_workload(tmp_path, manifest)

    workload = load_workloads(tmp_path)["digest-workload"]

    assert workload.model["sha256"] == "a" * 64


def test_a_malformed_model_digest_is_rejected(tmp_path):
    manifest = sample_manifest("bad-digest", accelerator="gpu", acceleratorPreference=["gpu"])
    manifest["requirements"]["model"] = {
        "id": "sample-model",
        "version": "1.2.3",
        "format": "ncnn",
        "sha256": "not-a-digest",
        "fullyQuantized": True,
        "minimumCompilerVersion": "1.0.0",
        "minimumRuntimeVersion": "1.0.0",
    }
    write_workload(tmp_path, manifest)
    with pytest.raises(ManifestError, match="sha256"):
        load_workloads(tmp_path)


def test_a_manifest_without_a_model_digest_still_loads(tmp_path):
    """The field is optional so manifests written before it keep working."""
    write_workload(tmp_path, sample_manifest())
    assert load_workloads(tmp_path)["sample-workload"].model is None


def test_an_unchanged_snapshot_is_not_revalidated_against_the_schema(monkeypatch, fake_nodes):
    """OMNI-0386: an idle runtime revalidated the same 7.5 KB document forever."""
    from omnitensor import snapshot as snapshot_module

    calls = []
    real = snapshot_module.validate_document

    def counting(name, document):
        calls.append(name)
        return real(name, document)

    monkeypatch.setattr(snapshot_module, "validate_document", counting)
    monkeypatch.setattr(snapshot_module, "_LAST_VALIDATED", None)

    add_pcie_tpu(fake_nodes)
    devices = detect_devices(fake_nodes)

    first = snapshot_module.build_snapshot(
        devices=devices,
        profiles={},
        metrics={},
        generated_at_ms=1,
        **snapshot_blocks(),
    )
    assert len(calls) == 1

    later = snapshot_module.build_snapshot(
        devices=devices,
        profiles={},
        metrics={},
        generated_at_ms=2,
        **snapshot_blocks(),
    )
    assert len(calls) == 1, "only generatedAt moved"
    assert later["generatedAt"] != first["generatedAt"]

    # Anything else in the document and it is checked again.
    snapshot_module.build_snapshot(
        devices=devices,
        profiles={},
        metrics={"queueDepth": 1, "runningProfiles": 0},
        generated_at_ms=3,
        **snapshot_blocks(),
    )
    assert len(calls) == 2
