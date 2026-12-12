"""OMNI-0712: text the runtime tells back carries no string maximum."""

from __future__ import annotations

from omnitensor.registry import load_schema


def _maxima(node, path=""):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "maxLength":
                yield path
            else:
                yield from _maxima(value, f"{path}/{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _maxima(value, f"{path}/{index}")


def test_artifact_reason_secret_keys_and_kernel_series_names_have_no_max_length():
    inventory = list(_maxima(load_schema("plugin-inventory.schema.json")))
    snapshot = list(_maxima(load_schema("runtime-snapshot.schema.json")))

    assert not [p for p in inventory if p.endswith("/reason")]
    assert not [p for p in inventory if "secretConfigurationKeys" in p]
    assert not [
        p for p in snapshot if "kernelTelemetry" in p or "/histograms" in p or "/counters" in p
    ]
