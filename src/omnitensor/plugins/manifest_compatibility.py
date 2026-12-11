"""Manifest version and runtime protocol compatibility gates."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from enum import StrEnum

from ..registry import validate_workload_document
from .identity import (
    PluginCatalog,
    PluginRejection,
    PluginRejectionCode,
    ResolvedPlugin,
)

CURRENT_MANIFEST_VERSION = 2
CURRENT_RUNTIME_API = 1
DEFAULT_PROTOCOL_MINIMUM = 1
DEFAULT_PROTOCOL_MAXIMUM = 1
MAX_PROTOCOL_CAPABILITIES = 32
MAX_PROTOCOL_CAPABILITY_CHARS = 64
DEFAULT_PROTOCOL_CAPABILITIES = frozenset({"cancel", "execute", "health", "progress"})


class ManifestCompatibilityCode(StrEnum):
    COMPATIBLE = "compatible"
    MANIFEST_VERSION = "manifest-version-incompatible"
    RUNTIME_API = "runtime-api-incompatible"
    PROTOCOL_VERSION = "protocol-version-incompatible"
    MANIFEST_INVALID = "manifest-invalid"


@dataclass(frozen=True, slots=True)
class ManifestCompatibilityDecision:
    compatible: bool
    code: ManifestCompatibilityCode
    detail: str
    plugin: ResolvedPlugin | None
    protocol_version: int | None
    capabilities: frozenset[str]


class PluginManifestCompatibilityGate:
    """Require the current manifest version and negotiate one host protocol contract."""

    def __init__(
        self,
        *,
        runtime_api: int = CURRENT_RUNTIME_API,
        protocol_minimum: int = DEFAULT_PROTOCOL_MINIMUM,
        protocol_maximum: int = DEFAULT_PROTOCOL_MAXIMUM,
        capabilities: frozenset[str] = DEFAULT_PROTOCOL_CAPABILITIES,
    ) -> None:
        _positive_integer(runtime_api, "runtime_api")
        _positive_integer(protocol_minimum, "protocol_minimum")
        _positive_integer(protocol_maximum, "protocol_maximum")
        if protocol_minimum > protocol_maximum:
            raise ValueError("protocol range must be ordered")
        _validate_capabilities(capabilities)
        self._runtime_api = runtime_api
        self._protocol_minimum = protocol_minimum
        self._protocol_maximum = protocol_maximum
        self._capabilities = capabilities

    def check(self, plugin: ResolvedPlugin) -> ManifestCompatibilityDecision:
        manifest = plugin.manifest
        version = manifest.get("manifestVersion")
        if version != CURRENT_MANIFEST_VERSION or isinstance(version, bool):
            return _rejected(
                ManifestCompatibilityCode.MANIFEST_VERSION,
                f"runtime requires manifest version {CURRENT_MANIFEST_VERSION}",
            )
        effective = copy.deepcopy(manifest)
        declared_api = effective["requirements"]["runtimeApi"]
        if type(declared_api) is not int or declared_api != self._runtime_api:
            return _rejected(
                ManifestCompatibilityCode.RUNTIME_API,
                f"runtime API {declared_api!r} is incompatible with {self._runtime_api}",
            )
        if validate_workload_document(effective):
            return _rejected(
                ManifestCompatibilityCode.MANIFEST_INVALID,
                "manifest violates the runtime schema",
            )
        protocol = effective["plugin"]["protocol"]
        minimum = max(protocol["minimum"], self._protocol_minimum)
        maximum = min(protocol["maximum"], self._protocol_maximum)
        if minimum > maximum:
            return _rejected(
                ManifestCompatibilityCode.PROTOCOL_VERSION,
                (
                    f"plugin protocol {protocol['minimum']}-{protocol['maximum']} "
                    f"does not overlap runtime {self._protocol_minimum}-{self._protocol_maximum}"
                ),
            )
        declared_capabilities = frozenset(protocol.get("capabilities", ()))
        negotiated = declared_capabilities & self._capabilities
        return ManifestCompatibilityDecision(
            True,
            ManifestCompatibilityCode.COMPATIBLE,
            "manifest and runtime protocols are compatible",
            replace(plugin, manifest=effective),
            maximum,
            negotiated,
        )


def resolve_plugin_compatibility(
    catalog: PluginCatalog,
    gate: PluginManifestCompatibilityGate | None = None,
) -> PluginCatalog:
    """Remove incompatible identities and retain stable bounded rejections."""
    checker = gate or PluginManifestCompatibilityGate()
    accepted = []
    rejected = list(catalog.rejections)
    for plugin in catalog.plugins:
        decision = checker.check(plugin)
        if decision.compatible:
            accepted.append(decision.plugin)
        else:
            rejected.append(
                PluginRejection(
                    plugin.entry_point_name,
                    plugin.distribution_name,
                    PluginRejectionCode.INCOMPATIBLE,
                    f"{decision.code}: {decision.detail}",
                )
            )
    rejected.sort(key=lambda item: (item.entry_point_name, item.distribution_name or "", item.code))
    return PluginCatalog(tuple(accepted), tuple(rejected))


def _rejected(
    code: ManifestCompatibilityCode,
    detail: str,
) -> ManifestCompatibilityDecision:
    return ManifestCompatibilityDecision(False, code, detail, None, None, frozenset())


def _positive_integer(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_capabilities(capabilities: frozenset[str]) -> None:
    if not isinstance(capabilities, frozenset):
        raise TypeError("capabilities must be a frozenset")
    if len(capabilities) > MAX_PROTOCOL_CAPABILITIES or any(
        not isinstance(capability, str)
        or not capability
        or len(capability) > MAX_PROTOCOL_CAPABILITY_CHARS
        for capability in capabilities
    ):
        raise ValueError(
            f"capabilities must contain at most {MAX_PROTOCOL_CAPABILITIES} "
            f"names of 1-{MAX_PROTOCOL_CAPABILITY_CHARS} characters"
        )
