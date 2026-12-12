"""Persistent policy state: profile intent, pause flag, and revision.

The revision implements the optimistic-concurrency contract shared with the
applet: every applied command increments it, and a command whose
``expectedRevision`` does not match is rejected so the applet refreshes and
retries.  Persistence is atomic (temp file + ``os.replace``) so a crashed
write can never corrupt the state the next start loads.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .atomicio import write_json_atomic
from .plugin_admission import DEFAULT_MAX_CONCURRENT, MAX_CONCURRENT_LIMIT

MIN_WEIGHT = 1
MAX_WEIGHT = 5
MAX_DEVICE_CHOICES = 128
MAX_MODEL_CHOICES = 128
# No ceiling on stored policy: the snapshot contract no longer caps how many
# profiles it publishes, so policy for a profile that exists is policy this
# file keeps.
MAX_PROFILES = None
GPU_DEVICE_ID_PATTERN = re.compile(r"^gpu-renderD[0-9]{1,6}$")
# Which device ids each accelerator kind publishes, as discovery spells them.
# A default for a kind is one of that kind's ids, or it is not a default.
DEVICE_ID_PATTERNS = {
    "gpu": GPU_DEVICE_ID_PATTERN,
    "npu": re.compile(r"^npu-accel[0-9]{1,6}$"),
    "tpu": re.compile(r"^tpu-(?:pcie-[0-9]{1,6}|usb)$"),
}
ACCELERATOR_KINDS = tuple(DEVICE_ID_PATTERNS)
# An artifact id as the manifests write them, which is what a model choice
# names: the manifest pins the digest, so a choice this pattern accepts is
# still refused unless that workload's manifest declares it.
MODEL_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
PROFILE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,79}$")
# llama.cpp's "every layer". A budget of 0 is not offered: it places no layer
# on the GPU, which is the CPU-only load this runtime refuses.
ALL_GPU_LAYERS = -1
# The width of llama.cpp's `n_gpu_layers` (a C int), not a policy ceiling: a
# budget above a model's layer count already means every layer.
MAX_GPU_LAYERS = 2**31 - 1


def _clamp_weight(value: object, fallback: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        return fallback
    return max(MIN_WEIGHT, min(MAX_WEIGHT, value))


def _sanitized_revision(value: object) -> int:
    # bool is an int subclass; JSON true/false must not become a revision.
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


@dataclass
class ProfilePolicy:
    enabled: bool
    weight: int


@dataclass
class PolicyState:
    paused: bool = False
    profiles: dict[str, ProfilePolicy] = field(default_factory=dict)
    device_choices: dict[str, str] = field(default_factory=dict)
    # Which model a person chose for a profile. Absent means the workload runs
    # what its qualification receipt defaults to — which is not the same fact
    # as having chosen that model, and a client draws the two differently.
    model_choices: dict[str, str] = field(default_factory=dict)
    # The device each accelerator kind's work runs on unless a profile pins
    # another, keyed by kind ("gpu", "npu", "tpu"). An absent kind means the
    # runtime chooses. A person sets it once for the whole desk: the card that
    # drives the monitors is a poor place for a compute job, because one hung
    # submission resets that card and takes the display server with it. It
    # replaced the unit variables OMNITENSOR_GPU_DEVICE, OMNITENSOR_NPU_DEVICE
    # and OMNITENSOR_TPU_DEVICE, which no client could change (OMNI-0684).
    default_devices: dict[str, str] = field(default_factory=dict)
    # How many plugin jobs may run at once across every plugin, when a person
    # chose. Absent means the runtime's own width. It was the unit environment
    # variable OMNITENSOR_PLUGIN_SLOTS, which no client could change (OMNI-0676).
    plugin_slots: int | None = None
    # How many model layers a llama.cpp load places on the GPU, for every
    # workload unless its own choice says otherwise. Absent means the
    # runtime's own: every layer. It was the unit environment variable
    # OMNITENSOR_GPU_LAYERS, shared by every workload and settable by no
    # client (OMNI-0675).
    gpu_layers: int | None = None
    gpu_layer_choices: dict[str, int] = field(default_factory=dict)
    revision: int = 0

    def device_for(self, profile_id: str | None, kind: str = "gpu") -> str | None:
        """The device this profile's work of one kind runs on, or None when the
        runtime chooses.

        A profile's own pin outranks the default for its kind, which is what
        makes the default a default rather than a second pin to keep in
        agreement. Pins name GPUs only, so an NPU or TPU lane follows its
        kind's default.
        """
        own = None if profile_id is None or kind != "gpu" else self.device_choices.get(profile_id)
        return own if own is not None else self.default_devices.get(kind)

    def gpu_layers_for(self, profile_id: str | None) -> int | None:
        """This profile's GPU layer budget, or None when the runtime chooses.

        The profile's own value, else the global one — the same order
        :meth:`device_for` resolves a card in.
        """
        own = None if profile_id is None else self.gpu_layer_choices.get(profile_id)
        return own if own is not None else self.gpu_layers

    def snapshot_document(self) -> dict:
        """The policy a client renders, as the published snapshot carries it.

        The same fields as :meth:`portfolio`, shaped for the snapshot contract:
        the device choice sits on the profile it belongs to rather than in a
        map beside it, because a client draws one row per profile — and the
        revision travels, so a client that has read a snapshot never has to
        guess what to send as ``expectedRevision``.
        """
        profiles = {}
        for profile_id, policy in sorted(self.profiles.items()):
            entry = {"enabled": policy.enabled, "weight": policy.weight}
            device_id = self.device_choices.get(profile_id)
            if device_id is not None:
                entry["deviceId"] = device_id
            model_id = self.model_choices.get(profile_id)
            if model_id is not None:
                entry["modelId"] = model_id
            gpu_layers = self.gpu_layer_choices.get(profile_id)
            if gpu_layers is not None:
                entry["gpuLayers"] = gpu_layers
            profiles[profile_id] = entry
        document = {
            "revision": self.revision,
            "paused": self.paused,
            # Published whether or not a person chose, so a client can say
            # what handing the choice back comes to without guessing it.
            "runtimePluginSlots": DEFAULT_MAX_CONCURRENT,
            "profiles": profiles,
        }
        if self.default_devices:
            document["defaultDevices"] = dict(sorted(self.default_devices.items()))
        if self.plugin_slots is not None:
            document["pluginSlots"] = self.plugin_slots
        if self.gpu_layers is not None:
            document["gpuLayers"] = self.gpu_layers
        return document

    def portfolio(self) -> dict:
        return {
            "paused": self.paused,
            "profiles": {
                profile_id: {"enabled": policy.enabled, "weight": policy.weight}
                for profile_id, policy in sorted(self.profiles.items())
            },
            "deviceChoices": dict(sorted(self.device_choices.items())),
            "modelChoices": dict(sorted(self.model_choices.items())),
            "defaultDevices": dict(sorted(self.default_devices.items())),
            "pluginSlots": self.plugin_slots,
            "gpuLayers": self.gpu_layers,
            "gpuLayerChoices": dict(sorted(self.gpu_layer_choices.items())),
        }


def default_device_valid(kind: object, device_id: object) -> bool:
    """Whether ``device_id`` is spelled the way discovery spells ``kind``'s ids."""
    pattern = DEVICE_ID_PATTERNS.get(kind) if isinstance(kind, str) else None
    return pattern is not None and isinstance(device_id, str) and bool(pattern.fullmatch(device_id))


def gpu_layers_value(value: object) -> int | None:
    """A GPU layer budget a person may choose, or None for anything else.

    -1 for every layer, or a whole number of layers from 1. Zero places no
    layer on the GPU at all, and a bool is not a number here.
    """
    if type(value) is int and (value == ALL_GPU_LAYERS or 1 <= value <= MAX_GPU_LAYERS):
        return value
    return None


def plugin_slots_value(value: object) -> int | None:
    """A width a person may choose, or None for anything else.

    Whole numbers from 1 to the pool's own limit. A bool is not a number here,
    though Python counts it as one.
    """
    if type(value) is int and 1 <= value <= MAX_CONCURRENT_LIMIT:
        return value
    return None


def _adopt_stored_profiles(profiles: dict[str, ProfilePolicy], supplied: dict) -> None:
    """Keep policy for profiles this store has no default for.

    Defaults come from the workload catalog, which is read at construction and
    knows nothing of the plugins discovered afterwards.  Seeding from defaults
    alone therefore dropped every adopted plugin profile on restart, and the
    runtime re-adopted it at its default — so a plugin someone had disabled or
    weighted came back enabled at weight one on every start.  An entry that is
    stored, well-formed and not a default is that person's decision.
    """
    for profile_id, entry in sorted(supplied.items()):
        if MAX_PROFILES is not None and len(profiles) >= MAX_PROFILES:
            return
        if profile_id in profiles or not isinstance(entry, dict):
            continue
        if not isinstance(profile_id, str) or not PROFILE_ID_PATTERN.fullmatch(profile_id):
            continue
        enabled = entry.get("enabled")
        profiles[profile_id] = ProfilePolicy(
            enabled=enabled if isinstance(enabled, bool) else True,
            weight=_clamp_weight(entry.get("weight"), MIN_WEIGHT),
        )


class PolicyStore:
    """Loads, sanitizes, and atomically persists :class:`PolicyState`."""

    def __init__(self, path: Path, defaults: dict[str, ProfilePolicy]):
        self._path = path
        self._defaults = defaults

    def load(self) -> PolicyState:
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        profiles: dict[str, ProfilePolicy] = {}
        supplied = raw.get("profiles")
        supplied = supplied if isinstance(supplied, dict) else {}
        for profile_id, default in self._defaults.items():
            entry = supplied.get(profile_id)
            entry = entry if isinstance(entry, dict) else {}
            enabled = entry.get("enabled")
            profiles[profile_id] = ProfilePolicy(
                enabled=enabled if isinstance(enabled, bool) else default.enabled,
                weight=_clamp_weight(entry.get("weight"), default.weight),
            )
        _adopt_stored_profiles(profiles, supplied)
        device_choices = raw.get("deviceChoices")
        device_choices = device_choices if isinstance(device_choices, dict) else {}
        sanitized_choices = {
            profile_id: device_id
            for profile_id, device_id in sorted(device_choices.items())
            if isinstance(profile_id, str)
            and 1 <= len(profile_id) <= 80
            and isinstance(device_id, str)
            and GPU_DEVICE_ID_PATTERN.fullmatch(device_id)
        }
        model_choices = raw.get("modelChoices")
        model_choices = model_choices if isinstance(model_choices, dict) else {}
        sanitized_models = {
            profile_id: model_id
            for profile_id, model_id in sorted(model_choices.items())
            if isinstance(profile_id, str)
            and 1 <= len(profile_id) <= 80
            and isinstance(model_id, str)
            and MODEL_ID_PATTERN.fullmatch(model_id)
        }
        defaults = raw.get("defaultDevices")
        defaults = defaults if isinstance(defaults, dict) else {}
        layer_choices = raw.get("gpuLayerChoices")
        layer_choices = layer_choices if isinstance(layer_choices, dict) else {}
        return PolicyState(
            paused=raw.get("paused") is True,
            profiles=profiles,
            device_choices=dict(list(sanitized_choices.items())[:MAX_DEVICE_CHOICES]),
            model_choices=dict(list(sanitized_models.items())[:MAX_MODEL_CHOICES]),
            default_devices={
                kind: device_id
                for kind, device_id in sorted(defaults.items())
                if default_device_valid(kind, device_id)
            },
            plugin_slots=plugin_slots_value(raw.get("pluginSlots")),
            gpu_layers=gpu_layers_value(raw.get("gpuLayers")),
            gpu_layer_choices={
                profile_id: gpu_layers_value(layers)
                for profile_id, layers in sorted(layer_choices.items())
                if isinstance(profile_id, str)
                and 1 <= len(profile_id) <= 80
                and gpu_layers_value(layers) is not None
            },
            revision=_sanitized_revision(raw.get("revision")),
        )

    def save(self, state: PolicyState) -> None:
        payload = {
            "paused": state.paused,
            "profiles": {
                profile_id: {"enabled": policy.enabled, "weight": policy.weight}
                for profile_id, policy in sorted(state.profiles.items())
            },
            "deviceChoices": dict(sorted(state.device_choices.items())),
            "modelChoices": dict(sorted(state.model_choices.items())),
            "defaultDevices": dict(sorted(state.default_devices.items())),
            "pluginSlots": state.plugin_slots,
            "gpuLayers": state.gpu_layers,
            "gpuLayerChoices": dict(sorted(state.gpu_layer_choices.items())),
            "revision": state.revision,
        }
        write_json_atomic(self._path, payload, prefix=".policy-")
