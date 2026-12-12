"""Which GPU a model runs on when nobody named one — one rule, used everywhere.

On 2026-12-12 an evidence script chose a card by name, the name it chose was
the card driving the monitors, and a hung compute ring on that card reset it
and took the desktop session with it. Every entry point that loaded a model
outside the service had its own answer to "which card": the first discrete
device, a hardcoded product name, an enumeration index typed by hand. None of
them read the card a person chose for the whole desk, and none of them knew
which card was the monitors'.

So there is one answer, and the service and the tools both ask it:

1. a card someone named — a workload's own pin, the default a person stored
   (``policy.defaultDevices.gpu``), or a render node given on a command line;
2. otherwise the first GPU that drives no display;
3. otherwise the first GPU in discovery order, which is what there was before.

A named card that is not present is not replaced by another: the caller is
told, the way a workload whose pinned card disappeared is unavailable rather
than quietly moved.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from . import paths
from .discovery import Device, DiscoveryPaths, detect_gpus
from .executors.vulkan import (
    UNMATCHABLE_DEVICE_ID,
    VulkanDevice,
    VulkanDeviceRequest,
    VulkanSelectionError,
    hardware_vulkan_devices,
    select_vulkan_device,
)
from .state import GPU_DEVICE_ID_PATTERN, PolicyStore

# ggml's Vulkan backend takes physical device indices here and lists only
# those, renumbered from zero.
GGML_VISIBLE_DEVICES = "GGML_VK_VISIBLE_DEVICES"


class GpuChoiceError(RuntimeError):
    """No card can be chosen, or the one named is not here."""


class NamedCard(Protocol):
    """A chosen card as far as confirming a load needs it: the name Vulkan gives it.

    The worker's choice is an executor `VulkanDevice`; the benchmark's is its
    own record of the card it confirmed with llama.cpp. Both say the name.
    """

    @property
    def name(self) -> str: ...


def gpu_for(gpus: Sequence[Device], named: str | None) -> str | None:
    """The render node work runs on: the named one, else the runtime's own choice.

    ``named`` is returned as given even when no such card is present, because
    a choice that disappeared must fail where it is used rather than fall
    through to a card nobody chose. None means there is no GPU at all.
    """
    if named is not None:
        return named
    candidates = [device for device in gpus if device.backend == "gpu"]
    quiet = [device for device in candidates if not device.drives_display]
    chosen = quiet or candidates
    return chosen[0].id if chosen else None


def stored_default_device(policy_path: Path | str | None = None) -> str | None:
    """The card a person chose for every model, as the service stored it.

    Read through the policy store itself, so a file the service would ignore
    is ignored here too. No file, or no choice in it, is None.
    """
    path = Path(policy_path or paths.POLICY_PATH).expanduser()
    return PolicyStore(path, {}).load().device_for(None)


def chosen_gpu(
    named: str | None = None,
    *,
    discovery: DiscoveryPaths | None = None,
    policy_path: Path | str | None = None,
) -> Device:
    """The render node a tool outside the service loads its model on.

    ``named`` is a published runtime id (``gpu-renderD128``), never a product
    name or a Vulkan index: neither of those says which physical card it is.
    Without one, the stored default is used, then the rule in :func:`gpu_for`.
    """
    if named is not None and not GPU_DEVICE_ID_PATTERN.fullmatch(named):
        raise GpuChoiceError(f"name a card by its runtime id (gpu-renderD<N>), not {named!r}")
    gpus = detect_gpus(discovery or DiscoveryPaths())
    wanted = named if named is not None else stored_default_device(policy_path)
    device_id = gpu_for(gpus, wanted)
    if device_id is None:
        raise GpuChoiceError("no GPU render node is present")
    for device in gpus:
        if device.id == device_id:
            return device
    present = ", ".join(device.id for device in gpus)
    origin = "named" if named is not None else "stored as the default"
    raise GpuChoiceError(f"{device_id} was {origin} but is not present; present: {present}")


def vulkan_request(device: Device) -> VulkanDeviceRequest:
    """The Vulkan identity that selects this render node's card.

    A render node whose sysfs ids cannot be read is deliberately unmatchable:
    it must be refused, never served by whichever card Vulkan lists first.
    """
    try:
        vendor_id = int(device.vendor, 16)
        hardware_id = int(device.hardware_id, 16)
    except (TypeError, ValueError):
        vendor_id = hardware_id = UNMATCHABLE_DEVICE_ID
    return VulkanDeviceRequest(vendor_id, hardware_id, device.identity_index)


def worker_vulkan_device(runtime) -> VulkanDevice:
    """The hardware Vulkan device a model in this process loads on.

    ``runtime`` is the imported ``ncnn`` module. The service mounts exactly
    one render node into a plugin worker — the card the workload's pin or the
    default names — so inside the sandbox a sole hardware device *is* the
    choice, and the host's sysfs that would name it again is not mounted
    there. Run outside the sandbox, with every card visible, the choice is
    :func:`chosen_gpu`'s: the stored default, else a card that drives no
    display. Never the first or the second in any ranking: on a host whose
    monitor hangs off the integrated card, rank puts that card in reach.

    Which devices exist is asked of `hardware_vulkan_devices`, which drops
    software (CPU) devices; its count separates "only llvmpipe is present" —
    the no-CPU rule refusing — from no Vulkan device at all.
    """
    try:
        count, candidates = hardware_vulkan_devices(runtime)
    except VulkanSelectionError as error:
        raise GpuChoiceError(error.reason) from error
    devices = [device for _preference, _index, device in candidates]
    if not devices:
        if count > 0:
            raise GpuChoiceError(
                "only a software (CPU) Vulkan device is present; CPU execution is not used"
            )
        raise GpuChoiceError("no Vulkan device is available")
    if len(devices) == 1:
        return devices[0]
    try:
        return select_vulkan_device(runtime, vulkan_request(chosen_gpu()))
    except VulkanSelectionError as error:
        raise GpuChoiceError(error.reason) from error


def ggml_vulkan_device(runtime) -> VulkanDevice:
    """The card a llama.cpp or whisper.cpp load in this process goes to.

    ``runtime`` is the imported ``ncnn`` module, asked through
    :func:`worker_vulkan_device`. ggml has no "this card" parameter: its
    ``main_gpu`` and ``gpu_device`` index ggml's own device list, which keeps
    only some physical devices and renumbers them from zero, so a fixed index
    there was whichever card that list happened to start with — on a desk
    with every card visible, the one driving the monitors. Instead the chosen
    card's physical index goes into ``GGML_VK_VISIBLE_DEVICES``, and ggml then
    sees that card and no other, for the model and its projector alike.

    ggml reads the variable once per process, when its Vulkan backend first
    initialises, so a choice that changed after that cannot move a load:
    :func:`confirm_ggml_device` is what refuses the card that answered.
    """
    chosen = worker_vulkan_device(runtime)
    os.environ[GGML_VISIBLE_DEVICES] = str(chosen.index)
    return chosen


def ggml_workload_device() -> VulkanDevice:
    """:func:`ggml_vulkan_device` asked of the installed ncnn, for a plugin worker.

    ncnn is what lists the Vulkan devices with the identities a render node is
    matched by; llama.cpp and whisper.cpp do not say which physical card their
    devices are. Without it the card cannot be found, and nothing loads.
    """
    try:
        import ncnn  # noqa: PLC0415 - deferred: the optional [gpu] dependency
    except ImportError as error:
        raise GpuChoiceError("ncnn is needed to find the workload's Vulkan card") from error
    return ggml_vulkan_device(ncnn)


def confirm_ggml_device(chosen: NamedCard, reported: Sequence[str]) -> None:
    """Refuse a load that named no Vulkan device, or one that is not ``chosen``.

    ``reported`` is every device name the native runtime said the load used.
    Compared with the name Vulkan gives the chosen card, never used to pick
    one: the index chose the card, and this only says whether it was obeyed.
    """
    if not reported:
        raise GpuChoiceError(f"the load named no Vulkan device; {chosen.name!r} was chosen")
    wanted = chosen.name.strip().casefold()
    strays = sorted({name.strip() for name in reported if name.strip().casefold() != wanted})
    if strays:
        raise GpuChoiceError(
            f"{chosen.name!r} was chosen but the load reported {', '.join(map(repr, strays))}"
        )


def describe(device: Device) -> str:
    """One line naming the card, for a log read before a model loads on it."""
    role = "drives a display" if device.drives_display else "drives no display"
    return f"{device.id} ({device.name}, {role})"


__all__ = [
    "GGML_VISIBLE_DEVICES",
    "GpuChoiceError",
    "NamedCard",
    "chosen_gpu",
    "confirm_ggml_device",
    "describe",
    "ggml_vulkan_device",
    "ggml_workload_device",
    "gpu_for",
    "stored_default_device",
    "vulkan_request",
    "worker_vulkan_device",
]
