"""Which Vulkan device is which, before anything is loaded onto one.

`GGML_VK_VISIBLE_DEVICES` takes indices into the *physical* device list and
llama.cpp then renumbers what survives from zero, so "device 1" means nothing
on its own — on this desk index 1 is the discrete RX 6600 XT and index 0 is the
integrated 610M, the opposite of the order sysfs reports the render nodes in.
A run of the benchmark on 2026-08-17 asked for index 1 believing it meant the
integrated card, measured the discrete one for twenty minutes, and labelled the
results "integrated". Nothing in the code could have caught that, because
nothing compared what was asked for with what answered.

So this module never takes a number or a name from anyone. A card is chosen
the way every other entry point chooses one (`omnitensor.gpu_choice`): the
render node someone named, else the default a person stored, else a GPU that
drives no display. That render node's vendor and device ids find the card in
Vulkan's physical-device list, and llama.cpp's own enumeration at that index
must name the same card before anything loads. The integrated card that
drives the monitors on this desk is never probed when it was not chosen.

Enumeration costs a subprocess because the Vulkan backend initialises once
per process and reads the variable at that moment; a second look inside the
same process would see the first look's answer.
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from ..discovery import DiscoveryPaths, detect_gpus
from ..executors.vulkan import VulkanSelectionError, select_vulkan_device
from ..gpu_choice import GpuChoiceError, chosen_gpu, describe, vulkan_request

# `ggml_vulkan: 0 = AMD Radeon 610M (RADV RAPHAEL_MENDOCINO) (radv) | uma: 1 | ...`
_LISTED = re.compile(r"^ggml_vulkan:\s+\d+\s+=\s+(.+?)\s+\|\s+uma:\s+([01])", re.MULTILINE)
_INVALID = "Invalid device index"
# ` (radv)`, ` (llvmpipe)` — the driver, appended only by the enumeration line.
_DRIVER_TAG = re.compile(r"\s*\([a-z][a-z0-9_-]*\)\s*$")

_PROBE = """
import os, sys
from llama_cpp import llama_cpp
lines = []

@llama_cpp.llama_log_callback
def note(level, text, data):
    lines.append(text.decode("utf-8", errors="replace"))

llama_cpp.llama_log_set(note, None)
llama_cpp.llama_backend_init()
sys.stdout.write("".join(lines))
"""


class DeviceError(RuntimeError):
    """A device was asked for that this machine cannot offer."""


@dataclass(frozen=True, slots=True)
class VulkanDevice:
    """One physical device: its render node, and the index that selects it."""

    index: int
    name: str
    integrated: bool
    device_id: str

    def __str__(self) -> str:
        kind = " (integrated)" if self.integrated else ""
        return f"{self.device_id}: {self.name}{kind}, Vulkan index {self.index}"


def _named(listed: str) -> str:
    """The device name without the driver tag the enumeration line appends.

    Enumeration says `AMD Radeon RX 6600 XT (RADV NAVI23) (radv)`; the load
    says `AMD Radeon RX 6600 XT (RADV NAVI23)`. Same card, and the two must
    compare equal or the confirmation below would refuse every load. The card's
    own bracket stays — it is upper case and part of the name.
    """
    return _DRIVER_TAG.sub("", listed).strip()


def _probe(index: int, python: str) -> tuple[str, bool] | None:
    completed = subprocess.run(  # noqa: S603 - fixed argv, our own interpreter
        [python, "-c", _PROBE],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={
            "GGML_VK_VISIBLE_DEVICES": str(index),
            "PATH": "/usr/bin:/bin",
            "HOME": "/nonexistent",
        },
    )
    output = completed.stdout + completed.stderr
    if _INVALID in output:
        return None
    listed = _LISTED.search(output)
    if listed is None:
        return None
    return _named(listed.group(1)), listed.group(2) == "1"


def _ncnn():
    try:
        import ncnn  # noqa: PLC0415 - optional: the [gpu] extra
    except ImportError as error:
        raise DeviceError("ncnn is needed to find a card's Vulkan index") from error
    return ncnn


def chosen(
    named: str | None = None,
    *,
    python: str | None = None,
    runtime=None,
    discovery: DiscoveryPaths | None = None,
    policy_path: Path | str | None = None,
) -> VulkanDevice:
    """The card to measure on, confirmed by llama.cpp before anything loads.

    ``named`` is a runtime id such as ``gpu-renderD128``; without one, the
    stored default and then a GPU that drives no display.
    """
    try:
        card = chosen_gpu(named, discovery=discovery, policy_path=policy_path)
        selected = select_vulkan_device(runtime or _ncnn(), vulkan_request(card))
    except (GpuChoiceError, VulkanSelectionError) as refusal:
        raise DeviceError(str(refusal)) from refusal
    answer = _probe(selected.index, python or sys.executable)
    if answer is None:
        raise DeviceError(f"llama.cpp lists no Vulkan device at index {selected.index}")
    name, integrated = answer
    if name.casefold() != _named(selected.name).casefold():
        raise DeviceError(
            f"{card.id} is {selected.name!r} at Vulkan index {selected.index}, but llama.cpp "
            f"lists {name!r} there; the two enumerations disagree, so nothing is loaded"
        )
    return VulkanDevice(selected.index, name, integrated, card.id)


def listing(*, runtime=None, discovery: DiscoveryPaths | None = None) -> tuple[str, ...]:
    """Every render node, the card behind it, and whether it drives a display.

    Asked of discovery and of ncnn's enumeration, never of llama.cpp: listing
    must not initialise a compute backend on a card nobody chose.
    """
    lines = []
    ncnn = runtime
    for card in detect_gpus(discovery or DiscoveryPaths()):
        try:
            ncnn = ncnn or _ncnn()
            name = select_vulkan_device(ncnn, vulkan_request(card)).name
        except (DeviceError, VulkanSelectionError) as refusal:
            name = f"not matched to a Vulkan device: {refusal}"
        lines.append(f"{describe(card)}: {name}")
    return tuple(lines)


def confirm(device: VulkanDevice, loaded_name: str) -> None:
    """Refuse a load that landed on a card nobody asked for."""
    if loaded_name.strip().casefold() != device.name.strip().casefold():
        raise DeviceError(
            f"asked for {device.name!r} but the model loaded on {loaded_name!r}; "
            "the measurement would describe the wrong card"
        )


__all__ = [
    "DeviceError",
    "VulkanDevice",
    "chosen",
    "confirm",
    "listing",
]
