"""The runtime's own choice of GPU keeps compute off the monitor's card (OMNI-0678).

With no default stored and no pin, an unpinned profile ran on the lowest
render node — on the desk that crashed, that happened to be the RX 6600 XT,
but on another machine it is the card the monitors hang off. The service now
asks the same rule the tools outside it ask (`omnitensor.gpu_choice`), and the
published device list keeps its discovery order: the choice is not made by
reordering what a client is shown.
"""

from __future__ import annotations

from pathlib import Path

from omnitensor.artifact_readiness import plugin_accelerator_devices
from omnitensor.discovery import Device
from omnitensor.execution import build_executors


def _gpu(node: int, *, display: bool) -> Device:
    return Device(
        f"gpu-renderD{node}",
        "gpu",
        "AMD GPU",
        "dri",
        vendor="0x1002",
        hardware_id=f"0x{node:04x}",
        drives_display=display,
    )


MONITOR = _gpu(128, display=True)
QUIET = _gpu(129, display=False)


def test_an_unpinned_job_queues_on_the_card_that_drives_no_display():
    executors = build_executors([MONITOR, QUIET])

    assert executors.lane_key("gpu", None) == QUIET.id
    assert executors.device_id("gpu", None) == QUIET.id
    assert executors["gpu"] is executors.device_executors[QUIET.id]
    assert executors.for_device(None)["gpu"] is executors.device_executors[QUIET.id]


def test_the_published_order_is_left_as_discovered():
    executors = build_executors([MONITOR, QUIET])

    assert [device.id for device in executors.devices] == [MONITOR.id, QUIET.id]


def test_a_named_card_is_honoured_even_when_it_drives_the_display():
    executors = build_executors([MONITOR, QUIET])

    assert executors.lane_key("gpu", MONITOR.id) == MONITOR.id


def test_with_every_card_on_a_display_the_first_is_still_used():
    other = _gpu(129, display=True)
    executors = build_executors([MONITOR, other])

    assert executors.lane_key("gpu", None) == MONITOR.id


def test_no_gpu_queues_on_the_backend_name():
    assert build_executors([]).lane_key("gpu", None) == "gpu"


def test_a_plugin_worker_without_a_choice_is_given_the_quiet_card():
    assert plugin_accelerator_devices([MONITOR, QUIET]) == {"gpu": Path("/dev/dri/renderD129")}
    assert plugin_accelerator_devices([MONITOR, QUIET], {"gpu": MONITOR.id}) == {
        "gpu": Path("/dev/dri/renderD128")
    }
    assert plugin_accelerator_devices([MONITOR, QUIET], {"gpu": "gpu-renderD140"}) == {}
