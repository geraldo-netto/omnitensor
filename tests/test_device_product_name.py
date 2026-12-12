"""The snapshot names a GPU the way its owner would (OMNI-0679).

Discovery reads sysfs, which carries PCI ids and no model string, so every
AMD card was published as "AMD GPU" and the desktop client enumerated Vulkan
itself to tell two apart. The Vulkan executor bound to each render node
already asks the driver for the card's name; the snapshot now publishes it.
"""

from __future__ import annotations

from types import SimpleNamespace

from omnitensor.discovery import Device
from omnitensor.execution import ExecutorSet
from omnitensor.executors.gpu import CompositeGpuExecutor
from omnitensor.executors.vulkan import VulkanDeviceRequest, VulkanGpuExecutor
from omnitensor.telemetry_observation import (
    DEVICE_NAME_FIELD_CHARACTERS,
    _product_name,
)

NAMES = ("AMD Radeon 610M (RADV GFX1103_R1)", "AMD Radeon RX 6600 XT (RADV NAVI23)")
IDS = ((0x1002, 0x164E), (0x1002, 0x73FF))


class _Ncnn:
    def __init__(self):
        self.enumerations = 0

    def get_gpu_count(self):
        self.enumerations += 1
        return 2

    @staticmethod
    def get_gpu_info(index):
        return SimpleNamespace(
            type=lambda: (1, 0)[index],
            device_name=lambda: NAMES[index],
            vendor_id=lambda: IDS[index][0],
            device_id=lambda: IDS[index][1],
        )


def _executor(request, runtime=None):
    return VulkanGpuExecutor(True, runtime or _Ncnn(), requested_device=request)


def test_the_executor_names_the_card_its_render_node_selects():
    runtime = _Ncnn()
    executor = _executor(VulkanDeviceRequest(0x1002, 0x73FF, 0), runtime)

    assert executor.device_name == NAMES[1]
    assert executor.device_name == NAMES[1]
    assert runtime.enumerations == 1, "naming the card enumerated Vulkan again"


def test_a_card_that_cannot_be_selected_has_no_name():
    assert _executor(VulkanDeviceRequest(0x8086, 0x1234, 0)).device_name is None
    assert VulkanGpuExecutor(False, _Ncnn()).device_name is None


def test_the_composite_answers_with_the_first_runtime_that_names_the_card():
    named = _executor(VulkanDeviceRequest(0x1002, 0x164E, 0))
    silent = SimpleNamespace(model_formats=frozenset({"onnx"}))

    assert CompositeGpuExecutor([silent, named]).device_name == NAMES[0]
    assert CompositeGpuExecutor([silent]).device_name is None


def _card(node):
    return Device(f"gpu-renderD{node}", "gpu", "AMD GPU", "dri", vendor="0x1002")


def test_each_render_node_is_published_under_its_own_card_name():
    quiet, monitor = _card(128), _card(129)
    executors = ExecutorSet(
        {},
        (quiet, monitor),
        {
            quiet.id: CompositeGpuExecutor([_executor(VulkanDeviceRequest(0x1002, 0x73FF, 0))]),
            monitor.id: CompositeGpuExecutor([_executor(VulkanDeviceRequest(0x1002, 0x164E, 0))]),
        },
    )

    assert _product_name(quiet, executors) == {"name": NAMES[1]}
    assert _product_name(monitor, executors) == {"name": NAMES[0]}
    assert executors.device_name("gpu-renderD130") is None


def test_the_vendor_name_stands_where_no_product_name_is_known():
    tpu = Device("tpu-usb", "tpu", "Coral USB Accelerator", "usb")
    unnamed = ExecutorSet({}, (_card(128),), {})

    assert _product_name(tpu, unnamed) == {}
    assert _product_name(_card(128), unnamed) == {}
    assert _product_name(_card(128), {"gpu": object()}) == {}, "a plain mapping names nothing"


def test_a_name_too_long_for_the_contract_is_not_cut_but_left_out():
    long_name = "x" * (DEVICE_NAME_FIELD_CHARACTERS + 1)
    executors = SimpleNamespace(device_name=lambda _device_id: long_name)

    assert _product_name(_card(128), executors) == {}
    fitting = SimpleNamespace(device_name=lambda _device_id: "y" * DEVICE_NAME_FIELD_CHARACTERS)
    assert _product_name(_card(128), fitting) == {"name": "y" * DEVICE_NAME_FIELD_CHARACTERS}
