"""Refusing to measure a card nobody asked for.

Nothing here touches a GPU or assumes one exists: the render nodes, ncnn's
enumeration and llama.cpp's answer are fabricated, shaped like this desk —
ncnn and llama.cpp list the integrated 610M that drives the monitor at index 0
and the RX 6600 XT at index 1, the opposite of the render-node order.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from conftest import add_display, add_gpu

from omnitensor.benchmark import vulkan_devices
from omnitensor.benchmark.vulkan_devices import (
    DeviceError,
    VulkanDevice,
    chosen,
    confirm,
    listing,
)

FIRST = VulkanDevice(0, "Vendor Model A (DRIVER GEN1)", True, "gpu-renderD129")
SECOND = VulkanDevice(1, "Vendor Model B (DRIVER GEN2)", False, "gpu-renderD128")
NAMES = ("AMD Radeon 610M (RADV GFX1103_R1)", "AMD Radeon RX 6600 XT (RADV NAVI23)", "llvmpipe")
IDS = ((0x1002, 0x164E), (0x1002, 0x73FF), (0x10005, 0))


def _ncnn():
    kinds = (1, 0, 3)
    return SimpleNamespace(
        get_gpu_count=lambda: len(NAMES),
        get_gpu_info=lambda index: SimpleNamespace(
            device_name=lambda: NAMES[index],
            type=lambda: kinds[index],
            vendor_id=lambda: IDS[index][0],
            device_id=lambda: IDS[index][1],
        ),
    )


@pytest.fixture
def desk(fake_nodes):
    add_gpu(fake_nodes, node=128, vendor="0x1002", device="0x73ff")
    add_display(fake_nodes, 128, boot_vga="0", card=1)
    add_gpu(fake_nodes, node=129, vendor="0x1002", device="0x164e")
    add_display(fake_nodes, 129, boot_vga="1", connectors={"HDMI-A-2": "connected"}, card=2)
    return fake_nodes


@pytest.fixture
def probed(monkeypatch):
    """llama.cpp's enumeration, answering as it does here, recording each index asked."""
    asked = []

    def probe(index, python):
        asked.append(index)
        if index >= 2:
            return None
        return NAMES[index], index == 0

    monkeypatch.setattr(vulkan_devices, "_probe", probe)
    return asked


def test_with_nothing_named_or_stored_the_card_without_a_monitor_is_measured(
    desk, probed, tmp_path
):
    device = chosen(runtime=_ncnn(), discovery=desk, policy_path=tmp_path / "none")

    assert device == VulkanDevice(1, NAMES[1], False, "gpu-renderD128")
    assert probed == [1], "the card driving the monitor was probed though nobody chose it"


def test_the_stored_default_is_measured_when_one_is_stored(desk, probed, tmp_path):
    policy = tmp_path / "policy.json"
    policy.write_text('{"defaultDevices": {"gpu": "gpu-renderD129"}}', encoding="utf-8")

    device = chosen(runtime=_ncnn(), discovery=desk, policy_path=policy)

    assert (device.index, device.device_id, device.integrated) == (0, "gpu-renderD129", True)


def test_a_named_render_node_is_measured(desk, probed, tmp_path):
    device = chosen("gpu-renderD128", runtime=_ncnn(), discovery=desk, policy_path=tmp_path / "x")

    assert device.index == 1


@pytest.mark.parametrize("named", ["1", "RX 6600", "610M"])
def test_an_index_or_a_product_name_is_refused(desk, probed, named):
    with pytest.raises(DeviceError, match="runtime id"):
        chosen(named, runtime=_ncnn(), discovery=desk)
    assert probed == []


def test_a_card_vulkan_does_not_list_is_refused(fake_nodes, probed, tmp_path):
    add_gpu(fake_nodes, node=128, vendor="0x8086", device="0x1234")

    with pytest.raises(DeviceError, match="absent from the hardware Vulkan inventory"):
        chosen(runtime=_ncnn(), discovery=fake_nodes, policy_path=tmp_path / "none")


def test_two_enumerations_that_disagree_load_nothing(desk, monkeypatch, tmp_path):
    """ncnn's index and llama.cpp's index must name the same card."""
    monkeypatch.setattr(vulkan_devices, "_probe", lambda index, python: (NAMES[0], True))

    with pytest.raises(DeviceError, match="the two enumerations disagree"):
        chosen(runtime=_ncnn(), discovery=desk, policy_path=tmp_path / "none")


def test_an_index_llama_cpp_does_not_list_is_refused(desk, monkeypatch, tmp_path):
    monkeypatch.setattr(vulkan_devices, "_probe", lambda index, python: None)

    with pytest.raises(DeviceError, match="llama.cpp lists no Vulkan device at index 1"):
        chosen(runtime=_ncnn(), discovery=desk, policy_path=tmp_path / "none")


def test_listing_names_each_render_node_and_whether_it_drives_a_display(desk, probed):
    lines = listing(runtime=_ncnn(), discovery=desk)

    assert lines == (
        f"gpu-renderD128 (AMD GPU, drives no display): {NAMES[1]}",
        f"gpu-renderD129 (AMD GPU, drives a display): {NAMES[0]}",
    )
    assert probed == [], "listing initialised llama.cpp"


def test_listing_says_when_a_render_node_matches_no_vulkan_device(fake_nodes):
    add_gpu(fake_nodes, node=128, vendor="0x8086", device="0x1234")

    (line,) = listing(runtime=_ncnn(), discovery=fake_nodes)

    assert "not matched to a Vulkan device" in line


def test_the_probe_reads_llama_cpp_enumeration_line(monkeypatch):
    def run(argv, **options):
        assert options["env"]["GGML_VK_VISIBLE_DEVICES"] == "1"
        return SimpleNamespace(
            stdout="ggml_vulkan: 0 = AMD Radeon RX 6600 XT (RADV NAVI23) (radv) | uma: 0 | x\n",
            stderr="",
        )

    monkeypatch.setattr(vulkan_devices.subprocess, "run", run)

    assert vulkan_devices._probe(1, "python") == ("AMD Radeon RX 6600 XT (RADV NAVI23)", False)


@pytest.mark.parametrize("output", ["Invalid device index 4", "nothing recognisable"])
def test_the_probe_answers_none_when_nothing_is_listed(monkeypatch, output):
    monkeypatch.setattr(
        vulkan_devices.subprocess,
        "run",
        lambda argv, **options: SimpleNamespace(stdout=output, stderr=""),
    )

    assert vulkan_devices._probe(4, "python") is None


def test_a_device_says_which_render_node_it_is():
    assert str(FIRST) == (
        "gpu-renderD129: Vendor Model A (DRIVER GEN1) (integrated), Vulkan index 0"
    )


def test_a_load_on_another_card_is_refused_before_it_becomes_a_result():
    # A run on 2026-08-17 asked for the integrated card, got the discrete one,
    # and wrote twenty minutes of numbers under the wrong heading. The index
    # selecting a card and the index naming it were never compared.
    confirm(SECOND, "  vendor model b (driver gen2) ")

    with pytest.raises(DeviceError) as refusal:
        confirm(FIRST, "Vendor Model B (DRIVER GEN2)")

    assert "would describe the wrong card" in str(refusal.value)
