"""Which card a model runs on when nobody named one (OMNI-0677).

On 2026-12-12 an evidence script chose the card driving the monitor by name; a
hung compute ring reset it and the desktop session died. Every tool that loads
a model outside the service now asks one rule, and these hold that rule on a
fabricated sysfs shaped like that desk: the discrete card at the lower render
node with nothing attached, the integrated one booted as VGA with a monitor on
its HDMI port.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
from conftest import add_display, add_gpu
from hypothesis import given
from hypothesis import strategies as st

from omnitensor import gpu_choice
from omnitensor.discovery import Device, detect_gpus, drives_display
from omnitensor.executors.vulkan import UNMATCHABLE_DEVICE_ID, VulkanDeviceRequest
from omnitensor.gpu_choice import (
    GGML_VISIBLE_DEVICES,
    GpuChoiceError,
    chosen_gpu,
    confirm_ggml_device,
    describe,
    ggml_vulkan_device,
    ggml_workload_device,
    gpu_for,
    stored_default_device,
    vulkan_request,
    worker_vulkan_device,
)

DISCRETE = "0x73ff"
INTEGRATED = "0x164e"


@pytest.fixture
def desk(fake_nodes):
    """This host on 2026-12-12: RX 6600 XT at renderD128, Radeon 610M at renderD129."""
    add_gpu(fake_nodes, node=128, vendor="0x1002", device=DISCRETE)
    add_display(
        fake_nodes,
        128,
        boot_vga="0",
        connectors={"DP-1": "disconnected", "HDMI-A-1": "disconnected"},
        card=1,
    )
    add_gpu(fake_nodes, node=129, vendor="0x1002", device=INTEGRATED)
    add_display(
        fake_nodes,
        129,
        boot_vga="1",
        connectors={"DP-4": "disconnected", "HDMI-A-2": "connected"},
        card=2,
    )
    return fake_nodes


def _policy(tmp_path, default):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"defaultDevices": {"gpu": default}}), encoding="utf-8")
    return path


def test_with_no_default_stored_the_card_without_a_monitor_is_chosen(desk, tmp_path):
    """The case this host is in: no default yet, so the rule must land on the RX 6600 XT."""
    card = chosen_gpu(discovery=desk, policy_path=tmp_path / "absent.json")

    assert card.id == "gpu-renderD128"
    assert card.hardware_id == DISCRETE
    assert not card.drives_display


def test_the_card_driving_the_monitor_is_not_chosen_even_when_it_is_listed_first(
    fake_nodes, tmp_path
):
    add_gpu(fake_nodes, node=128, vendor="0x1002", device=INTEGRATED)
    add_display(fake_nodes, 128, connectors={"eDP-1": "connected"})
    add_gpu(fake_nodes, node=129, vendor="0x1002", device=DISCRETE)

    assert chosen_gpu(discovery=fake_nodes, policy_path=tmp_path / "none").id == "gpu-renderD129"


def test_the_stored_default_outranks_the_rule(desk, tmp_path):
    """A person's choice is theirs — even the monitor's card, if that is what they chose."""
    policy = _policy(tmp_path, "gpu-renderD129")

    assert stored_default_device(policy) == "gpu-renderD129"
    assert chosen_gpu(discovery=desk, policy_path=policy).id == "gpu-renderD129"


def test_a_named_card_outranks_the_stored_default(desk, tmp_path):
    policy = _policy(tmp_path, "gpu-renderD129")

    assert chosen_gpu("gpu-renderD128", discovery=desk, policy_path=policy).id == ("gpu-renderD128")


def test_a_stored_default_that_is_absent_is_refused_rather_than_replaced(desk, tmp_path):
    with pytest.raises(GpuChoiceError, match="gpu-renderD130 was stored as the default"):
        chosen_gpu(discovery=desk, policy_path=_policy(tmp_path, "gpu-renderD130"))


def test_a_named_card_that_is_absent_is_refused(desk, tmp_path):
    with pytest.raises(GpuChoiceError, match="gpu-renderD140 was named but is not present"):
        chosen_gpu("gpu-renderD140", discovery=desk, policy_path=tmp_path / "none")


@pytest.mark.parametrize("named", ["0", "1", "RX 6600", "610M", "renderD128"])
def test_a_card_is_never_named_by_index_or_product_name(desk, named):
    with pytest.raises(GpuChoiceError, match="runtime id"):
        chosen_gpu(named, discovery=desk)


def test_no_gpu_at_all_is_a_refusal(fake_nodes, tmp_path):
    with pytest.raises(GpuChoiceError, match="no GPU render node"):
        chosen_gpu(discovery=fake_nodes, policy_path=tmp_path / "none")


def test_an_unreadable_or_malformed_policy_has_no_default(tmp_path):
    broken = tmp_path / "policy.json"
    broken.write_text("{", encoding="utf-8")
    assert stored_default_device(broken) is None
    assert stored_default_device(_policy(tmp_path, "card1")) is None
    assert stored_default_device(tmp_path / "missing.json") is None


def test_with_every_card_driving_a_display_the_first_is_kept(fake_nodes, tmp_path):
    add_gpu(fake_nodes, node=128)
    add_display(fake_nodes, 128, boot_vga="1")
    add_gpu(fake_nodes, node=129)
    add_display(fake_nodes, 129, connectors={"DP-1": "connected"})

    assert chosen_gpu(discovery=fake_nodes, policy_path=tmp_path / "none").id == ("gpu-renderD128")


def test_display_detection_reads_boot_vga_and_connected_connectors(desk, fake_nodes):
    assert drives_display(desk.sys, "renderD129")
    assert not drives_display(desk.sys, "renderD128")
    assert not drives_display(desk.sys, "renderD999"), "no sysfs is no display"
    assert [card.drives_display for card in detect_gpus(desk)] == [False, True]


def test_a_monitor_plugged_in_is_not_a_different_device(desk):
    """Equality keys executor reuse; a connector event must not rebuild it."""
    card = detect_gpus(desk)[0]
    replugged = Device(**{**card.__dict__, "drives_display": True})

    assert replugged == card
    assert "drives_display" not in card.snapshot_entry()


def test_the_vulkan_request_carries_the_render_node_identity(desk):
    card = detect_gpus(desk)[0]

    assert vulkan_request(card) == VulkanDeviceRequest(0x1002, 0x73FF, 0)
    unreadable = Device(id="gpu-renderD7", backend="gpu", name="GPU", kind="dri")
    assert vulkan_request(unreadable).unmatchable
    assert vulkan_request(unreadable).vendor_id == UNMATCHABLE_DEVICE_ID


def test_the_chosen_card_is_described_before_anything_loads(desk, tmp_path):
    line = describe(chosen_gpu(discovery=desk, policy_path=tmp_path / "none"))

    assert line == "gpu-renderD128 (AMD GPU, drives no display)"
    assert "drives a display" in describe(detect_gpus(desk)[1])


_CARDS = st.lists(
    st.tuples(st.integers(min_value=128, max_value=4096), st.booleans()),
    max_size=6,
    unique_by=lambda card: card[0],
)


def _devices(cards):
    return [
        Device(
            id=f"gpu-renderD{node}",
            backend="gpu",
            name="GPU",
            kind="dri",
            drives_display=display,
        )
        for node, display in sorted(cards)
    ]


@given(_CARDS, st.one_of(st.none(), st.integers(min_value=128, max_value=4096)))
def test_the_rule_never_picks_a_display_card_while_another_exists(cards, named):
    devices = _devices(cards)
    wanted = None if named is None else f"gpu-renderD{named}"
    chosen = gpu_for(devices, wanted)

    if wanted is not None:
        assert chosen == wanted
    elif not devices:
        assert chosen is None
    else:
        picked = next(device for device in devices if device.id == chosen)
        quiet = [device for device in devices if not device.drives_display]
        assert picked == (quiet[0] if quiet else devices[0])


def _ncnn(cards):
    """A fake ncnn listing ``(name, kind, vendor, device)``; kind 3 is software."""
    return SimpleNamespace(
        get_gpu_count=lambda: len(cards),
        get_gpu_info=lambda index: SimpleNamespace(
            device_name=lambda: cards[index][0],
            type=lambda: cards[index][1],
            vendor_id=lambda: cards[index][2],
            device_id=lambda: cards[index][3],
        ),
    )


MONITOR_CARD = ("AMD Radeon 610M", 1, 0x1002, 0x164E)
QUIET_CARD = ("AMD Radeon RX 6600 XT", 0, 0x1002, 0x73FF)


class TestTheCardAWorkerLoadsOn:
    """OMNI-0685: a worker took its card by rank. It takes the sandbox's sole
    card, else the rule above, and never the first or second of a ranking."""

    def test_inside_the_sandbox_the_sole_card_is_the_choice(self, monkeypatch):
        monkeypatch.setattr(gpu_choice, "chosen_gpu", pytest.fail)

        assert worker_vulkan_device(_ncnn((MONITOR_CARD,))).name == "AMD Radeon 610M"

    def test_with_every_card_visible_the_chosen_card_is_matched_by_identity(
        self, desk, monkeypatch
    ):
        monkeypatch.setattr(gpu_choice, "chosen_gpu", lambda: next(iter(detect_gpus(desk))))

        chosen = worker_vulkan_device(_ncnn((MONITOR_CARD, QUIET_CARD)))

        assert (chosen.index, chosen.name) == (1, "AMD Radeon RX 6600 XT")

    def test_a_chosen_card_vulkan_does_not_list_is_refused(self, desk, monkeypatch):
        monkeypatch.setattr(gpu_choice, "chosen_gpu", lambda: next(iter(detect_gpus(desk))))

        with pytest.raises(GpuChoiceError, match="absent from the hardware Vulkan inventory"):
            worker_vulkan_device(_ncnn((MONITOR_CARD, MONITOR_CARD)))

    def test_a_software_device_alone_is_the_no_cpu_rule_refusing(self):
        with pytest.raises(GpuChoiceError, match="CPU execution is not used"):
            worker_vulkan_device(_ncnn((("llvmpipe", 3, 0x10005, 0),)))

    def test_no_device_at_all_is_said_as_such(self):
        with pytest.raises(GpuChoiceError, match="no Vulkan device is available"):
            worker_vulkan_device(_ncnn(()))

    def test_an_enumeration_failure_is_said(self):
        def broken():
            raise OSError("Vulkan loader failed")

        with pytest.raises(GpuChoiceError, match="Vulkan loader failed"):
            worker_vulkan_device(SimpleNamespace(get_gpu_count=broken, get_gpu_info=None))


class TestTheCardGgmlIsLeftWith:
    """OMNI-0686: llama.cpp and whisper.cpp took device 0 of ggml's own list,
    which with every card visible was whatever Vulkan listed first. The
    chosen card's physical index is the only one ggml is allowed to see."""

    def test_the_chosen_card_is_the_only_one_ggml_sees(self, desk, monkeypatch):
        monkeypatch.setenv(GGML_VISIBLE_DEVICES, "0")
        monkeypatch.setattr(gpu_choice, "chosen_gpu", lambda: next(iter(detect_gpus(desk))))

        chosen = ggml_vulkan_device(_ncnn((MONITOR_CARD, QUIET_CARD)))

        assert chosen.name == "AMD Radeon RX 6600 XT"
        assert gpu_choice.os.environ[GGML_VISIBLE_DEVICES] == "1"

    def test_a_refused_choice_leaves_ggml_unrestricted_by_it(self, monkeypatch):
        monkeypatch.setenv(GGML_VISIBLE_DEVICES, "untouched")

        with pytest.raises(GpuChoiceError, match="no Vulkan device is available"):
            ggml_vulkan_device(_ncnn(()))

        assert gpu_choice.os.environ[GGML_VISIBLE_DEVICES] == "untouched"

    def test_a_worker_asks_the_installed_ncnn_for_the_card(self, desk, monkeypatch):
        """OMNI-0692: the one lookup every llama.cpp and whisper.cpp worker uses."""
        monkeypatch.setitem(sys.modules, "ncnn", _ncnn((MONITOR_CARD, QUIET_CARD)))
        monkeypatch.setenv(GGML_VISIBLE_DEVICES, "0")
        monkeypatch.setattr(gpu_choice, "chosen_gpu", lambda: next(iter(detect_gpus(desk))))

        assert ggml_workload_device().name == "AMD Radeon RX 6600 XT"
        assert gpu_choice.os.environ[GGML_VISIBLE_DEVICES] == "1"

    def test_without_ncnn_no_card_can_be_found(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "ncnn", None)

        with pytest.raises(GpuChoiceError, match="ncnn is needed"):
            ggml_workload_device()

    def test_a_load_on_the_chosen_card_is_confirmed(self):
        chosen = gpu_choice.VulkanDevice(1, "AMD Radeon RX 6600 XT (RADV NAVI23)", 0)

        confirm_ggml_device(chosen, (" AMD Radeon RX 6600 XT (RADV NAVI23) ",))

    def test_a_load_that_named_no_device_is_refused(self):
        chosen = gpu_choice.VulkanDevice(1, "AMD Radeon RX 6600 XT", 0)

        with pytest.raises(GpuChoiceError, match="named no Vulkan device"):
            confirm_ggml_device(chosen, ())

    def test_any_other_card_in_the_load_is_refused_by_name(self):
        chosen = gpu_choice.VulkanDevice(1, "AMD Radeon RX 6600 XT", 0)

        with pytest.raises(GpuChoiceError, match="'AMD Radeon 610M'"):
            confirm_ggml_device(chosen, ("AMD Radeon RX 6600 XT", "AMD Radeon 610M"))

    @given(st.text(min_size=1), st.text(min_size=1))
    def test_a_name_other_than_the_chosen_one_is_never_confirmed(self, wanted, reported):
        chosen = gpu_choice.VulkanDevice(0, wanted, 0)
        if reported.strip().casefold() == wanted.strip().casefold():
            confirm_ggml_device(chosen, (reported,))
        else:
            with pytest.raises(GpuChoiceError):
                confirm_ggml_device(chosen, (reported,))
