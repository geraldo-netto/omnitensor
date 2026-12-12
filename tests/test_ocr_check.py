"""The live OCR read, moved out of pytest and behind the card's lease (OMNI-0691).

Everything native is faked: a fabricated sysfs shaped like this desk, a fake
ncnn listing, and a fake vulkanocr engine. Nothing here opens Vulkan.
"""

from __future__ import annotations

import fcntl
import json
import sys
import types
from types import SimpleNamespace

import pytest
from conftest import add_display, add_gpu

from omnitensor.benchmark import ocr_check
from omnitensor.benchmark.ocr_check import TEXT, CheckError, check, main, placed

DISCRETE = ("AMD Radeon RX 6600 XT", 0, 0x1002, 0x73FF)
MONITOR = ("AMD Radeon 610M", 1, 0x1002, 0x164E)


def _ncnn(cards):
    return SimpleNamespace(
        get_gpu_count=lambda: len(cards),
        get_gpu_info=lambda index: SimpleNamespace(
            device_name=lambda: cards[index][0],
            type=lambda: cards[index][1],
            vendor_id=lambda: cards[index][2],
            device_id=lambda: cards[index][3],
        ),
    )


@pytest.fixture
def desk(fake_nodes):
    """RX 6600 XT at renderD128 with nothing attached; the 610M drives the monitor."""
    add_gpu(fake_nodes, node=128, vendor="0x1002", device="0x73ff")
    add_display(fake_nodes, 128, boot_vga="0", connectors={"DP-1": "disconnected"}, card=1)
    add_gpu(fake_nodes, node=129, vendor="0x1002", device="0x164e")
    add_display(fake_nodes, 129, boot_vga="1", connectors={"HDMI-A-2": "connected"}, card=2)
    return fake_nodes


def _policy(tmp_path, default=None):
    path = tmp_path / "policy.json"
    if default is not None:
        path.write_text(json.dumps({"defaultDevices": {"gpu": default}}), encoding="utf-8")
    return path


def _lease_is_held(path) -> bool:
    with path.open("a+b") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        return False


def _no_real_ncnn(name):
    if name.startswith("__"):
        raise AttributeError(name)
    raise AssertionError(f"ncnn.{name}: no test here may reach the real ncnn, which opens Vulkan")


@pytest.fixture
def engines(monkeypatch, tmp_path):
    """A fake vulkanocr engine recording its pin and whether the lease was held."""
    import vulkanocr.engine as engine_module

    lease = tmp_path / "leases" / "accelerator-gpu-renderD128.lease"
    built = []

    class Engine:
        reported = None
        answer = TEXT

        def __init__(self, _models, **kwargs):
            self.pin = kwargs["device"]
            self.device_name = Engine.reported or self.pin.name
            self.lease_held_at_load = _lease_is_held(lease)
            self.reads = []
            built.append(self)

        def read(self, _rgb):
            self.reads.append(_lease_is_held(lease))
            line = SimpleNamespace(
                text=Engine.answer, bounding_box=lambda: (20.0, 20.0, 300.0, 60.0), center_y=40.0
            )
            return SimpleNamespace(lines=(line,))

        def close(self):
            return None

    monkeypatch.setattr(engine_module, "OcrEngine", Engine)
    poisoned = types.ModuleType("ncnn")
    poisoned.__getattr__ = _no_real_ncnn
    monkeypatch.setitem(sys.modules, "ncnn", poisoned)
    return Engine, built


def _check(desk, tmp_path, default=None, cards=(MONITOR, DISCRETE)):
    said = []
    answers = check(
        tmp_path / "models",
        lease_root=tmp_path / "leases",
        say=said.append,
        runtime=_ncnn(cards),
        discovery=desk,
        policy_path=_policy(tmp_path, default),
    )
    return answers, said


def test_both_lanes_read_on_the_policys_card_under_its_lease(desk, tmp_path, engines):
    _engine, built = engines

    answers, said = _check(desk, tmp_path)

    assert answers == {"extraction": [TEXT, TEXT], "media": [TEXT]}
    # The card that drives no display, at Vulkan index 1: never index 0 for being first.
    assert {(engine.pin.index, engine.pin.name) for engine in built} == {(1, DISCRETE[0])}
    assert all(engine.lease_held_at_load for engine in built)
    assert all(all(engine.reads) and engine.reads for engine in built)
    assert said[0].startswith("reading on gpu-renderD128")
    assert not _lease_is_held(tmp_path / "leases" / "accelerator-gpu-renderD128.lease")


def test_the_card_that_drives_the_monitors_is_refused_before_anything_loads(
    desk, tmp_path, engines
):
    _engine, built = engines

    with pytest.raises(CheckError, match="drives the monitors"):
        _check(desk, tmp_path, default="gpu-renderD129")

    assert built == []


def test_a_card_vulkan_does_not_list_is_refused(desk, tmp_path, engines):
    _engine, built = engines

    with pytest.raises(CheckError, match="absent from the hardware Vulkan inventory"):
        _check(desk, tmp_path, cards=(MONITOR,))

    assert built == []


def test_a_default_that_is_gone_is_refused(desk, tmp_path, engines):
    with pytest.raises(CheckError, match="gpu-renderD140"):
        _check(desk, tmp_path, default="gpu-renderD140")


def test_an_engine_on_another_card_is_refused_before_any_page(desk, tmp_path, engines):
    engine, built = engines
    engine.reported = MONITOR[0]

    with pytest.raises(CheckError, match="loaded on 'AMD Radeon 610M'"):
        _check(desk, tmp_path)

    assert [one.reads for one in built] == [[]]


def test_a_wrong_reading_is_a_failed_check(desk, tmp_path, engines):
    engine, _built = engines
    engine.answer = "Vulkan 1284"

    with pytest.raises(CheckError, match="extraction: read"):
        _check(desk, tmp_path)


def test_an_engine_refusal_is_reported_by_its_lane(desk, tmp_path, monkeypatch, engines):
    import vulkanocr.engine as engine_module

    def refusing(*_args, **_kwargs):
        raise engine_module.OcrEngineError("device-mismatch", "pinned card is not present")

    monkeypatch.setattr(engine_module, "OcrEngine", refusing)

    with pytest.raises(CheckError, match="extraction: .*pinned card is not present"):
        _check(desk, tmp_path)


def test_a_media_refusal_is_a_failed_check(desk, tmp_path, monkeypatch, engines):
    import omnitensor_media_transcription.ocr as media

    monkeypatch.setattr(
        media.VulkanOcr, "read", lambda _self, _path: media.OcrRefusal("ocr-failed", "torn")
    )

    with pytest.raises(CheckError, match="media: ocr-failed: torn"):
        _check(desk, tmp_path)


def test_without_the_media_lane_only_extraction_is_read(desk, tmp_path, monkeypatch, engines):
    monkeypatch.setitem(sys.modules, "omnitensor_media_transcription.ocr", None)

    answers, said = _check(desk, tmp_path)

    assert answers == {"extraction": [TEXT, TEXT], "media": None}
    assert "media: not installed here; not read" in said


def test_a_held_lease_is_waited_for_not_shared(tmp_path, monkeypatch):
    lease = tmp_path / "card.lease"
    lease.touch()
    calls = []
    real = fcntl.flock

    def flock(descriptor, operation):
        calls.append(operation)
        if operation == fcntl.LOCK_EX | fcntl.LOCK_NB:
            raise BlockingIOError
        return real(descriptor, operation)

    monkeypatch.setattr(ocr_check.fcntl, "flock", flock)
    said = []

    with ocr_check.held(lease, said.append):
        pass

    assert calls == [fcntl.LOCK_EX | fcntl.LOCK_NB, fcntl.LOCK_EX, fcntl.LOCK_UN]
    assert said == [f"waiting for {lease}: another job holds this card"]


def test_placing_needs_ncnn(desk, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "ncnn", None)

    with pytest.raises(CheckError, match="ncnn is needed"):
        placed(discovery=desk, policy_path=_policy(tmp_path))


def test_the_command_reports_a_refusal_and_fails(monkeypatch, tmp_path, capsys):
    def refused(*_args, **_kwargs):
        raise CheckError("no GPU render node is present")

    monkeypatch.setattr(ocr_check, "check", refused)

    assert main(["--models", str(tmp_path)]) == 1
    assert "no GPU render node is present" in capsys.readouterr().out


def test_the_command_passes_when_the_check_does(monkeypatch, tmp_path):
    asked = {}
    monkeypatch.setattr(
        ocr_check, "check", lambda models, **kwargs: asked.update(models=models, **kwargs)
    )

    assert main(["--models", str(tmp_path), "--lease-root", str(tmp_path / "l")]) == 0
    assert asked["models"] == tmp_path
    assert asked["lease_root"] == tmp_path / "l"
