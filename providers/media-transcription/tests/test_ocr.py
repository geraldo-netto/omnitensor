"""The enrichment lane's one promise: it never raises into a job.

And its placement: one card, the workload's, never a second by rank (OMNI-0685).
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import omnitensor_media_transcription.ocr as ocr_module
import pytest
from omnitensor_media_transcription.ocr import OcrReading, OcrRefusal, VulkanOcr

from omnitensor import gpu_choice
from omnitensor.discovery import Device

INTEGRATED = (0x1002, 0x164E)
DISCRETE = (0x1002, 0x73FF)


def _ncnn(cards):
    """A fake ncnn listing ``(name, kind, (vendor, device))`` in its own order.

    ncnn reports 0 discrete, 1 integrated, 2 virtual and 3 software (CPU).
    """
    return SimpleNamespace(
        get_gpu_count=lambda: len(cards),
        get_gpu_info=lambda index: SimpleNamespace(
            device_name=lambda: cards[index][0],
            type=lambda: cards[index][1],
            vendor_id=lambda: cards[index][2][0],
            device_id=lambda: cards[index][2][1],
        ),
    )


def _card(device_id, identity, *, drives_display):
    return Device(
        id=device_id,
        backend="gpu",
        name="AMD GPU",
        kind="dri",
        vendor=f"0x{identity[0]:04x}",
        hardware_id=f"0x{identity[1]:04x}",
        drives_display=drives_display,
    )


def _engines(monkeypatch):
    """Record every engine built, and on which device."""
    built = []

    def fake_build(det, rec, keys, device):
        engine = SimpleNamespace(
            device=device,
            closed=False,
            read=lambda _image: SimpleNamespace(lines=(SimpleNamespace(text="hello"),)),
        )
        engine.close = lambda: setattr(engine, "closed", True)
        built.append(engine)
        return engine

    monkeypatch.setattr(ocr_module, "_build_engine", fake_build)
    monkeypatch.setattr(ocr_module, "_load_image", lambda _p: "image")
    return built


def test_unmounted_artifacts_are_a_remembered_refusal(tmp_path):
    reader = VulkanOcr(None, None, None)
    outcome = reader.read(tmp_path / "frame.png")
    assert isinstance(outcome, OcrRefusal)
    assert outcome.code == "ocr-artifacts-unmounted"
    assert reader.read(tmp_path / "frame.png") is not None


def test_a_broken_placement_refuses_once_and_answers_fast(tmp_path, monkeypatch):
    for name in ("det.param", "rec.param", "keys.txt"):
        (tmp_path / name).write_text("x")
    reader = VulkanOcr(tmp_path / "det.param", tmp_path / "rec.param", tmp_path / "keys.txt")
    attempts = []

    def breaking(_self):
        attempts.append(1)
        raise RuntimeError("no vulkan device on this machine")

    monkeypatch.setattr(VulkanOcr, "_place", breaking)
    first = reader.read(tmp_path / "frame.png")
    second = reader.read(tmp_path / "frame.png")
    assert isinstance(first, OcrRefusal) and first.code == "ocr-failed"
    assert isinstance(second, OcrRefusal)
    # The broken stack was not rebuilt per frame.
    assert attempts == [1]


def test_a_failed_frame_does_not_condemn_the_next(tmp_path, monkeypatch):
    for name in ("det.param", "rec.param", "keys.txt"):
        (tmp_path / name).write_text("x")
    reader = VulkanOcr(tmp_path / "det.param", tmp_path / "rec.param", tmp_path / "keys.txt")

    def placed(self):
        self._device = "the workload's card"

    monkeypatch.setattr(VulkanOcr, "_place", placed)
    answers = iter([ValueError("torn frame"), OcrReading(())])

    def scripted(_self, _path):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(VulkanOcr, "_shared_read", scripted)
    first = reader.read(tmp_path / "frame.png")
    assert isinstance(first, OcrRefusal) and first.code == "ocr-failed"
    # The reader survives; the next frame is answered.
    assert isinstance(reader.read(tmp_path / "frame.png"), OcrReading)


def _mounted(tmp_path) -> VulkanOcr:
    for name in ("det.param", "rec.param", "keys.txt"):
        (tmp_path / name).write_text("x")
    return VulkanOcr(tmp_path / "det.param", tmp_path / "rec.param", tmp_path / "keys.txt")


def test_two_visible_cards_build_on_the_workloads_card_only(tmp_path, monkeypatch):
    """OMNI-0685: with both cards visible the engine went to a resident lane on
    ``hardware_devices(ncnn)[1]`` — the integrated card driving the monitor on
    this host. It is built on the workload's card now, and on no second one."""
    monkeypatch.setitem(
        sys.modules,
        "ncnn",
        _ncnn((("AMD Radeon RX 6600 XT", 0, DISCRETE), ("AMD Radeon 610M", 1, INTEGRATED))),
    )
    monitor = _card("gpu-renderD129", INTEGRATED, drives_display=True)
    quiet = _card("gpu-renderD128", DISCRETE, drives_display=False)
    monkeypatch.setattr(gpu_choice, "chosen_gpu", lambda: quiet)
    built = _engines(monkeypatch)
    reader = _mounted(tmp_path)

    for frame in ("a.png", "b.png", "c.png"):
        assert isinstance(reader.read(tmp_path / frame), OcrReading)

    assert {(engine.device.index, engine.device.name) for engine in built} == {
        (0, "AMD Radeon RX 6600 XT")
    }
    assert all(engine.device.device_id == DISCRETE[1] for engine in built)
    assert monitor.id not in {engine.device.name for engine in built}


def test_the_workloads_card_wins_whatever_rank_says(tmp_path, monkeypatch):
    """A card ranked second is used when it is the one chosen, and only then:
    rank decides nothing."""
    monkeypatch.setitem(
        sys.modules,
        "ncnn",
        _ncnn((("AMD Radeon RX 6600 XT", 0, DISCRETE), ("AMD Radeon 610M", 1, INTEGRATED))),
    )
    stored = _card("gpu-renderD129", INTEGRATED, drives_display=False)
    monkeypatch.setattr(gpu_choice, "chosen_gpu", lambda: stored)
    built = _engines(monkeypatch)

    assert isinstance(_mounted(tmp_path).read(tmp_path / "a.png"), OcrReading)
    assert [engine.device.index for engine in built] == [1]


def test_a_sole_card_in_the_sandbox_is_the_workloads(tmp_path, monkeypatch):
    """Inside the sandbox only the workload's render node is mounted."""
    monkeypatch.setitem(sys.modules, "ncnn", _ncnn((("AMD Radeon 610M", 1, INTEGRATED),)))
    monkeypatch.setattr(gpu_choice, "chosen_gpu", pytest.fail)
    built = _engines(monkeypatch)

    assert isinstance(_mounted(tmp_path).read(tmp_path / "a.png"), OcrReading)
    assert [engine.device.index for engine in built] == [0]


def test_no_card_for_the_workload_is_a_remembered_refusal(tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "ncnn",
        _ncnn((("AMD Radeon RX 6600 XT", 0, DISCRETE), ("AMD Radeon 610M", 1, INTEGRATED))),
    )
    asked = []

    def absent():
        asked.append(1)
        raise gpu_choice.GpuChoiceError("gpu-renderD130 was stored as the default")

    monkeypatch.setattr(gpu_choice, "chosen_gpu", absent)
    built = _engines(monkeypatch)
    reader = _mounted(tmp_path)

    first = reader.read(tmp_path / "a.png")
    second = reader.read(tmp_path / "b.png")

    assert isinstance(first, OcrRefusal) and first.code == "ocr-no-device"
    assert "gpu-renderD130" in first.detail
    assert second is first
    assert asked == [1]
    assert built == []


def test_one_card_builds_per_frame_and_gives_the_engine_back(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "ncnn", _ncnn((("AMD Radeon RX 6600 XT", 0, DISCRETE),)))
    built = _engines(monkeypatch)
    reader = _mounted(tmp_path)
    reader.read(tmp_path / "a.png")
    reader.read(tmp_path / "b.png")
    # Rebuilt per frame, never held beside a loaded vision model.
    assert len(built) == 2
    assert all(engine.closed for engine in built)
    assert not hasattr(reader, "close"), "nothing is held between frames"


def test_the_provider_holds_no_second_lane():
    """No process, queue or rank-picked device remains to come back by accident."""
    source = Path(ocr_module.__file__).read_text()

    for gone in ("hardware_devices", "multiprocessing", "_lane_worker", "_resident", "[1]"):
        assert gone not in source


@pytest.mark.skipif(
    not Path("/backups/disk2/projects/cinnamon/vulkanocr/PaddleOCR-ncnn-CPP/models").is_dir(),
    reason="model ports are not fetched here",
)
def test_live_read_answers_lines_with_coordinates(tmp_path):
    import cv2
    import numpy as np

    models = Path("/backups/disk2/projects/cinnamon/vulkanocr/PaddleOCR-ncnn-CPP/models")
    reader = VulkanOcr(
        models / "PP_OCRv6_medium_det.param",
        models / "PP_OCRv6_medium_rec.param",
        models / "ppocr_keys_v6.txt",
    )
    frame = tmp_path / "frame.png"
    image = np.full((80, 640, 3), 255, dtype=np.uint8)
    cv2.putText(image, "Vulkan 1234", (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    cv2.imwrite(str(frame), image)
    result = reader.read(frame)
    assert isinstance(result, OcrReading), result
    assert [line.text for line in result.lines] == ["Vulkan 1234"]
    assert result.lines[0].center_y < 80
