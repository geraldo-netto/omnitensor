"""OMNI-0660: a vision description is held to what the pixels show.

Exact visible text was the only oracle, and both GPU-layer settings read 3/3
fixtures exactly while describing borders and lines that are not there. The
scene facts here come from each fixture's own pixels, never from a model.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from omnitensor.benchmark.scene import (
    SceneFacts,
    judge_scene,
    scene_facts,
)

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "benchmarks" / "results" / "gpu-layer-audit"
WHITE = 255
INK = 0


def canvas(width=100, height=40, boxes=()):
    rows = [[WHITE] * width for _ in range(height)]
    for left, top, right, bottom in boxes:
        for y in range(top, bottom):
            for x in range(left, right):
                rows[y][x] = INK
    return rows


class TestFacts:
    def test_blank_image_has_no_ink_and_no_orientation(self):
        facts = scene_facts(canvas())

        assert facts.ink is None
        assert facts.edge_ink is False
        assert facts.orientation == "none"
        assert facts.sides == frozenset()

    def test_a_text_block_top_left_is_horizontal_and_away_from_edges(self):
        facts = scene_facts(canvas(boxes=[(10, 5, 40, 12)]))

        assert facts.ink == (10, 5, 40, 12)
        assert facts.edge_ink is False
        assert facts.orientation == "horizontal"
        assert facts.sides == {"left", "top"}

    def test_a_tall_block_bottom_right_is_vertical(self):
        facts = scene_facts(canvas(width=40, height=100, boxes=[(30, 70, 35, 95)]))

        assert facts.orientation == "vertical"
        assert facts.sides == {"right", "bottom"}

    def test_a_centred_block_names_no_side(self):
        assert scene_facts(canvas(boxes=[(40, 15, 60, 25)])).sides == frozenset()

    def test_a_rule_reaching_the_edge_is_edge_ink(self):
        assert scene_facts(canvas(boxes=[(0, 35, 100, 36)])).edge_ink is True

    @pytest.mark.parametrize("rows", [[], [[]], [[WHITE, WHITE], [WHITE]]])
    def test_an_image_that_is_not_a_rectangle_is_refused(self, rows):
        with pytest.raises(ValueError):
            scene_facts(rows)


@given(
    width=st.integers(min_value=10, max_value=60),
    height=st.integers(min_value=10, max_value=60),
    data=st.data(),
)
def test_facts_find_exactly_the_inked_box(width, height, data):
    left = data.draw(st.integers(min_value=0, max_value=width - 1))
    right = data.draw(st.integers(min_value=left + 1, max_value=width))
    top = data.draw(st.integers(min_value=0, max_value=height - 1))
    bottom = data.draw(st.integers(min_value=top + 1, max_value=height))

    facts = scene_facts(canvas(width, height, [(left, top, right, bottom)]))

    assert facts.ink == (left, top, right, bottom)
    assert facts.orientation in {"horizontal", "vertical"}
    assert not ({"left", "right"} <= facts.sides or {"top", "bottom"} <= facts.sides)


PLAIN = SceneFacts(100, 40, (10, 5, 40, 12), False)
FRAMED = SceneFacts(100, 40, (0, 0, 100, 40), True)
TALL = SceneFacts(40, 100, (5, 60, 12, 95), False)


class TestJudging:
    @pytest.mark.parametrize(
        "description",
        [
            "A white background with black borders on both sides.",
            "A thin horizontal black line is visible beneath it.",
            "The text sits inside a frame.",
            "The heading is underlined.",
            "A dashed line runs across.",
        ],
    )
    def test_marks_on_a_plain_image_are_inventions(self, description):
        assert judge_scene(description, PLAIN).failed == ("no-invented-marks",)

    @pytest.mark.parametrize(
        "description",
        [
            "A white background with two lines of bold black text.",
            "The first line reads 'Invoice' and the second line reads 'Due'.",
            "Black text at the top left.",
        ],
    )
    def test_lines_of_text_are_not_drawn_lines(self, description):
        assert judge_scene(description, PLAIN).correct is True

    def test_the_picture_frame_is_not_a_drawn_frame(self):
        """Observed: "near the top left corner of the frame" means the image."""
        assert judge_scene("Text near the top left corner of the frame.", PLAIN).correct is True

    def test_a_border_that_is_there_may_be_described(self):
        assert judge_scene("Text inside a black border.", FRAMED).correct is True

    @pytest.mark.parametrize(
        ("description", "correct"),
        [
            ("Text at the bottom right.", False),
            ("Text at the top left.", True),
            ("Text at the top, nothing at the bottom.", True),
            ("A short caption.", True),
        ],
    )
    def test_position_fails_only_on_the_opposite_side(self, description, correct):
        assert ("position" in judge_scene(description, PLAIN).failed) is not correct

    @pytest.mark.parametrize(
        ("description", "facts", "correct"),
        [
            ("The text is rotated.", PLAIN, False),
            ("Text oriented vertically along the left side.", TALL, True),
            ("A horizontal caption.", TALL, False),
            ("A horizontal caption.", PLAIN, True),
            ("Vertical text.", SceneFacts(10, 10, None, False), True),
        ],
    )
    def test_orientation_fails_only_against_the_ink(self, description, facts, correct):
        assert ("orientation" in judge_scene(description, facts).failed) is not correct


def _probe():
    pytest.importorskip("cv2")
    spec = importlib.util.spec_from_file_location("vision_probe", AUDIT / "vision-probe.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_archived_vision_runs_invent_marks_while_reading_text_exactly(tmp_path):
    """The narrow claim stands (3/3 exact text at both settings); the scene
    claim fails on the two fixtures where both settings invented marks."""
    probe = _probe()
    import cv2

    facts = {
        name: scene_facts(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).tolist())
        for name, path, _expected in probe.fixtures(tmp_path)
    }
    runs = json.loads((AUDIT / "vision.json").read_text(encoding="utf-8"))

    verdicts = {
        (run["requestedLayers"], case["case"]): (
            case["correct"],
            judge_scene(case["answer"]["description"], facts[case["case"]]).failed,
        )
        for run in runs
        for case in run["cases"]
    }

    assert verdicts == {
        (layers, name): (True, failed)
        for layers in (-1, 20)
        for name, failed in (
            ("upright", ()),
            ("invoice", ("no-invented-marks",)),
            ("rotated", ("no-invented-marks",)),
        )
    }
