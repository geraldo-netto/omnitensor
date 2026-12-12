"""OMNI-0714: a generation that does not end is judged, never capped."""

from __future__ import annotations

import pytest

from omnitensor.benchmark.endless import (
    SLOWER_THAN_FINISHED,
    EndlessGenerationError,
    EndlessGenerationWatch,
    repeating_period,
)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_a_block_repeated_back_to_back_is_found():
    assert repeating_period("abc" * 400) == 3
    assert repeating_period(("abc" * 400)[:-1]) == 3
    assert repeating_period("x" * 1024) == 1


def test_text_that_does_not_repeat_is_not_a_loop():
    assert repeating_period("") is None
    assert repeating_period("".join(chr(33 + i % 90) + str(i) for i in range(500))) is None
    assert repeating_period('{"a":1,"b":2}' * 3) is None  # repeated, but not enough times


def test_a_looping_stream_is_stopped_and_says_why():
    watch = EndlessGenerationWatch()

    with pytest.raises(EndlessGenerationError):
        for _ in range(100):
            watch.observe("the same sentence again. ")

    assert "repeats a 25-character block" in watch.verdict


def test_a_long_answer_that_never_repeats_is_never_stopped():
    watch = EndlessGenerationWatch()

    for index in range(20_000):
        watch.observe(f"item {index}, ")

    assert watch.verdict is None


def test_a_case_far_longer_than_the_finished_ones_is_stopped():
    clock = Clock()
    watch = EndlessGenerationWatch([3.0, 12.0, 5.0], clock=clock)

    clock.now = SLOWER_THAN_FINISHED * 12.0
    watch.raise_if_cancelled()
    clock.now += 1
    with pytest.raises(EndlessGenerationError):
        watch.raise_if_cancelled()
    assert "over 10 times the slowest finished case" in watch.verdict


def test_with_no_finished_case_there_is_nothing_to_compare_against():
    clock = Clock()
    watch = EndlessGenerationWatch(clock=clock)

    clock.now = 10**9
    watch.raise_if_cancelled()

    assert watch.verdict is None
    assert watch.cancelled is False
