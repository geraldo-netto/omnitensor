"""Judge a generation that does not end (OMNI-0714).

Calibration runs a model on every case of a workload with no output cap and no
fixed timeout, so a model that loops would hold the card for hours. This is the
rule that ends that, and it is a disqualification, not a limit: nothing here
shortens an answer. A case is judged not to end when either

- it has run for far longer than the same model's finished cases on the same
  workload (:data:`SLOWER_THAN_FINISHED`, as a multiple of the slowest of them,
  so there is nothing to compare against on a model's first case), or
- the text streamed so far repeats: its last stretch is one short block
  repeated back to back (:data:`REPEAT_WINDOWS` and :data:`MINIMUM_REPEATS`).

The model is then not fit for that workload, and only for that workload.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

#: A case that has run this many times as long as the slowest finished case of
#: the same model on the same workload is not going to end.
SLOWER_THAN_FINISHED = 10
#: The stretches of streamed text looked at for a repeating block, in characters.
REPEAT_WINDOWS = (1024, 8192)
#: How many times the block must repeat, back to back, to count as a loop.
MINIMUM_REPEATS = 10
#: Streamed characters between two looks at the text, so a long stream is not
#: rescanned for every token.
LOOK_EVERY = 256


class EndlessGenerationError(Exception):
    """Raised inside the decode when a generation is judged not to end."""


def repeating_period(text: str, repeats: int = MINIMUM_REPEATS) -> int | None:
    """The length of the block ``text`` is made of ``repeats`` times over, if it is.

    ``text`` is periodic when it equals a block repeated, the last repetition
    possibly cut short; the shortest such block is found with the
    prefix function, in time linear in ``text``.
    """
    size = len(text)
    if size == 0:
        return None
    fail = [0] * size
    for index in range(1, size):
        length = fail[index - 1]
        while length and text[index] != text[length]:
            length = fail[length - 1]
        if text[index] == text[length]:
            length += 1
        fail[index] = length
    period = size - fail[-1]
    return period if size >= period * repeats else None


class EndlessGenerationWatch:
    """A cancellation token and a stream observer that end a generation which loops.

    Both are called from the decode thread for every streamed chunk. One watch
    judges one case; build a new one for the next, with the finished cases'
    seconds so far.
    """

    def __init__(
        self,
        finished_seconds: Sequence[float] = (),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._slowest = max(finished_seconds, default=0.0)
        self._clock = clock
        self._started = clock()
        self._tail = ""
        self._seen = 0
        self._looked_at = 0
        self.verdict: str | None = None

    @property
    def cancelled(self) -> bool:
        return False

    def raise_if_cancelled(self) -> None:
        """Called before every chunk is read: the time rule."""
        if self._slowest <= 0:
            return
        elapsed = self._clock() - self._started
        if elapsed > SLOWER_THAN_FINISHED * self._slowest:
            self._end(
                f"ran {elapsed:.0f} s without an answer, over {SLOWER_THAN_FINISHED} times "
                f"the slowest finished case of this model ({self._slowest:.1f} s)"
            )

    def observe(self, text: str) -> None:
        """Called with every streamed piece of text: the repetition rule."""
        # Only the stretch the windows look at is kept; the count is of everything.
        self._tail = (self._tail + text)[-max(REPEAT_WINDOWS) :]
        self._seen += len(text)
        if self._seen - self._looked_at < LOOK_EVERY:
            return
        self._looked_at = self._seen
        for window in REPEAT_WINDOWS:
            if self._seen < window:
                continue
            period = repeating_period(self._tail[-window:])
            if period is not None:
                self._end(
                    f"the streamed text repeats a {period}-character block "
                    f"({self._seen} characters so far)"
                )

    def _end(self, reason: str) -> None:
        self.verdict = reason
        raise EndlessGenerationError(reason)


__all__ = [
    "LOOK_EVERY",
    "MINIMUM_REPEATS",
    "REPEAT_WINDOWS",
    "SLOWER_THAN_FINISHED",
    "EndlessGenerationWatch",
    "EndlessGenerationError",
    "repeating_period",
]
