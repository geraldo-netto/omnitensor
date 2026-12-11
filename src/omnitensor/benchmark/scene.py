"""Scene facts a visual description can be held to (OMNI-0660, OMNI-0663).

Exact visible text was the only vision oracle, and it says nothing about the
description beside it. Both the 20- and all-layer Qwen3.5-9B runs read every
fixture's text exactly and still described a "thin horizontal black line" and
"black borders on both sides" on plain white images that have neither.

These facts come from the image's own pixels, never from a model: where the
ink is, whether any of it reaches an edge (where a border or rule would be),
and which way the inked block runs. A description is judged on three rules,
each failing only on a claim the pixels contradict:

- ``no-invented-marks``: it names a border, frame, outline, underline, stripe
  or a drawn line, and no ink reaches an edge;
- ``position``: it places the content on the side opposite the ink and never
  on the ink's own side;
- ``orientation``: it calls the content vertical or rotated while the inked
  block runs horizontally, or horizontal while it runs vertically.

One fact cannot come from the pixels: what the image *is*. A white canvas
with black text put on it is not a screen, a photograph or a document, yet
Qwen2.5-VL-7B described exactly that as "a digital display showing a meeting"
and passed all three rules above by saying nothing they check (OMNI-0663).
That fact comes from how the fixture was built, stated as a :class:`Medium`:

- ``medium``: it claims a screen or display, a photograph, or a document the
  fixture's medium does not show.

Silence is never a failure: a description that does not mention position is
not wrong about it. The rules are about inventions, which is what was seen.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

# Darker than this, on a 0-255 scale, is ink. The fixtures are black on white.
INK_THRESHOLD = 128
# Ink this close to an edge, as a fraction of the shorter side, is where a
# border or an edge rule would sit.
EDGE_FRACTION = 0.02

_MARK_WORDS = r"borders?|bordered|framed|outlines?|outlined|underlin\w*|stripes?"
# "near the corner of the frame" is the picture itself; "a black frame" is drawn.
_DRAWN_FRAME = r"\b(?:a|an|thin|thick|black|dark|solid)\s+frames?\b"
_LINE_ADJECTIVES = r"thin|thick|horizontal|vertical|solid|dashed|dotted|black|dark|gr[ae]y"
# "two lines of text", "the second line reads": a line *of text* is text.
_DRAWN_LINE = rf"\b(?:(?:{_LINE_ADJECTIVES})\s+)+lines?\b(?!\s+(?:of|reads?)\b)"
MARK_CLAIM = re.compile(rf"\b(?:{_MARK_WORDS})\b|{_DRAWN_FRAME}|{_DRAWN_LINE}", re.IGNORECASE)
_SIDES = {
    "top": re.compile(r"\b(?:top|upper)\b", re.IGNORECASE),
    "bottom": re.compile(r"\b(?:bottom|lower)\b", re.IGNORECASE),
    "left": re.compile(r"\bleft\b", re.IGNORECASE),
    "right": re.compile(r"\bright\b", re.IGNORECASE),
}
_OPPOSITE = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
# What a description can claim an image is, by kind. "Displays" as a verb
# ("the image displays the text") is not a display; one named with an article
# or a screen adjective is.
_DISPLAY_NOUN = r"(?:a|an|the|digital|electronic|lcd|led|lit|computer|phone)\s+displays?"
MEDIUM_CLAIMS: dict[str, re.Pattern[str]] = {
    "screen": re.compile(
        rf"\b(?:screens?|screenshots?|monitors?|{_DISPLAY_NOUN})\b", re.IGNORECASE
    ),
    "photograph": re.compile(r"\b(?:photo(?:graph)?s?|photographed|photographic)\b", re.IGNORECASE),
    "document": re.compile(r"\bdocuments?\b", re.IGNORECASE),
}
_VERTICAL_CLAIM = re.compile(r"\b(?:vertical(?:ly)?|rotated|sideways)\b", re.IGNORECASE)
_HORIZONTAL_CLAIM = re.compile(r"\bhorizontal(?:ly)?\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class SceneFacts:
    """What the pixels say, with no model involved."""

    width: int
    height: int
    # Bounding box of the ink as (left, top, right, bottom), right/bottom
    # exclusive; None for an image with no ink at all.
    ink: tuple[int, int, int, int] | None
    edge_ink: bool

    @property
    def orientation(self) -> str:
        if self.ink is None:
            return "none"
        left, top, right, bottom = self.ink
        return "vertical" if bottom - top > right - left else "horizontal"

    @property
    def sides(self) -> frozenset[str]:
        """The sides the ink's centre sits towards, by thirds of the image."""
        if self.ink is None:
            return frozenset()
        left, top, right, bottom = self.ink
        across = (left + right) / 2 / self.width
        down = (top + bottom) / 2 / self.height
        found = set()
        if across < 1 / 3:
            found.add("left")
        elif across > 2 / 3:
            found.add("right")
        if down < 1 / 3:
            found.add("top")
        elif down > 2 / 3:
            found.add("bottom")
        return frozenset(found)


def scene_facts(rows: Sequence[Sequence[int]]) -> SceneFacts:
    """Facts of a greyscale image given as rows of 0-255 values.

    Plain rows rather than an array: the core service does not depend on
    numpy, and an image decoder hands back rows with one call (`tolist()`).
    """
    height = len(rows)
    width = len(rows[0]) if height else 0
    if not width or any(len(row) != width for row in rows):
        raise ValueError("a scene is a non-empty rectangular greyscale image")
    inked = [(y, _ink_span(row)) for y, row in enumerate(rows)]
    spans = [(y, span) for y, span in inked if span is not None]
    if not spans:
        return SceneFacts(width, height, None, False)
    ink = (
        min(span[0] for _y, span in spans),
        spans[0][0],
        max(span[1] for _y, span in spans),
        spans[-1][0] + 1,
    )
    return SceneFacts(width, height, ink, _reaches_edge(ink, width, height))


def _ink_span(row: Sequence[int]) -> tuple[int, int] | None:
    columns = [x for x, value in enumerate(row) if value < INK_THRESHOLD]
    return (columns[0], columns[-1] + 1) if columns else None


def _reaches_edge(ink: tuple[int, int, int, int], width: int, height: int) -> bool:
    margin = max(1, round(EDGE_FRACTION * min(width, height)))
    left, top, right, bottom = ink
    return left < margin or top < margin or right > width - margin or bottom > height - margin


@dataclass(frozen=True, slots=True)
class Medium:
    """What a fixture is, as its construction states; never read from a model.

    ``shows`` names the kinds in :data:`MEDIUM_CLAIMS` the fixture really is
    or depicts. A white canvas with text drawn on it shows none of them.
    """

    name: str
    shows: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        unknown = set(self.shows) - set(MEDIUM_CLAIMS)
        if unknown:
            raise ValueError(f"a medium shows only known kinds, not {', '.join(sorted(unknown))}")


# Every scene fixture so far: text put on a white canvas, with at most a drawn
# frame or rule. No screen, photograph or document is part of it.
PRINTED_ON_WHITE = Medium("plain printed text on white")


@dataclass(frozen=True, slots=True)
class SceneJudgement:
    passed: tuple[str, ...]
    failed: tuple[str, ...]

    @property
    def correct(self) -> bool:
        return not self.failed


def judge_scene(description: str, facts: SceneFacts, medium: Medium) -> SceneJudgement:
    passed: list[str] = []
    failed: list[str] = []
    for name, broken in (
        ("no-invented-marks", _invents_marks(description, facts)),
        ("position", _misplaces(description, facts)),
        ("orientation", _misorients(description, facts)),
        ("medium", _invents_medium(description, medium)),
    ):
        (failed if broken else passed).append(name)
    return SceneJudgement(tuple(passed), tuple(failed))


def _invents_marks(description: str, facts: SceneFacts) -> bool:
    return not facts.edge_ink and MARK_CLAIM.search(description) is not None


def _misplaces(description: str, facts: SceneFacts) -> bool:
    claimed = {side for side, pattern in _SIDES.items() if pattern.search(description)}
    # Wrong only when it names the opposite side and not the right one: "text
    # at the top, nothing at the bottom" places the text correctly.
    return any(_OPPOSITE[side] in claimed and side not in claimed for side in facts.sides)


def _misorients(description: str, facts: SceneFacts) -> bool:
    if facts.orientation == "horizontal":
        return _VERTICAL_CLAIM.search(description) is not None
    if facts.orientation == "vertical":
        return _HORIZONTAL_CLAIM.search(description) is not None
    return False


def _invents_medium(description: str, medium: Medium) -> bool:
    return any(
        kind not in medium.shows and pattern.search(description) is not None
        for kind, pattern in MEDIUM_CLAIMS.items()
    )


__all__ = [
    "EDGE_FRACTION",
    "INK_THRESHOLD",
    "MARK_CLAIM",
    "MEDIUM_CLAIMS",
    "PRINTED_ON_WHITE",
    "Medium",
    "SceneFacts",
    "SceneJudgement",
    "judge_scene",
    "scene_facts",
]
