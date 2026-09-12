"""Deterministic calendar candidates, grounded in the original private pages.

Calendar layout parsing migrated from lostutils (ie-arch-50 / OMNI-0647).
Pages are grouped only within one selected file so headings cannot date an
unrelated document. Evidence includes the original pages carrying that context,
never the synthesized ISO lines used to construct candidates.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime

from .calendar_layout import (
    _expanded_calendar_lines,
    _is_no_activity_event_title,
    _is_tentative_event_title,
)
from .events import EventCandidate, EventWhen, GroundedEventResult, SourceEvidence, Stated
from .fragments import SourceFragment
from .icalendar_input import calendar_candidates, is_calendar_text


def native_events(request_id: str, fragments: Sequence[SourceFragment]) -> GroundedEventResult:
    groups: dict[str, list[SourceFragment]] = defaultdict(list)
    for fragment in fragments:
        groups[fragment.reference.rsplit(":page:", 1)[0]].append(fragment)
    events = []
    for pages in groups.values():
        content = "\n".join(page.text for page in pages)
        evidence = tuple(_evidence(page) for page in pages if page.text)
        if is_calendar_text(content):
            candidates = calendar_candidates(content, evidence)
        else:
            candidates = _layout_candidates(content, evidence)
        events.extend(candidates)
    outcome = "succeeded" if events else "refused"
    return GroundedEventResult(request_id, outcome, "native-calendar", "", tuple(events))


def _evidence(page: SourceFragment) -> SourceEvidence:
    return SourceEvidence(
        page.reference,
        page.source_sha256,
        page.page,
        0,
        len(page.text),
        page.text_sha256,
        page.read_as,
    )


def _layout_candidates(content: str, evidence: tuple[SourceEvidence, ...]) -> list[EventCandidate]:
    events = []
    for line in _expanded_calendar_lines(content):
        stamp, label = line.split(" - ", 1)
        if _is_no_activity_event_title(label):
            continue
        day, _, clock = stamp.partition("T")
        events.append(
            EventCandidate(
                f"layout-{len(events) + 1}",
                Stated(label, "stated"),
                EventWhen(
                    date=day, time=clock or None, is_past=day < datetime.now().date().isoformat()
                ),
                "pending",
                evidence,
                status="tentative" if _is_tentative_event_title(label) else "scheduled",
            )
        )
    return events
