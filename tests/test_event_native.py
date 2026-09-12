"""Migrated calendar boundary coverage: ie-arch-50 / OMNI-0647."""

from __future__ import annotations

import builtins
import hashlib
from datetime import date, datetime

import pytest
from hypothesis import given
from hypothesis import strategies as st
from icalendar import Calendar, Event

from omnitensor.plugins import calendar_layout
from omnitensor.plugins.event_native import native_events
from omnitensor.plugins.event_passes import merge
from omnitensor.plugins.event_workload import grounded_event_document, validate_event_grounding
from omnitensor.plugins.events import EventResultError, parse_grounded_event_result
from omnitensor.plugins.fragments import SourceFragment


def fragment(text, source=1, page=1):
    return SourceFragment(
        f"private:job-1:source:{source}:page:{page}",
        "a" * 64,
        page,
        text,
        hashlib.sha256(text.encode()).hexdigest(),
    )


def calendar(*properties):
    return "\n".join(
        (
            "BEGIN:VCALENDAR",
            "VERSION:2.0",
            "BEGIN:VEVENT",
            "UID:one",
            *properties,
            "END:VEVENT",
            "END:VCALENDAR",
            "",
        )
    )


def parsed(text):
    return parse_grounded_event_result(
        grounded_event_document(native_events("job-1", (fragment(text),)))
    )


def test_original_page_evidence_and_file_context_are_preserved():
    pages = (
        fragment("Março 2026", page=1),
        fragment("8\nCommunity Fair", page=2),
        fragment("9\nUnrelated title", source=2),
    )
    result = native_events("job-1", pages)
    assert len(result.events) == 1
    event = result.events[0]
    assert event.label.text == "Community Fair"
    assert event.when.date == "2026-03-08"
    assert len(event.evidence) == 2
    for evidence, page in zip(event.evidence, pages[:2], strict=True):
        assert evidence.span_start == 0 and evidence.span_end == len(page.text)
        assert evidence.text_sha256 == page.text_sha256
    validate_event_grounding(result, "job-1", {page.reference: page for page in pages})
    assert parsed("No event dates or headings").outcome == "refused"


def test_ie_policy_no_activity_skipped_and_tentative_kept():
    result = parsed("Março 2026\n8\nSEM ATIVIDADE\n9\nMeeting a confirmar")
    assert [e.label.text for e in result.events] == ["Meeting a confirmar"]
    assert result.events[0].status == "tentative"
    assert result.events[0].when.needs == ("time",)


@pytest.mark.parametrize(
    "start,end,day,clock,end_day,end_clock,zone",
    [
        (
            "DTSTART;VALUE=DATE:20260801",
            "DTEND;VALUE=DATE:20260803",
            "2026-08-01",
            None,
            "2026-08-03",
            None,
            None,
        ),
        (
            "DTSTART:20260801T000000",
            "DURATION:PT1H",
            "2026-08-01",
            "00:00",
            "2026-08-01",
            "01:00",
            None,
        ),
        (
            "DTSTART:20260801T100005Z",
            "DTEND:20260801T110010Z",
            "2026-08-01",
            "10:00:05",
            "2026-08-01",
            "11:00:10",
            "UTC",
        ),
        (
            "DTSTART;TZID=Europe/Rome:20260801T100000",
            "DTEND:20260801T100000Z",
            "2026-08-01",
            "10:00",
            "2026-08-01",
            "12:00",
            "Europe/Rome",
        ),
    ],
)
def test_ie_ics_start_end_zone_and_clock_precision(
    start, end, day, clock, end_day, end_clock, zone
):
    event = parsed(
        calendar(
            start,
            end,
            "SUMMARY:Fête\\, meeting",
            "LOCATION:Hall\\; A",
            "DESCRIPTION:Bring notes",
            "STATUS:CANCELLED",
            "URL:https://example.test/event",
        )
    ).events[0]
    assert (event.when.date, event.when.time) == (day, clock)
    assert (event.when.end_date, event.when.end_time) == (end_day, end_clock)
    assert (event.when.timezone.name if event.when.timezone else None) == zone
    assert event.when.all_day == (clock is None)
    assert event.where.venue == "Hall; A"
    assert event.label.text == "Fête, meeting"
    assert event.what.text == "Bring notes" and event.status == "cancelled"
    assert event.reference == "https://example.test/event"


def test_ics_undated_and_tentative():
    event = parsed(calendar("STATUS:TENTATIVE")).events[0]
    assert event.label.text == "Untitled event"
    assert event.when.needs == ("date", "time")
    assert event.status == "tentative"


def test_ics_and_layout_zero_second_clocks_deduplicate():
    first = parsed("March 2026\n8\n10h Meeting")
    second = parsed(calendar("DTSTART:20260308T100000", "SUMMARY:Meeting"))
    result = merge((first, second), "job-1")
    assert len(result.events) == 1 and result.duplicates_dropped == 1


def test_ics_all_day_recurrence_fields_and_exceptions():
    event = parsed(
        calendar(
            "DTSTART;VALUE=DATE:20260308",
            "SUMMARY:Meeting",
            "RRULE:FREQ=MONTHLY;INTERVAL=2;BYDAY=SU;BYMONTHDAY=8;BYMONTH=3;BYSETPOS=1;UNTIL=20270308",
            "EXDATE;VALUE=DATE:20260508,20260708",
        )
    ).events[0]
    r = event.repeats
    assert (r.freq, r.interval, r.by_day, r.by_month_day, r.by_month, r.by_set_pos) == (
        "MONTHLY",
        2,
        ("SU",),
        (8,),
        (3,),
        (1,),
    )
    assert r.until == "2027-03-08" and r.exceptions == ("2026-05-08", "2026-07-08")


@pytest.mark.parametrize(
    "properties",
    [
        ("DTSTART:invalid",),
        ("DTSTART;VALUE=DATE:20260801", "DTEND:20260802T100000Z"),
        ("DTSTART:20260801T100000", "DTEND:20260801T110000Z"),
        ("DTSTART:20260801T100000Z", "DTEND:20260801T090000Z"),
        ("DTSTART:20260801T100000Z", "DTSTART:20260802T100000Z"),
    ],
)
def test_invalid_ics_dates_never_publish_unknown_or_impossible_time(properties):
    with pytest.raises(EventResultError):
        parsed(calendar(*properties))


@pytest.mark.parametrize(
    "rule",
    [
        "RDATE;VALUE=DATE:20260802",
        "RECURRENCE-ID;VALUE=DATE:20260802",
        "RRULE:FREQ=WEEKLY;BYHOUR=10",
        "RRULE:FREQ=WEEKLY;UNTIL=20260802T100000Z",
        "RRULE:FREQ=WEEKLY\nEXDATE:20260802T100000Z",
        "RRULE:FREQ=WEEKLY\nRRULE:FREQ=MONTHLY",
    ],
)
def test_ics_unrepresentable_recurrence_is_explicitly_refused(rule):
    with pytest.raises(EventResultError) as error:
        parsed(calendar("DTSTART:20260801T100000Z", rule))
    assert error.value.code == "calendar-unsupported"


def test_ics_parser_unavailable_is_actionable(monkeypatch):
    real_import = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "icalendar":
            raise ImportError("unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    with pytest.raises(EventResultError) as error:
        parsed(calendar("SUMMARY:Meeting"))
    assert error.value.code == "adapter-unavailable"


@given(
    st.dates(min_value=date(1900, 1, 1), max_value=date(2199, 12, 31)),
    st.integers(0, 23),
    st.integers(0, 59),
    st.integers(0, 59),
)
def test_ie_clock_date_property_survives_ics_parse(day, hour, minute, second):
    c = Calendar()
    e = Event()
    e.add(
        "dtstart",
        datetime.combine(day, datetime.min.time()).replace(hour=hour, minute=minute, second=second),
    )
    e.add("summary", "Meeting")
    c.add_component(e)
    event = parsed(c.to_ical().decode()).events[0]
    assert event.when.date == day.isoformat()
    assert datetime.fromisoformat(day.isoformat() + "T" + event.when.time).time() == (
        datetime.min.replace(hour=hour, minute=minute, second=second).time()
    )


@given(st.text(max_size=2000))
def test_ie_calendar_layout_fuzz_is_deterministic(text):
    result = calendar_layout._expanded_calendar_lines(text)
    assert result == calendar_layout._expanded_calendar_lines(text)
    assert len(result) == len(set(result))


@pytest.mark.parametrize(
    "zone,offset",
    [
        ("Europe/Rome", "+02:00"),
        ("America/New_York", "-04:00"),
        ("Asia/Kolkata", "+05:30"),
        ("UTC", "+00:00"),
    ],
)
def test_ics_utc_offset_is_explicit_and_correct(zone, offset):
    event = parsed(calendar(f"DTSTART;TZID={zone}:20260801T100000", "SUMMARY:Meeting")).events[0]
    assert event.when.timezone.utc_offset == offset


def test_ics_leading_blank_lines_are_not_misclassified_as_layout():
    assert (
        parsed("\n\n" + calendar("DTSTART;VALUE=DATE:20260801", "SUMMARY:Meeting"))
        .events[0]
        .label.text
        == "Meeting"
    )


@pytest.mark.parametrize("end", ["DTEND:20260801T100000Z", "DTEND;VALUE=DATE:20260802"])
def test_ics_invalid_end_has_diagnostic_cause(end):
    with pytest.raises(EventResultError) as error:
        native_events("job-1", (fragment(calendar("DTSTART:20260801T100000Z", end)),))
    assert error.value.code == "calendar-invalid"
    assert isinstance(error.value.__cause__, ValueError)
    assert error.value.__cause__.args and error.value.__cause__.args[0]


@given(st.sampled_from(["text", "ocr"]), st.integers(min_value=1, max_value=12))
def test_reading_provenance_survives_split_and_rejoined_pages(read_as, window):
    from test_extraction import Adapter, extract_all

    from omnitensor.plugins.events import source_fragments
    from omnitensor.plugins.extraction import PageContent

    content = "March 2026\n8\nMeeting"
    extracted = extract_all(
        Adapter([PageContent(1, content, read_as=read_as)]), max_characters=window
    )
    fragments = source_fragments(extracted, "private:job-1:source:1", "a" * 64)
    result = parse_grounded_event_result(grounded_event_document(native_events("job-1", fragments)))
    assert result.events[0].evidence[0].read_as == read_as
    assert result.events[0].label.text == "Meeting"
