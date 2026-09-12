"""Read structural ICS values without asking a model to guess dates or zones."""

from __future__ import annotations

from datetime import UTC, date, datetime

from .events import (
    EventCandidate,
    EventPlace,
    EventResultError,
    EventTimezone,
    EventWhen,
    Recurrence,
    SourceEvidence,
    Stated,
)


def is_calendar_text(text: str) -> bool:
    return text.lstrip().upper().startswith("BEGIN:VCALENDAR")


def calendar_candidates(text: str, evidence: tuple[SourceEvidence, ...]) -> list[EventCandidate]:
    try:
        from icalendar import Calendar  # noqa: PLC0415 - optional isolated-worker parser
    except ImportError as error:
        raise EventResultError("adapter-unavailable", "install the events extra for ICS") from error
    try:
        calendar = Calendar.from_ical(text)
        return [
            _candidate(component, index, evidence)
            for index, component in enumerate(calendar.walk("VEVENT"), 1)
        ]
    except EventResultError:
        raise
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        raise EventResultError(
            "calendar-invalid", "calendar contains invalid event data"
        ) from error


def _moment(component, name: str):
    value = component.get(name)
    if value is None:
        return None
    decoded = getattr(value, "dt", None)
    if not isinstance(decoded, date):
        raise ValueError("calendar date is invalid")
    return decoded


def _parts(moment) -> tuple[str | None, str | None]:
    if moment is None:
        return None, None
    if isinstance(moment, datetime):
        return moment.date().isoformat(), moment.time().isoformat(
            timespec="seconds" if moment.second else "minutes"
        )
    return moment.isoformat(), None


def _zone(moment) -> EventTimezone | None:
    if not isinstance(moment, datetime) or moment.utcoffset() is None:
        return None
    # A custom VTIMEZONE is representable by its stated instant in UTC even
    # when its private TZID has no corresponding IANA name on this machine.
    name = getattr(moment.tzinfo, "key", None) or "UTC"
    offset = moment.utcoffset() if name != "UTC" else UTC.utcoffset(moment)
    minutes = int(offset.total_seconds() // 60)
    sign = "+" if minutes >= 0 else "-"
    hours, minutes = divmod(abs(minutes), 60)
    return EventTimezone(name, f"{sign}{hours:02}:{minutes:02}", "stated")


def _calendar_when(component) -> EventWhen:
    start = _moment(component, "DTSTART")
    end = _moment(component, "DTEND")
    if end is None and start is not None and component.get("DURATION") is not None:
        end = start + component.decoded("DURATION")
    _validate_moments(start, end)
    zone = _zone(start)
    if zone is not None:
        start = start.astimezone(UTC) if zone.name == "UTC" else start
        if isinstance(end, datetime) and end.utcoffset() is not None:
            end = end.astimezone(start.tzinfo)
    day, clock = _parts(start)
    end_day, end_clock = _parts(end)
    return EventWhen(
        date=day,
        time=clock,
        end_date=end_day,
        end_time=end_clock,
        all_day=isinstance(start, date) and not isinstance(start, datetime),
        timezone=zone,
        is_past=day is not None and day < datetime.now().date().isoformat(),
    )


def _candidate(component, index: int, evidence: tuple[SourceEvidence, ...]) -> EventCandidate:
    description = str(component.get("DESCRIPTION", "")).strip()
    location = str(component.get("LOCATION", "")).strip()
    status = str(component.get("STATUS", "CONFIRMED")).upper()
    return EventCandidate(
        f"ics-{index}",
        Stated(str(component.get("SUMMARY", "")).strip() or "Untitled event", "stated"),
        _calendar_when(component),
        "pending",
        evidence,
        what=Stated(description, "stated") if description else None,
        repeats=_recurrence(component),
        where=EventPlace("physical", "stated", venue=location) if location else None,
        status={"CANCELLED": "cancelled", "TENTATIVE": "tentative"}.get(status, "scheduled"),
        reference=str(component.get("URL")) if component.get("URL") else None,
    )


def _validate_moments(start, end) -> None:
    if end is None:
        return
    if type(start) is not type(end):
        raise ValueError("calendar start and end must have the same date type")
    if end <= start:
        raise ValueError("calendar end must follow start")


def _recurrence(component) -> Recurrence | None:
    if any(key in component for key in ("RDATE", "RECURRENCE-ID")):
        raise EventResultError(
            "calendar-unsupported", "recurrence overrides need a calendar editor"
        )
    rule = component.get("RRULE")
    if rule is None:
        return None
    if not hasattr(rule, "keys") or set(rule) - {
        "FREQ",
        "INTERVAL",
        "BYDAY",
        "BYMONTHDAY",
        "BYMONTH",
        "BYSETPOS",
        "COUNT",
        "UNTIL",
    }:
        raise EventResultError("calendar-unsupported", "recurrence rule exceeds the event contract")
    until = rule.get("UNTIL", [None])[0]
    if isinstance(until, datetime):
        raise EventResultError(
            "calendar-unsupported", "timed recurrence cutoff needs a calendar editor"
        )
    return Recurrence(
        freq=str(rule["FREQ"][0]),
        text=rule.to_ical().decode(),
        interval=int(rule.get("INTERVAL", [1])[0]),
        by_day=tuple(str(value) for value in rule.get("BYDAY", [])),
        by_month_day=tuple(int(value) for value in rule.get("BYMONTHDAY", [])),
        by_month=tuple(int(value) for value in rule.get("BYMONTH", [])),
        by_set_pos=tuple(int(value) for value in rule.get("BYSETPOS", [])),
        count=int(rule["COUNT"][0]) if "COUNT" in rule else None,
        until=until.isoformat() if until is not None else None,
        exceptions=_exceptions(component),
    )


def _exceptions(component) -> tuple[str, ...]:
    values = component.get("EXDATE", [])
    values = values if isinstance(values, list) else [values]
    dates = []
    for value in values:
        for excluded in value.dts:
            if isinstance(excluded.dt, datetime):
                raise EventResultError(
                    "calendar-unsupported", "timed exceptions need a calendar editor"
                )
            dates.append(excluded.dt.isoformat())
    return tuple(dates)
