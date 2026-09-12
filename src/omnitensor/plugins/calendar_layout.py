"""Multilingual calendar layouts migrated from lostutils (ie-arch-50 / OMNI-0647)."""

from __future__ import annotations

import re
import unicodedata
from datetime import date

_TIME_SHAPE = re.compile(r"^\d{2}:\d{2}(:\d{2})?$")


_LOOSE_TIME_AMPM = re.compile(
    r"^(\d{1,2})(?:[:.](\d{2}))?\s*([ap])\.?m\.?$",
    re.IGNORECASE,
)


_LOOSE_TIME_DELIMITED_24H = re.compile(r"^(\d{1,2})[:.](\d{2})(?::(\d{2}))?$")


_LOOSE_TIME_H_24H = re.compile(r"^(\d{1,2})\s*[hH]\s*(\d{2})?$")


_CALENDAR_CLOCK_TEXT = (
    r"\d{1,2}(?:[:.]\d{2}(?::\d{2})?|\s*[hH]\s*\d{0,2}|"
    r"(?:[:.]\d{2})?\s*[ap]\.?m\.?)"
)


_CALENDAR_EVENT_TIME_PREFIX_RE = re.compile(
    rf"^\s*({_CALENDAR_CLOCK_TEXT})(?:\s+|[-:]\s*)(.+)$",
    re.IGNORECASE,
)


_CALENDAR_EVENT_TIME_SUFFIX_RE = re.compile(
    rf"^(.+?)\s+(?:(?:at|as|às|a las|alle|um)\s+)?({_CALENDAR_CLOCK_TEXT})\s*$",
    re.IGNORECASE,
)


_CALENDAR_DAY_RE = re.compile(r"^(\d{1,2})[.)]?(?: (.+))?$")


_CALENDAR_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2}|21\d{2})\b")


_TABLE_DATE_FIND_RE = re.compile(
    r"\b\d{1,4}\s*[/.-]\s*[0-9A-Za-zÀ-ÿ]{1,12}"
    r"(?:\s*[/.-]\s*\d{2,4})?\b"
)


_TABLE_DATE_RE = re.compile(
    r"^(\d{1,4}\s*[/.-]\s*[0-9A-Za-zÀ-ÿ]{1,12}"
    r"(?:\s*[/.-]\s*\d{2,4})?)\s*(.*)$"
)


_CALENDAR_MONTHS = {
    "january": 1,
    "jan": 1,
    "janeiro": 1,
    "janvier": 1,
    "gennaio": 1,
    "enero": 1,
    "januar": 1,
    "february": 2,
    "feb": 2,
    "fevereiro": 2,
    "fevrier": 2,
    "febbraio": 2,
    "febrero": 2,
    "februar": 2,
    "march": 3,
    "mar": 3,
    "marco": 3,
    "mars": 3,
    "marzo": 3,
    "marz": 3,
    "april": 4,
    "apr": 4,
    "abril": 4,
    "avril": 4,
    "aprile": 4,
    "may": 5,
    "maio": 5,
    "mai": 5,
    "maggio": 5,
    "mayo": 5,
    "june": 6,
    "jun": 6,
    "junho": 6,
    "juin": 6,
    "giugno": 6,
    "junio": 6,
    "juni": 6,
    "july": 7,
    "jul": 7,
    "julho": 7,
    "juillet": 7,
    "luglio": 7,
    "julio": 7,
    "juli": 7,
    "august": 8,
    "aug": 8,
    "agosto": 8,
    "aout": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "setembro": 9,
    "septembre": 9,
    "settembre": 9,
    "october": 10,
    "oct": 10,
    "outubro": 10,
    "octobre": 10,
    "ottobre": 10,
    "octubre": 10,
    "oktober": 10,
    "november": 11,
    "nov": 11,
    "novembro": 11,
    "novembre": 11,
    "noviembre": 11,
    "december": 12,
    "dec": 12,
    "dezembro": 12,
    "decembre": 12,
    "dicembre": 12,
    "diciembre": 12,
    "dezember": 12,
}


_CALENDAR_WEEKDAYS = {
    "monday",
    "mon",
    "segunda",
    "segunda feira",
    "lundi",
    "lunedi",
    "lunes",
    "montag",
    "tuesday",
    "tue",
    "terca",
    "terca feira",
    "mardi",
    "martedi",
    "martes",
    "dienstag",
    "wednesday",
    "wed",
    "quarta",
    "quarta feira",
    "mercredi",
    "mercoledi",
    "miercoles",
    "mittwoch",
    "thursday",
    "thu",
    "quinta",
    "quinta feira",
    "jeudi",
    "giovedi",
    "jueves",
    "donnerstag",
    "friday",
    "fri",
    "sexta",
    "sexta feira",
    "vendredi",
    "venerdi",
    "viernes",
    "freitag",
    "saturday",
    "sat",
    "sabado",
    "samedi",
    "sabato",
    "samstag",
    "sunday",
    "sun",
    "domingo",
    "dimanche",
    "domenica",
    "sonntag",
}


_TABLE_DAY_LABELS = {"day", "d", "dd", "dia", "jour", "giorno", "tag"}


_TABLE_MONTH_LABELS = {"month", "m", "mm", "mes", "mois", "mese", "monat"}


_TABLE_YEAR_LABELS = {"year", "y", "yy", "yyyy", "ano", "annee", "anno", "jahr"}


_TABLE_HOUR_LABELS = {
    "hour",
    "hours",
    "h",
    "hh",
    "hora",
    "horas",
    "horario",
    "heure",
    "ora",
    "uhr",
}


_TABLE_MINUTE_LABELS = {
    "minute",
    "minutes",
    "min",
    "mins",
    "minuto",
    "minutos",
    "minuti",
    "minuten",
}


_TABLE_SECOND_LABELS = {
    "second",
    "seconds",
    "sec",
    "secs",
    "segundo",
    "segundos",
    "secondes",
    "secondi",
    "sekunden",
}


_TABLE_ACTIVITY_LABELS = {
    "activity",
    "activities",
    "atividade",
    "atividades",
    "actividad",
    "actividades",
    "activite",
    "activites",
    "attivita",
    "aktivitat",
    "aktivitaten",
    "event",
    "events",
    "evento",
    "eventos",
    "agenda",
    "programa",
    "description",
}


_TABLE_DATE_WORDS = {"date", "data", "fecha", "datum"}


_CALENDAR_HEADING_WORDS = {
    "activities",
    "activity",
    "atividade",
    "atividades",
    "actividad",
    "actividades",
    "attivita",
    "calendar",
    "calendario",
    "calendrier",
    "kalender",
}


_TENTATIVE_EVENT_PHRASES = {
    "a confirmar",
    "a definir",
    "a determiner",
    "a confirmer",
    "da confermare",
    "da definire",
    "por confirmar",
    "por definir",
    "tba",
    "tbc",
    "tbd",
    "to be announced",
    "to be confirmed",
    "to be defined",
    "to be determined",
    "zu bestatigen",
    "zu definieren",
}


_NO_ACTIVITY_EVENT_PHRASES = {
    "keine aktivitat",
    "keine aktivitaten",
    "keine veranstaltung",
    "no activities",
    "no activity",
    "no event",
    "no events",
    "nessun evento",
    "nessuna attivita",
    "sans activite",
    "sans activites",
    "sem atividade",
    "sem atividades",
    "sem evento",
    "sem eventos",
    "sin actividad",
    "sin actividades",
    "sin evento",
    "sin eventos",
}


def _format_normalized_time(hour: int, minute: int = 0, second: int = 0) -> str | None:
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        return None
    suffix = f":{second:02d}" if second else ""
    return f"{hour:02d}:{minute:02d}{suffix}"


def _parse_ampm_time(match: re.Match[str]) -> str | None:
    """Coerce a 12-hour AM/PM regex match into HH:MM (ie-cx-10), or None when
    the hour falls outside the 1-12 range."""
    hour = int(match.group(1))
    if not 1 <= hour <= 12:
        return None
    minute = int(match.group(2) or 0)
    if match.group(3).lower() == "p" and hour != 12:
        hour += 12
    elif match.group(3).lower() == "a" and hour == 12:
        hour = 0
    return _format_normalized_time(hour, minute)


def _parse_24h_time(
    match: re.Match[str],
    *,
    includes_seconds: bool,
) -> str | None:
    """Coerce a 24-hour regex match into HH:MM (ie-cx-10)."""
    return _format_normalized_time(
        int(match.group(1)),
        int(match.group(2) or 0),
        int(match.group(3) or 0) if includes_seconds else 0,
    )


def _normalize_loose_time(clock: str) -> str | None:
    """Coerces a loosely-formatted clock (e.g. '2 PM', '21.15') into HH:MM."""
    clock = clock.strip()
    if _TIME_SHAPE.fullmatch(clock):
        hour, minute, *rest = [int(part) for part in clock.split(":")]
        return _format_normalized_time(hour, minute, rest[0] if rest else 0)
    match = _LOOSE_TIME_AMPM.match(clock)
    if match:
        return _parse_ampm_time(match)
    match = _LOOSE_TIME_DELIMITED_24H.match(clock)
    if match:
        return _parse_24h_time(match, includes_seconds=True)
    match = _LOOSE_TIME_H_24H.match(clock)
    if match:
        return _parse_24h_time(match, includes_seconds=False)
    return None


def _calendar_token(value: str) -> str:
    folded = unicodedata.normalize("NFKD", value.casefold())
    ascii_only = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", ascii_only).strip()


def _has_event_policy_phrase(title: str, phrases: set, prefix_only: bool = False) -> bool:
    token = _calendar_token(title)
    if not token:
        return False
    for phrase in phrases:
        if token == phrase or token.startswith(f"{phrase} "):
            return True
        if not prefix_only and (token.endswith(f" {phrase}") or f" {phrase} " in f" {token} "):
            return True
    return False


def _is_tentative_event_title(title: str) -> bool:
    return _has_event_policy_phrase(title, _TENTATIVE_EVENT_PHRASES)


def _is_no_activity_event_title(title: str) -> bool:
    return _has_event_policy_phrase(title, _NO_ACTIVITY_EVENT_PHRASES, prefix_only=True)


def _calendar_month_year(line: str) -> tuple[int, int] | None:
    token = _calendar_token(line)
    match = re.match(r"^([a-z]+)\s+(\d{4})$", token)
    if not match:
        return None
    month = _CALENDAR_MONTHS.get(match.group(1))
    if month is None:
        return None
    year = int(match.group(2))
    return year, month


def _calendar_document_year(text: str) -> int | None:
    match = _CALENDAR_YEAR_RE.search(text)
    return int(match.group(1)) if match else None


def _calendar_heading_year(line: str) -> int | None:
    """Year carried by a month/year heading (e.g. "January 2026") or a titled
    calendar heading; None for non-heading lines (ie-rel-12)."""
    month_year = _calendar_month_year(line)
    if month_year is not None:
        return month_year[0]
    if _is_calendar_document_heading(line):
        match = _CALENDAR_YEAR_RE.search(line)
        return int(match.group(1)) if match else None
    return None


def _is_calendar_document_heading(line: str) -> bool:
    tokens = set(_calendar_token(line).split())
    return bool(_CALENDAR_YEAR_RE.search(line) and tokens & _CALENDAR_HEADING_WORDS)


def _month_value(value: str) -> int | None:
    token = _calendar_token(value)
    if token.isdigit():
        month = int(token)
        return month if 1 <= month <= 12 else None
    return _CALENDAR_MONTHS.get(token)


def _is_calendar_weekday(line: str) -> bool:
    return _calendar_token(line) in _CALENDAR_WEEKDAYS


def _table_unit(token: str) -> str | None:
    if token in _TABLE_DAY_LABELS:
        return "day"
    if token in _TABLE_MONTH_LABELS:
        return "month"
    if token in _TABLE_YEAR_LABELS:
        return "year"
    if token in _TABLE_HOUR_LABELS:
        return "hour"
    if token in _TABLE_MINUTE_LABELS:
        return "minute"
    if token in _TABLE_SECOND_LABELS:
        return "second"
    return None


def _table_date_order(line: str) -> tuple[str, ...]:
    order: list[str] = []
    for token in _calendar_token(line).split():
        unit = _table_unit(token)
        if unit and unit not in order:
            order.append(unit)
    return tuple(order)


def _is_table_activity_header(line: str) -> bool:
    tokens = set(_calendar_token(line).split())
    return bool(tokens & _TABLE_ACTIVITY_LABELS)


def _table_header_order(line: str) -> tuple[str, ...]:
    order = _table_date_order(line)
    tokens = set(_calendar_token(line).split())
    has_date = bool(order) or bool(tokens & _TABLE_DATE_WORDS)
    return (order or ("day", "month")) if has_date and _is_table_activity_header(line) else ()


def _calendar_day_title(line: str) -> tuple[int, str] | None:
    match = _CALENDAR_DAY_RE.match(" ".join(line.split()))
    if not match:
        return None
    day = int(match.group(1))
    if not 1 <= day <= 31:
        return None
    return day, (match.group(2) or "").strip()


def _calendar_day_numbers(line: str) -> list[int]:
    parts = line.split()
    if not parts or not all(part.isdigit() for part in parts):
        return []
    days = [int(part) for part in parts]
    return days if all(1 <= day <= 31 for day in days) else []


def _calendar_event_time(title: str) -> tuple[str, str]:
    compact = " ".join(title.split())
    for pattern in (_CALENDAR_EVENT_TIME_PREFIX_RE, _CALENDAR_EVENT_TIME_SUFFIX_RE):
        match = pattern.match(compact)
        if not match:
            continue
        first, second = match.group(1).strip(), match.group(2).strip()
        clock, event_title = (
            (first, second) if pattern is _CALENDAR_EVENT_TIME_PREFIX_RE else (second, first)
        )
        normalized = _normalize_loose_time(clock)
        if normalized and event_title:
            return normalized, event_title
    return "", compact


def _calendar_event_line(year: int, month: int, day: int, title: str) -> str:
    try:
        start = date(year, month, day).isoformat()
    except ValueError:
        return ""
    clock, title = _calendar_event_time(title)
    if clock:
        start = f"{start}T{clock}"
    return f"{start} - {title}"


def _map_date_units(
    values: list[str], order: tuple[str, ...], default_year: int | None
) -> dict[str, str]:
    """Map ordered date tokens onto day/month/year, filling year from
    `default_year` when absent (ie-cx-16)."""
    mapped: dict[str, str] = {}
    units = [unit for unit in order if unit in {"day", "month", "year"}]
    if "year" not in units and len(values) > len(units):
        units.append("year")
    for unit, value in zip(units, values, strict=False):
        mapped[unit] = value
    if "year" not in mapped and default_year is not None:
        mapped["year"] = str(default_year)
    return mapped


def _ymd_from_mapped(mapped: dict[str, str]) -> tuple[int, int, int] | None:
    """Validate a day/month/year mapping and return `(year, month, day)`, or
    None when a field is missing or non-numeric (ie-cx-16). Two-digit years
    expand to 2000+."""
    if not {"day", "month", "year"} <= set(mapped):
        return None
    month = _month_value(mapped["month"])
    if month is None:
        return None
    if not mapped["day"].isdigit() or not mapped["year"].isdigit():
        return None
    year = int(mapped["year"])
    year = 2000 + year if year < 100 else year
    return year, month, int(mapped["day"])


def _date_parts_from_values(
    values: list[str], order: tuple[str, ...], default_year: int | None
) -> tuple[int, int, int] | None:
    return _ymd_from_mapped(_map_date_units(values, order, default_year))


def _split_table_date(
    line: str, order: tuple[str, ...], default_year: int | None
) -> tuple[tuple[int, int, int], str] | None:
    match = _TABLE_DATE_RE.match(line)
    date_units = tuple(unit for unit in order if unit in {"day", "month", "year"}) or (
        "day",
        "month",
    )
    if match:
        values = [part.strip() for part in re.split(r"[/.-]", match.group(1))]
        parts = _date_parts_from_values(values, date_units, default_year)
        return (parts, match.group(2).strip()) if parts else None
    tokens = line.split()
    needed = len(date_units) if "year" in date_units else min(2, len(date_units))
    if len(tokens) < needed:
        return None
    parts = _date_parts_from_values(tokens[:needed], date_units, default_year)
    return (parts, " ".join(tokens[needed:])) if parts else None


def _digit_at(parts: list[str], index: int) -> bool:
    """True when `parts[index]` exists and is all digits (ie-cx-11)."""
    return len(parts) > index and parts[index].isdigit()


def _hms_suffix(hour: int, minute: int, second: int) -> str:
    """Render a `THH:MM[:SS]` ISO time suffix, omitting seconds when 0 (ie-cx-11)."""
    return f"T{hour:02d}:{minute:02d}" + (f":{second:02d}" if second else "")


def _split_time_columns(text: str) -> tuple[str, str] | None:
    """Parse whitespace-separated `HH [MM [SS]]` leading columns from a table
    row (ie-cx-11), returning `(Tsuffix, remaining_title)` or None when the
    leading tokens aren't a valid time followed by a title."""
    parts = text.split(maxsplit=3)
    if not _digit_at(parts, 0) or not 0 <= int(parts[0]) <= 23:
        return None
    has_min, has_sec = _digit_at(parts, 1), _digit_at(parts, 2)
    minute = int(parts[1]) if has_min else 0
    second = int(parts[2]) if has_sec else 0
    consumed = 1
    if has_sec:
        consumed = 3
    elif has_min:
        consumed = 2
    if minute > 59 or second > 59 or len(parts) <= consumed:
        return None
    return _hms_suffix(int(parts[0]), minute, second), " ".join(parts[consumed:])


def _split_time_explicit(text: str, has_time_columns: bool) -> tuple[str, str] | None:
    """Parse an explicit `HH[:h MM][:m SS] title` prefix (ie-cx-11), returning
    `(Tsuffix, title)` or None. A bare leading number with no `:`/`h` separator
    is treated as a time only when the table declared time columns."""
    explicit = re.match(
        r"^(\d{1,2})(?:[:hH](\d{2}))?(?:[:mM](\d{2}))?\s+(\S.*)$",
        text,
    )
    if not explicit:
        return None
    clock_prefix = text[: explicit.start(4)]
    if not (has_time_columns or ":" in clock_prefix or "h" in clock_prefix.lower()):
        return None
    hour = int(explicit.group(1))
    minute = int(explicit.group(2) or 0)
    second = int(explicit.group(3) or 0)
    normalized = _format_normalized_time(hour, minute, second)
    if normalized is None:
        return None
    return f"T{normalized}", explicit.group(4).strip()


def _split_table_time(text: str, has_time_columns: bool) -> tuple[str, str]:
    if not text:
        return "", ""
    if has_time_columns:
        columns = _split_time_columns(text)
        if columns is not None:
            return columns
    explicit = _split_time_explicit(text, has_time_columns)
    if explicit is not None:
        return explicit
    return "", text


def _table_row_event(
    line: str, order: tuple[str, ...], default_year: int | None
) -> tuple[str, str] | None:
    parsed = _split_table_date(line, order, default_year)
    if parsed is None:
        return None
    date_parts, title = parsed
    has_time = bool({unit for unit in order if unit in {"hour", "minute", "second"}})
    time_suffix, title = _split_table_time(title, has_time)
    if not time_suffix:
        inline_time, inline_title = _calendar_event_time(title)
        if inline_time:
            time_suffix, title = f"T{inline_time}", inline_title
    dated = _calendar_event_line(*date_parts, title)
    if not dated:
        return None
    if time_suffix:
        start, sep, rest = dated.partition(" - ")
        dated = f"{start}{time_suffix}{sep}{rest}"
    return dated, title


def _table_data_after_header(line: str) -> str:
    match = _TABLE_DATE_FIND_RE.search(line)
    return line[match.start() :] if match else ""


def _table_rows_from_line(
    line: str, order: tuple[str, ...], default_year: int | None
) -> list[tuple[str, str]]:
    matches = [
        match
        for match in _TABLE_DATE_FIND_RE.finditer(line)
        if _split_table_date(match.group(0), order, default_year) is not None
    ]
    if len(matches) <= 1:
        row = _table_row_event(line, order, default_year)
        return [row] if row is not None else []
    rows: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(line)
        row = _table_row_event(line[match.start() : end].strip(), order, default_year)
        if row is not None:
            rows.append(row)
    return rows


class _HierarchyState:
    """Mutable scan state for `_calendar_hierarchy_lines` (ie-cx-12)."""

    def __init__(self) -> None:
        self.current: tuple[int, int] | None = None
        self.pending_day: int | None = None
        self.out: list[str] = []


def _hier_handle_month_year(line: str, st: _HierarchyState) -> bool:
    month_year = _calendar_month_year(line)
    if month_year is None:
        return False
    st.current, st.pending_day = month_year, None
    return True


def _hier_handle_heading(line: str, st: _HierarchyState) -> bool:
    if not _is_calendar_document_heading(line):
        return False
    st.pending_day = None
    return True


def _hier_handle_skip(line: str, st: _HierarchyState) -> bool:
    # Consume (no output) before any month is seen, and on weekday header rows.
    return st.current is None or _is_calendar_weekday(line)


def _hier_handle_day_numbers(line: str, st: _HierarchyState) -> bool:
    day_numbers = _calendar_day_numbers(line)
    if not day_numbers:
        return False
    st.pending_day = day_numbers[-1]
    return True


def _hier_handle_day_title(line: str, st: _HierarchyState) -> bool:
    day_title = _calendar_day_title(line)
    if day_title is None:
        return False
    assert st.current is not None  # _hier_handle_skip consumes current-is-None rows
    st.pending_day = day_title[0]
    if day_title[1]:
        st.out.append(_calendar_event_line(*st.current, st.pending_day, day_title[1]))
    return True


def _hier_handle_pending_day(line: str, st: _HierarchyState) -> bool:
    if st.pending_day is None:
        return False
    assert st.current is not None  # _hier_handle_skip consumes current-is-None rows
    st.out.append(_calendar_event_line(*st.current, st.pending_day, line))
    return True


_HIERARCHY_HANDLERS = (
    _hier_handle_month_year,
    _hier_handle_heading,
    _hier_handle_skip,
    _hier_handle_day_numbers,
    _hier_handle_day_title,
    _hier_handle_pending_day,
)


def _calendar_hierarchy_lines(text: str) -> list[str]:
    st = _HierarchyState()
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if not line:
            continue
        for handler in _HIERARCHY_HANDLERS:
            if handler(line, st):
                break
    return [line for line in st.out if line]


class _TableState:
    """Mutable scan state for `_calendar_table_lines` (ie-cx-01)."""

    def __init__(self) -> None:
        self.active_order: tuple[str, ...] = ()
        self.pending_order: tuple[str, ...] = ()
        self.pending_start = ""
        self.out: list[str] = []


def _table_handle_header(line: str, st: _TableState, year: int | None) -> bool:
    header_order = _table_header_order(line)
    if not header_order:
        return False
    st.active_order, st.pending_order, st.pending_start = header_order, (), ""
    for dated, title in _table_rows_from_line(
        _table_data_after_header(line), st.active_order, year
    ):
        if title:
            st.out.append(dated)
    return True


def _table_handle_pending_date(line: str, st: _TableState, year: int | None) -> bool:
    date_order = _table_date_order(line)
    if not date_order:
        return False
    parses_as_row = _split_table_date(line, st.active_order or date_order, year)
    if _is_table_activity_header(line) or parses_as_row is not None:
        return False
    st.pending_order = date_order
    return True


def _table_handle_promote(line: str, st: _TableState, year: int | None) -> bool:
    if not (st.pending_order and _is_table_activity_header(line)):
        return False
    st.active_order, st.pending_order, st.pending_start = st.pending_order, (), ""
    return True


def _table_handle_pending_start(line: str, st: _TableState, year: int | None) -> bool:
    if not st.pending_start:
        return False
    st.out.append(f"{st.pending_start} - {line}")
    st.pending_start = ""
    return True


def _table_handle_rows(line: str, st: _TableState, year: int | None) -> None:
    # Terminal handler: consumes the line whether or not it yields rows.
    if not st.active_order:
        return
    rows = _table_rows_from_line(line, st.active_order, year)
    if not rows:
        return
    if len(rows) == 1 and not rows[0][1]:
        dated, _title = rows[0]
        st.pending_start = dated.split(" - ", 1)[0]
        return
    st.out.extend(dated for dated, title in rows if title)


_TABLE_HANDLERS = (
    _table_handle_header,
    _table_handle_pending_date,
    _table_handle_promote,
    _table_handle_pending_start,
)


def _calendar_table_lines(text: str) -> list[str]:
    # Document-wide first year is only the fallback for rows before any
    # heading (or documents without one); rows after a heading use the
    # nearest preceding heading's year, so Dec->Jan boundary calendars
    # date correctly (ie-rel-12).
    year = _calendar_document_year(text)
    st = _TableState()
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if not line:
            continue
        heading_year = _calendar_heading_year(line)
        if heading_year is not None:
            year = heading_year
        if not any(handler(line, st, year) for handler in _TABLE_HANDLERS):
            _table_handle_rows(line, st, year)
    return st.out


def _dedupe_lines(lines: list[str]) -> list[str]:
    seen = set()
    out = []
    for line in lines:
        if line in seen:
            continue
        seen.add(line)
        out.append(line)
    return out


def _expanded_calendar_lines(content: str) -> list[str]:
    return _dedupe_lines(_calendar_hierarchy_lines(content) + _calendar_table_lines(content))
