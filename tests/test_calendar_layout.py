"""Permanent layout regressions migrated with ie-arch-50 / OMNI-0647."""

import pytest

from omnitensor.plugins import calendar_layout as import_events


@pytest.mark.parametrize("title", ["2 Marathon", "2 Runners", "2 Topics: follow-up", "2 Hikers"])
def test_ie_rel_81_bare_title_number_is_not_a_clock(title):
    text = f"Calendar 2026\nDate Activity\n01/02 {title}"
    assert import_events._calendar_table_lines(text) == [f"2026-02-01 - {title}"]


@pytest.mark.parametrize("clock", ["02:30", "02h30", "02H30"])
def test_ie_rel_81_explicit_clock_still_parses(clock):
    text = f"Calendar 2026\nDate Activity\n01/02 {clock} Marathon"
    assert import_events._calendar_table_lines(text) == ["2026-02-01T02:30 - Marathon"]


@pytest.mark.parametrize("header", ["Date Activity", "Day Month Activity", "Month Day Activity"])
def test_ie_rel_80_generic_table_preserves_explicit_years(header):
    text = (
        f"Calendar 2026\n{header}\n01/02/2027 Planning meeting\n03/04/2028 Workshop\n05/06 Retreat"
    )
    dates = [line.split(" - ")[0] for line in import_events._calendar_table_lines(text)]
    expected = ["2027-02-01", "2028-04-03", "2026-06-05"]
    if header.startswith("Month"):
        expected = ["2027-01-02", "2028-03-04", "2026-05-06"]
    assert dates == expected


def test_normalize_loose_time_rejects_out_of_range():
    assert import_events._normalize_loose_time("13 PM") is None
    assert import_events._normalize_loose_time("0 AM") is None
    assert import_events._normalize_loose_time("25:00") is None
    assert import_events._normalize_loose_time("21.99") is None
    assert import_events._normalize_loose_time("garbage") is None
    assert import_events._normalize_loose_time("14:00") == "14:00"


def test_calendar_hierarchy_lines_expands_portuguese_month_day_pairs():
    text = """
    Março 2026
    Domingo
    8
    Community Fair
    15
    Support Group T5 10h
    22
    Prep Meeting T1M4 AR
    Abril 2026
    Sunday
    5 Garden Day
    """

    lines = import_events._calendar_hierarchy_lines(text)

    assert lines == [
        "2026-03-08 - Community Fair",
        "2026-03-15T10:00 - Support Group T5",
        "2026-03-22 - Prep Meeting T1M4 AR",
        "2026-04-05 - Garden Day",
    ]


def test_calendar_hierarchy_lines_handles_grid_day_rows():
    text = """
    Março 2026
    Domingo Segunda Terça Quarta Quinta Sexta Sábado
    1 2 3 4 5 6 7
    8
    Mystic Fair BH
    10pm Night Circle
    9 10 11 12 13 14
    15
    Grupo de Apoio T5 10h
    16 17 18 19 20 21
    22
    Encontro Pre. T1M4 AR
    Ritual Online 21.15
    """

    lines = import_events._calendar_hierarchy_lines(text)

    assert lines == [
        "2026-03-08 - Mystic Fair BH",
        "2026-03-08T22:00 - Night Circle",
        "2026-03-15T10:00 - Grupo de Apoio T5",
        "2026-03-22 - Encontro Pre. T1M4 AR",
        "2026-03-22T21:15 - Ritual Online",
    ]


def test_calendar_table_lines_expands_day_month_activity_rows():
    text = """
    CALENDARIO DE ATIVIDADES BOTECUM 2026
    DIA/MES ATIVIDADES BOTECUM
    19/06 astrologia - cap 4
    20/07
    oficina de leitura
    """

    lines = import_events._calendar_table_lines(text)

    assert lines == [
        "2026-06-19 - astrologia - cap 4",
        "2026-07-20 - oficina de leitura",
    ]


def test_calendar_table_lines_expands_compact_extracted_table_line():
    text = (
        "CALENDARIO DE ATIVIDADES BOTECUM 2026\n"
        "DIA/MES ATIVIDADES BOTECUM 19/06 Topic Alpha 26/06 Topic Beta "
        "03/07 Topic Gamma"
    )

    lines = import_events._calendar_table_lines(text)

    assert lines == [
        "2026-06-19 - Topic Alpha",
        "2026-06-26 - Topic Beta",
        "2026-07-03 - Topic Gamma",
    ]


def test_calendar_table_lines_handles_multilingual_headers_and_time_units():
    text = """
    Activities Calendar 2026
    day/month hour minute activities
    5/04 10 30 Garden Day
    Día/Mes Actividades
    11/05 Feria Local
    Giorno/Mese Attività
    7/06 Laboratorio
    Jour/Mois Activités
    12/07 Atelier
    Tag/Monat Aktivitäten
    18/10 Sommer Treffen
    """

    lines = import_events._calendar_table_lines(text)

    assert lines == [
        "2026-04-05T10:30 - Garden Day",
        "2026-05-11 - Feria Local",
        "2026-06-07 - Laboratorio",
        "2026-07-12 - Atelier",
        "2026-10-18 - Sommer Treffen",
    ]


def test_calendar_table_lines_carries_year_from_nearest_heading():
    text = """
    Activities Calendar 2025
    December 2025
    DIA/MES ATIVIDADES
    15/12 Winter gala
    January 2026
    10/01 New year meetup
    """

    lines = import_events._calendar_table_lines(text)

    assert lines == [
        "2025-12-15 - Winter gala",
        "2026-01-10 - New year meetup",
    ]


def test_calendar_table_lines_falls_back_to_document_year_without_heading():
    text = """
    DIA/MES ATIVIDADES
    19/06 Cena social
    programa previsto para 2026
    """

    lines = import_events._calendar_table_lines(text)

    assert lines == ["2026-06-19 - Cena social"]


def test_calendar_table_lines_ignore_malformed_date_candidates():
    text = """
    Calendario 2026
    (per giugno, vedere condizioni tariffarie)
    DIA/MES ATIVIDADES
    19/06 Cena social
    """

    lines = import_events._calendar_table_lines(text)

    assert lines == ["2026-06-19 - Cena social"]


def test_calendar_table_lines_expands_boteccum_schedule_rows():
    text = """
    CALENDARIO DE ATIVIDADES BOTECCUM 2026
    DIA/MES ATIVIDADES BOTECCUM
    19/06 ASTROLOGIA – CAP 4
    26/06 CORPUS HERMETICUM – ITEM 8 E LIBELLUS I
    03/07 ASTROLOGIA – CAP 5
    10/07 CORPUS HERMETICUM – LIBELLI I A IV
    17/07 ASTROLOGIA – CAP 6
    24/07 SEM ATIVIDADE (INICIAÇÕES EUROPA)
    31/07 CORPUS HERMETICUM – LIBELLI V A VIII
    07/08 ASTROLOGIA – CAP 7
    14/08 CORPUS HERMETICUM – LIBELLI IX A X
    21/08 ASTROLOGIA – CAP 8
    28/08 CORPUS HERMETICUM – XI A XII
    04/09 SEM ATIVIDADE (ELEVAÇÃO DE GRAU YNYS II)
    11/09 ASTROLOGIA – CAP 9
    18/09 CORPUS HERMETICUM – XII A XIV
    25/09 ASTROLOGIA – CAP 10
    02/10 CORPUS HERMETICUM – XV A XVIII
    09/10 ASTROLOGIA – CAP 11
    16/10 A DEFINIR
    23/10 ASTROLOGIA – CAP 12
    30/11 A DEFINIR
    06/11 ASTROLOGIA – CAP 13
    13/11 A DEFINIR
    20/11 ASTROLOGIA – CAP 14
    27/11 A DEFINIR
    04/12 ASTROLOGIA – CAP 15
    11/12 A DEFINIR
    18/12 ASTROLOGIA – APENDICES
    """

    lines = import_events._calendar_table_lines(text)

    assert len(lines) == 27
    assert "2026-06-19 - ASTROLOGIA – CAP 4" in lines
    assert "2026-07-24 - SEM ATIVIDADE (INICIAÇÕES EUROPA)" in lines
    assert "2026-10-16 - A DEFINIR" in lines
    assert "2026-11-30 - A DEFINIR" in lines
    assert lines[-1] == "2026-12-18 - ASTROLOGIA – APENDICES"


@pytest.mark.parametrize(
    "text",
    [
        "24 00 Invalid hour",
        "23 60 Invalid minute",
        "23 59 60 Invalid second",
    ],
)
def test_split_time_columns_rejects_invalid_components(text):
    assert import_events._split_time_columns(text) is None


def test_split_time_columns_accepts_hour_minute_second_columns():
    assert import_events._split_time_columns("23 59 58 Countdown") == (
        "T23:59:58",
        "Countdown",
    )
