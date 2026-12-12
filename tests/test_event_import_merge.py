"""ie-arch-50 / OMNI-0647: legacy formats reach the production workload."""

import json
from pathlib import Path

import pytest
from test_event_workload import Progress, request, running_plugin

from omnitensor.sdk import CancellationController


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "suffix,content,label",
    [
        (".txt", "Março 2026\n8\nCommunity Fair", "Community Fair"),
        (
            ".ics",
            "BEGIN:VCALENDAR\nVERSION:2.0\nBEGIN:VEVENT\nUID:a\n"
            "DTSTART;VALUE=DATE:20260308\nSUMMARY:Community Fair\n"
            "END:VEVENT\nEND:VCALENDAR\n",
            "Community Fair",
        ),
    ],
)
async def test_omni_0647_native_candidates_survive_model_omissions(
    tmp_path, suffix, content, label
):
    source = tmp_path / ("calendar" + suffix)
    source.write_text(content)
    plugin, worker, store = await running_plugin(tmp_path, source)

    async def omit(task, generation, cancellation, progress):
        await progress.report(type("ProgressUpdate", (), {"fraction": 0.5})())
        return json.dumps(
            {
                "version": 2,
                "requestId": generation.request_id,
                "outcome": "refused",
                "code": "no-event-found",
                "detail": "",
                "duplicatePolicy": "keep-first-label-date-time-place",
                "confirmationState": "refused",
                "events": [],
            }
        )

    worker.generate = omit
    result = await plugin.execute(request(source), CancellationController(), Progress())
    assert result.output["events"][0]["label"]["text"] == label
    assert result.output["events"][0]["confirmation"] == "pending"
    assert result.output["events"][0]["when"]["date"] == "2026-03-08"
    assert result.output["events"][0]["evidence"][0]["sourceRef"].startswith("private:job-1:")


def test_omni_0647_ics_recurrence_is_preserved_on_confirmed_export():
    from omnitensor.plugins.event_native import native_events
    from omnitensor.plugins.event_workload import confirmed_ics, grounded_event_document
    from omnitensor.plugins.fragments import SourceFragment

    text = (
        "BEGIN:VCALENDAR\nVERSION:2.0\nBEGIN:VEVENT\nUID:a\n"
        "DTSTART:20260308T100000Z\nSUMMARY:Weekly\nRRULE:FREQ=WEEKLY;COUNT=4\n"
        "END:VEVENT\nEND:VCALENDAR\n"
    )
    fragment = SourceFragment("private:job-1:source:1:page:1", "a" * 64, 1, text, "b" * 64)
    result = native_events("job-1", (fragment,))
    document = grounded_event_document(result)
    assert "RRULE:FREQ=WEEKLY;COUNT=4" in confirmed_ics(document, ["ics-1"], [])


@pytest.mark.parametrize(
    "dates",
    [
        "DTSTART:20260308T100000Z\nDTEND:20260308T090000Z",
        "DTSTART:20260308T100000Z\nDTSTART:20260309T100000Z",
    ],
)
def test_omni_0647_bad_calendar_dates_fail_with_domain_error(dates):
    from omnitensor.plugins.event_native import native_events
    from omnitensor.plugins.events import EventResultError
    from omnitensor.plugins.fragments import SourceFragment

    text = (
        "BEGIN:VCALENDAR\nVERSION:2.0\nBEGIN:VEVENT\nUID:a\n"
        + dates
        + "\nSUMMARY:Review\nEND:VEVENT\nEND:VCALENDAR\n"
    )
    fragment = SourceFragment("private:job-1:source:1:page:1", "a" * 64, 1, text, "b" * 64)
    with pytest.raises(EventResultError):
        native_events("job-1", (fragment,))


@pytest.mark.asyncio
async def test_omni_0647_structural_ics_does_not_depend_on_generation(tmp_path):
    source = tmp_path / "calendar.ics"
    source.write_text(
        "BEGIN:VCALENDAR\nVERSION:2.0\nBEGIN:VEVENT\nUID:a\n"
        "DTSTART:20260308T100000Z\nSUMMARY:Weekly\nRRULE:FREQ=WEEKLY;COUNT=4\n"
        "END:VEVENT\nEND:VCALENDAR\n"
    )
    plugin, worker, _ = await running_plugin(tmp_path, source)

    async def unexpected(*args, **kwargs):
        pytest.fail("structural ICS must not depend on model omissions or guesses")

    worker.generate = unexpected
    result = await plugin.execute(request(source), CancellationController(), Progress())
    assert result.output["events"][0]["repeats"]["count"] == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind, expected",
    [
        ("hierarchy", {"Mystic Fair BH", "Garden Day"}),
        ("table", {"Topic Alpha", "Topic Beta", "Topic Gamma", "Garden Day", "Atelier"}),
    ],
)
async def test_ie_pdf_fixtures_reach_native_workload_candidates(tmp_path, kind, expected):
    source = Path(__file__).parent / "fixtures" / f"import_events_{kind}_calendar_2026.pdf"
    plugin, worker, _ = await running_plugin(tmp_path, source)

    async def omit(task, generation, cancellation, progress):
        await progress.report(type("ProgressUpdate", (), {"fraction": 0.5})())
        return json.dumps(
            {
                "version": 2,
                "requestId": generation.request_id,
                "outcome": "refused",
                "code": "no-event-found",
                "detail": "",
                "duplicatePolicy": "keep-first-label-date-time-place",
                "confirmationState": "refused",
                "events": [],
            }
        )

    worker.generate = omit
    result = await plugin.execute(request(source), CancellationController(), Progress())
    assert expected <= {event["label"]["text"] for event in result.output["events"]}
    assert (await plugin.on_health()).detail.startswith("ready")


@pytest.mark.asyncio
async def test_omni_0647_scanned_calendar_evidence_keeps_ocr_provenance(tmp_path, monkeypatch):
    """A scanned page is read by the VulkanOCR adapter (OMNI-0680), and the
    evidence says the text came from OCR."""
    import pymupdf

    from omnitensor.plugins.ocr_extraction import VulkanOcrExtractionAdapter

    source = tmp_path / "scan.pdf"
    source.write_bytes(b"synthetic scanned PDF")

    class Page:
        def get_text(self, *args):
            return ""

    class Document:
        page_count = 1

        def __getitem__(self, index):
            return Page()

        def close(self):
            pass

    monkeypatch.setattr(pymupdf, "open", lambda path: Document())
    reader = VulkanOcrExtractionAdapter(tmp_path / "det", tmp_path / "rec", tmp_path / "keys")
    monkeypatch.setattr(reader, "_read_rendered_page", lambda page: "Março 2026\n8\nCommunity Fair")
    plugin, worker, _ = await running_plugin(tmp_path, source, adapters={".pdf": reader})

    async def omit(task, generation, cancellation, progress):
        return json.dumps(
            {
                "version": 2,
                "requestId": generation.request_id,
                "outcome": "refused",
                "code": "no-event-found",
                "detail": "",
                "duplicatePolicy": "keep-first-label-date-time-place",
                "confirmationState": "refused",
                "events": [],
            }
        )

    worker.generate = omit
    result = await plugin.execute(request(source), CancellationController(), Progress())
    assert result.output["events"][0]["evidence"][0]["readAs"] == "ocr"
