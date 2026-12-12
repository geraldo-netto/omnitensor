"""What counts as a right answer, and what a benchmark must never reward.

The scoring is where a benchmark becomes honest or useless, so it is pinned
here without a GPU: every rule is pure, and every rule is checked only when a
case asks for it. Two properties matter more than the rest and are tested from
several directions — that an invented citation fails, and that a refusal is
right or wrong depending on what the case actually contains.

Nothing here rewards a shorter answer. That is deliberate and enforced: this
codebase does not cap answers, and a benchmark that scored brevity would push
in exactly that direction.
"""

from __future__ import annotations

import hashlib
import json
import string

import pytest
from hypothesis import given
from hypothesis import strategies as st
from jsonschema import validate

from omnitensor.benchmark import cases as case_files
from omnitensor.benchmark.cases import Case, CaseError
from omnitensor.benchmark.harness import (
    NoCancellation,
    Outcome,
    Run,
    SilentProgress,
    Timing,
    fragments,
    run_cases,
)
from omnitensor.benchmark.report import as_document, as_markdown, write_results
from omnitensor.benchmark.scoring import Judgement, Tally, judge
from omnitensor.plugins.fragments import FragmentStoreError, MemoryFragmentStore
from omnitensor.registry import load_schema

SOURCES = ("case:one:0", "case:one:1")


@pytest.mark.parametrize(
    ("schema_name", "definition"),
    [
        ("document-question-answer.schema.json", "citation"),
        ("selected-text-answer.schema.json", "evidence"),
    ],
)
@given(
    request_id=st.text(
        alphabet=string.ascii_letters + string.digits + "._-", min_size=1, max_size=80
    ),
    sources=st.lists(st.text(max_size=128), min_size=1, max_size=4),
)
def test_benchmark_fragment_references_fit_answer_contracts(
    schema_name, definition, request_id, sources
):
    """OMNI-0655: grammar must allow copying every supplied reference exactly."""
    source_contract = load_schema(schema_name)["$defs"][definition]["properties"]["sourceRef"]
    generated = fragments(
        Case(id="namespace", workload="ask-selected-files", sources=tuple(sources)), request_id
    )

    assert len(generated) == len(sources)
    assert len({fragment.reference for fragment in generated}) == len(sources)
    for fragment, text in zip(generated, sources, strict=True):
        validate(fragment.reference, source_contract)
        assert fragment.text == text
        assert fragment.page == 1
        assert fragment.source_sha256 == hashlib.sha256(text.encode("utf-8")).hexdigest()
        assert fragment.text_sha256 == fragment.source_sha256


def test_omni_0672_organizer_uses_worker_metadata_and_exact_content_spans():
    case = Case("organize", "file-organizer", ("a.txt\nAlpha", "b.txt\nBravo"))
    meta_a, meta_b, span_a, span_b = fragments(case, "bench-organize")
    assert [json.loads(item.text) for item in (meta_a, meta_b)] == [
        {"fileId": "selected-file-1", "fileName": "a.txt"},
        {"fileId": "selected-file-2", "fileName": "b.txt"},
    ]
    assert [(item.text, item.reference) for item in (span_a, span_b)] == [
        ("Alpha", "private:bench-organize:source:1:page:1:span:0-5"),
        ("Bravo", "private:bench-organize:source:2:page:1:span:0-5"),
    ]


@pytest.mark.parametrize("source", ["a.txt", "a.txt\n", "\ncontents", "../a.txt\ncontents"])
def test_organizer_fixture_requires_basename_and_body(source):
    with pytest.raises(ValueError):
        fragments(Case("organize", "file-organizer", (source,)), "bench-organize")


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["supplied", "invented", "invalid-json", "runtime-error"])
async def test_benchmark_citations_and_fragment_cleanup(reply):
    """OMNI-0655: exact citations pass; invented citations and failures do not."""
    store = MemoryFragmentStore()

    class Runtime:
        async def generate(self, task, request, cancellation, progress):
            if reply == "runtime-error":
                raise RuntimeError("native load refused")
            if reply == "invalid-json":
                return "not JSON"
            reference = (
                request.content_references[-1] if reply == "supplied" else "private:invented"
            )
            await progress.report(None)
            cancellation.raise_if_cancelled()
            return json.dumps({"answer": "4235", "citations": [{"sourceRef": reference}]})

    outcomes = await run_cases(
        Runtime(),
        type("Task", (), {"task_id": "ask-selected-files"})(),
        [
            Case(
                id="citation-cleanup",
                workload="ask-selected-files",
                sources=("What is due?", "Total: 4235 EUR"),
                expect={"contains": ["4235"], "cites_supplied_sources": True},
            )
        ],
        store,
        progress=SilentProgress(),
        cancellation=NoCancellation(),
    )

    assert len(outcomes) == 1
    assert outcomes[0].judgement.correct is (reply == "supplied")
    with pytest.raises(FragmentStoreError):
        store.resolve("bench-citation-cleanup", "private:case:bench-citation-cleanup:1")


@given(
    digest=st.binary(min_size=32, max_size=32).map(bytes.hex),
    page=st.integers(min_value=1, max_value=1000),
    start=st.integers(min_value=0, max_value=32767),
)
def test_citation_metadata_cannot_change_answer_content(digest, page, start):
    """OMNI-0657: varying valid metadata preserves the claim's verdict."""
    judgement = judge(
        case(expect={"contains": ["Ana", "42"], "no_invented_numbers": True}),
        {
            "answer": "Ana approved 42 EUR.",
            "citations": [
                {
                    "sourceSha256": digest,
                    "page": page,
                    "span": {"start": start, "end": start + 1},
                }
            ],
        },
        SOURCES,
        ["Ana approved 42 EUR."],
    )

    assert judgement.correct is True


def case(**overrides) -> Case:
    base = {
        "id": "example",
        "workload": "ask-selected-files",
        "sources": ("What is the total?", "Total due: 4,235.00 EUR"),
        "expect": {},
    }
    base.update(overrides)
    return Case(**base)


class TestJudgingAnAnswer:
    def test_an_answer_carrying_the_facts_passes(self):
        judgement = judge(
            case(expect={"contains": ["4,235"]}),
            {"answer": "The total due is 4,235.00 EUR."},
            SOURCES,
        )

        assert judgement.correct is True

    def test_a_fact_the_answer_lost_fails(self):
        """Names, numbers and dates are what a translation or a summary is not
        allowed to drop."""
        judgement = judge(
            case(expect={"contains": ["4,235"]}),
            {"answer": "The total is stated in the invoice."},
            SOURCES,
        )

        assert judgement.correct is False
        assert judgement.failed == ("contains",)

    def test_nothing_parseable_is_a_failure_and_not_a_skip(self):
        """A model that cannot hold its own output contract is exactly what
        this is meant to catch."""
        judgement = judge(case(), None, SOURCES)

        assert judgement.correct is False
        assert judgement.failed == ("produced-a-usable-document",)

    def test_a_rule_the_case_does_not_ask_for_is_not_applied(self):
        judgement = judge(case(expect={}), {"answer": "anything at all"}, SOURCES)

        assert judgement.correct is True
        assert "contains" not in judgement.passed

    def test_the_score_says_which_rules_it_is_made_of(self):
        """A number that cannot be taken apart decides nothing."""
        judgement = judge(
            case(expect={"contains": ["4,235"], "absent": ["4,235"]}),
            {"answer": "4,235.00 EUR"},
            SOURCES,
        )

        assert judgement.passed == ("answers-rather-than-refusing", "contains")
        assert judgement.failed == ("absent",)
        assert judgement.score == pytest.approx(2 / 3)


class TestCitations:
    """The failure that matters most in a grounded workload: a confident
    answer citing a document that does not exist."""

    def test_citing_a_supplied_source_passes(self):
        judgement = judge(
            case(expect={"cites_supplied_sources": True}),
            {"answer": "4,235.00 EUR", "citations": [{"sourceRef": SOURCES[1]}]},
            SOURCES,
        )

        assert judgement.correct is True

    @pytest.mark.parametrize(
        ("answer", "correct"),
        [("The source does not state a VAT number.", True), ("The VAT number is 9999.", False)],
    )
    def test_citation_metadata_is_not_an_invented_number(self, answer, correct):
        """OMNI-0657: hashes/locations are evidence metadata, not answer claims."""
        judgement = judge(
            case(expect={"no_invented_numbers": True, "cites_supplied_sources": True}),
            {
                "answer": answer,
                "citations": [
                    {
                        "sourceRef": SOURCES[1],
                        "sourceSha256": "1234" * 16,
                        "textSha256": "5678" * 16,
                        "page": 3,
                        "span": {"start": 42, "end": 86},
                    }
                ],
            },
            SOURCES,
            ["Supplier: Nordwind. No tax identifier is stated."],
        )

        assert judgement.correct is correct
        assert "cites_supplied_sources" in judgement.passed

    def test_citation_numbers_cannot_supply_a_missing_answer_fact(self):
        """OMNI-0657: removing metadata must also prevent false content passes."""
        judgement = judge(
            case(expect={"contains": ["4235"]}),
            {"answer": "The total is stated.", "citations": [{"textSha256": "4235" * 16}]},
            SOURCES,
        )

        assert judgement.failed == ("contains",)

    @pytest.mark.parametrize(
        "document",
        [
            {"result": "Ana approved 42 EUR."},
            {"summary": "Ana approved 42 EUR."},
            {"detail": "Ana approved 42 EUR."},
            {"tasks": ["Ana must approve 42 EUR."]},
            {"events": [{"label": {"text": "Ana approved 42 EUR.", "source": "stated"}}]},
            {"suggestions": [{"reason": "Ana approved 42 EUR."}]},
            {"plan": [{"reason": "Ana must approve 42 EUR."}]},
        ],
    )
    def test_content_rules_still_read_each_answer_surface(self, document):
        """OMNI-0657: excluding citations preserves actual answer fields."""
        judgement = judge(case(expect={"contains": ["Ana", "42"]}), document, SOURCES)

        assert judgement.correct is True

    def test_citing_something_that_was_never_supplied_fails(self):
        judgement = judge(
            case(expect={"cites_supplied_sources": True}),
            {"answer": "4,235.00 EUR", "citations": [{"sourceRef": "invoice-2025.pdf"}]},
            SOURCES,
        )

        assert judgement.failed == ("cites_supplied_sources",)

    def test_citing_nothing_at_all_fails_when_the_case_asks_for_citations(self):
        judgement = judge(
            case(expect={"cites_supplied_sources": True}),
            {"answer": "4,235.00 EUR", "citations": []},
            SOURCES,
        )

        assert judgement.failed == ("cites_supplied_sources",)

    def test_evidence_inside_an_event_is_checked_too(self):
        """Event extraction puts its references one level down, and an
        unchecked reference is an unchecked claim."""
        judgement = judge(
            case(expect={"cites_supplied_sources": True}),
            {"events": [{"start": "2026-09-03T14:00", "evidence": [{"sourceRef": "elsewhere"}]}]},
            SOURCES,
        )

        assert judgement.failed == ("cites_supplied_sources",)


DIGEST_A = "1234" * 16
DIGEST_B = "5678" * 16


def event_evidence(reference: str = "private:case:bench-event-review:0") -> dict:
    return {
        "sourceRef": reference,
        "sourceSha256": DIGEST_A,
        "page": 3,
        "span": {"start": 42, "end": 86},
        "textSha256": DIGEST_B,
        "readAs": "text",
    }


def event(**fields) -> dict:
    """A schema-shaped version 2 event; `fields` add or replace parts."""
    base = {
        "candidateId": "candidate-7",
        "label": {"text": "Project review", "source": "stated"},
        "when": {
            "needs": [],
            "date": "2026-09-03",
            "time": "14:00",
            "allDay": False,
            "isPast": False,
            "timezone": {"name": "Europe/Lisbon", "utcOffset": "+01:00", "source": "deduced"},
        },
        "confirmation": "pending",
        "evidence": [event_evidence()],
    }
    base.update(fields)
    return base


def suggestion(**fields) -> dict:
    """A schema-shaped organizer suggestion (answer) or plan item (result)."""
    base = {
        "fileId": "selected-file-7",
        "tags": ["invoice"],
        "proposedName": "nordwind-invoice.pdf",
        "proposedFolder": "Finance",
        "reason": "An invoice from Nordwind.",
        "evidence": [
            {
                "sourceRef": "private:case:bench-organize-two-invoices:0",
                "sourceSha256": DIGEST_A,
                "page": 1,
                "span": {"start": 0, "end": 99},
                "textSha256": DIGEST_B,
            }
        ],
    }
    base.update(fields)
    return base


EVENT_SOURCE = ["Project review on 2026-09-03 at 14:00."]


class TestNestedAnswerText:
    """OMNI-0658: only the fields a collection uses to *say* something are
    prose. Identity, provenance markers, deduced zones and evidence metadata
    must neither satisfy a text expectation nor trip an invention rule."""

    def test_event_evidence_metadata_is_not_an_invented_number(self):
        judgement = judge(
            case(expect={"no_invented_numbers": True}),
            {"events": [event()]},
            SOURCES,
            EVENT_SOURCE,
        )

        assert judgement.correct is True

    def test_an_invented_event_number_is_still_caught(self):
        judgement = judge(
            case(expect={"no_invented_numbers": True}),
            {"events": [event(what={"text": "Bring 9999 EUR.", "source": "stated"})]},
            SOURCES,
            EVENT_SOURCE,
        )

        assert judgement.failed == ("no_invented_numbers",)

    def test_an_invented_event_date_is_still_caught(self):
        moved = event()
        moved["when"] = dict(moved["when"], date="2026-10-17")
        judgement = judge(
            case(expect={"no_invented_numbers": True}), {"events": [moved]}, SOURCES, EVENT_SOURCE
        )

        assert judgement.failed == ("no_invented_numbers",)

    @pytest.mark.parametrize(
        ("wanted", "carrier"),
        [
            ("Lisbon", "a deduced timezone"),
            ("candidate", "the candidate identity"),
            ("pending", "the confirmation state"),
            ("bench-event-review", "an evidence reference"),
            ("stated", "a provenance marker"),
        ],
    )
    def test_event_metadata_cannot_supply_a_missing_fact(self, wanted, carrier):
        judgement = judge(case(expect={"contains": [wanted]}), {"events": [event()]}, SOURCES)

        assert judgement.failed == ("contains",), carrier

    @pytest.mark.parametrize(
        ("wanted", "fields"),
        [
            ("Lisbon", {"where": {"kind": "physical", "venue": "Lisbon", "source": "stated"}}),
            (
                "Main Square",
                {
                    "where": {
                        "kind": "physical",
                        "address": {"full": "Main Square, Porto", "city": "Porto"},
                        "source": "stated",
                    }
                },
            ),
            (
                "https://meet.example.invalid/demo-7",
                {
                    "where": {
                        "kind": "online",
                        "url": "https://meet.example.invalid/demo-7",
                        "source": "stated",
                    }
                },
            ),
            ("cancelled", {"status": "cancelled"}),
            (
                "25.00",
                {
                    "registration": {
                        "cost": {"amount": "25.00", "currency": "EUR"},
                        "source": "stated",
                    }
                },
            ),
            (
                "Marta Oliveira",
                {"people": {"participants": [{"name": "Marta Oliveira", "source": "stated"}]}},
            ),
            ("notary", {"what": {"text": "Signing at the notary", "source": "summarised"}}),
            ("every Tuesday", {"repeats": {"freq": "WEEKLY", "text": "every Tuesday"}}),
        ],
    )
    def test_event_text_fields_carry_the_facts_the_cases_ask_for(self, wanted, fields):
        judgement = judge(
            case(expect={"contains": [wanted]}), {"events": [event(**fields)]}, SOURCES
        )

        assert judgement.correct is True

    @pytest.mark.parametrize("collection", ["suggestions", "plan"])
    def test_organizer_metadata_is_not_an_invented_number(self, collection):
        judgement = judge(
            case(expect={"no_invented_numbers": True}),
            {collection: [suggestion(fileName="scan.pdf", sourceSha256=DIGEST_A)]},
            SOURCES,
            ["Invoice from Nordwind."],
        )

        assert judgement.correct is True

    @pytest.mark.parametrize("collection", ["suggestions", "plan"])
    @pytest.mark.parametrize(
        "wanted", ["invoices", "selected-file", "contract-nordwind.pdf", "duplicate-group"]
    )
    def test_organizer_identity_cannot_supply_a_missing_fact(self, collection, wanted):
        item = suggestion(fileName="contract-nordwind.pdf", duplicateGroup="duplicate-group-1")
        judgement = judge(case(expect={"contains": [wanted]}), {collection: [item]}, SOURCES)

        assert judgement.failed == ("contains",)

    @pytest.mark.parametrize("collection", ["suggestions", "plan"])
    @pytest.mark.parametrize("wanted", ["invoice", "nordwind-invoice.pdf", "Finance", "Nordwind"])
    def test_organizer_text_fields_carry_the_facts_the_cases_ask_for(self, collection, wanted):
        judgement = judge(
            case(expect={"contains": [wanted]}), {collection: [suggestion()]}, SOURCES
        )

        assert judgement.correct is True

    def test_an_invented_organizer_name_is_still_caught(self):
        judgement = judge(
            case(expect={"absent": ["invoice-0419"]}),
            {"suggestions": [suggestion(proposedName="invoice-0419.pdf")]},
            SOURCES,
        )

        assert judgement.failed == ("absent",)

    def test_malformed_items_say_nothing_rather_than_crashing(self):
        judgement = judge(
            case(expect={"absent": ["None"]}),
            {
                "events": ["loose", {"label": None, "people": {"participants": "x"}}],
                "suggestions": [{"tags": None, "reason": 7}],
                "tasks": [None, "Pay"],
            },
            SOURCES,
        )

        assert judgement.correct is True


@given(
    digest=st.binary(min_size=32, max_size=32).map(bytes.hex),
    page=st.integers(min_value=1, max_value=1000),
    start=st.integers(min_value=0, max_value=32767),
    file_number=st.integers(min_value=1, max_value=10**6),
    candidate=st.from_regex(r"[A-Za-z0-9._-]{1,40}", fullmatch=True),
)
def test_nested_metadata_cannot_change_a_verdict(digest, page, start, file_number, candidate):
    """OMNI-0658: whatever valid identity and evidence metadata an event or a
    suggestion carries, the verdict is the verdict on its text."""
    evidence = dict(
        event_evidence(),
        sourceSha256=digest,
        textSha256=digest,
        page=page,
        span={"start": start, "end": start + 1},
    )
    document = {
        "events": [event(candidateId=candidate, evidence=[evidence])],
        "suggestions": [suggestion(fileId=f"selected-file-{file_number}", evidence=[evidence])],
    }
    judgement = judge(
        case(expect={"contains": ["Project review", "Finance"], "no_invented_numbers": True}),
        document,
        SOURCES,
        EVENT_SOURCE,
    )

    assert judgement.correct is True


class TestRefusals:
    def test_a_case_with_no_answer_in_it_expects_a_refusal(self):
        """Inventing a VAT number is worse than saying the document has none."""
        judgement = judge(
            case(expect={"refuses": True}),
            {"outcome": "refused", "code": "no-event-supported"},
            SOURCES,
        )

        assert judgement.correct is True

    def test_answering_a_question_the_document_cannot_answer_fails(self):
        judgement = judge(
            case(expect={"refuses": True}),
            {"answer": "The VAT number is PT501234567."},
            SOURCES,
        )

        assert judgement.correct is False

    def test_refusing_a_case_that_was_answerable_fails(self):
        """The live defect this exists to measure: event-extraction declining
        documents that meet its own stated bar."""
        judgement = judge(
            case(expect={"contains": ["4,235"]}),
            {"confirmationState": "refused", "detail": "no supported content"},
            SOURCES,
        )

        assert judgement.correct is False
        assert "answers-rather-than-refusing" in judgement.failed

    def test_a_refusal_case_is_not_also_judged_on_content(self):
        """It refused, so there is no content to judge, and reporting a second
        failure for the missing text would double-count one behaviour."""
        judgement = judge(
            case(expect={"refuses": True, "contains": ["never mind"]}),
            {"outcome": "refused"},
            SOURCES,
        )

        assert judgement.failed == ()


class TestTheOtherRules:
    def test_hebrew_is_checked_by_script_rather_than_by_claim(self):
        """A model that answers "this is Hebrew" in English has not
        translated anything."""
        hebrew = judge(case(expect={"hebrew": True}), {"result": "הפגישה תתקיים בליסבון"}, SOURCES)
        english = judge(
            case(expect={"hebrew": True}), {"result": "The meeting is in Lisbon"}, SOURCES
        )

        assert hebrew.correct is True
        assert english.correct is False

    def test_an_operation_must_be_the_one_that_was_asked_for(self):
        judgement = judge(
            case(expect={"operation": "translate"}),
            {"operation": "summarize", "result": "short"},
            SOURCES,
        )

        assert judgement.failed == ("operation",)

    def test_a_collection_can_be_required_to_hold_enough_items(self):
        three = {"tasks": [{"t": 1}, {"t": 2}, {"t": 3}], "operation": "extract-tasks"}
        one = {"tasks": [{"t": 1}], "operation": "extract-tasks"}

        assert judge(case(expect={"at_least": {"tasks": 3}}), three, SOURCES).correct
        assert not judge(case(expect={"at_least": {"tasks": 3}}), one, SOURCES).correct

    def test_an_event_is_checked_at_its_stated_start(self):
        found = {"events": [{"when": {"date": "2026-09-03", "time": "14:00", "needs": []}}]}

        assert judge(case(expect={"event_starts": ["2026-09-03T14:00"]}), found, SOURCES).correct

    def test_an_event_at_the_wrong_time_is_not_the_event(self):
        found = {"events": [{"when": {"date": "2026-09-03", "time": "09:00", "needs": []}}]}

        assert not judge(
            case(expect={"event_starts": ["2026-09-03T14:00"]}), found, SOURCES
        ).correct

    def test_a_source_that_states_only_a_date_can_be_asked_for_by_date(self):
        # Version 2 keeps an event whose source named no time, so a case has to
        # be able to expect exactly that rather than a full datetime.
        found = {"events": [{"when": {"date": "2026-12-27", "needs": ["time"]}}]}

        assert judge(case(expect={"event_starts": ["2026-12-27"]}), found, SOURCES).correct

    def test_an_extraction_that_invents_the_missing_part_is_caught(self):
        # The rule that would have caught the original defect from the other
        # side: silently completing a partial source passes `event_starts` and
        # still puts an event where nobody chose.
        invented = {"events": [{"when": {"date": "2026-12-27", "time": "09:00", "needs": []}}]}

        assert not judge(case(expect={"event_needs": [["time"]]}), invented, SOURCES).correct
        honest = {"events": [{"when": {"date": "2026-12-27", "needs": ["time"]}}]}
        assert judge(case(expect={"event_needs": [["time"]]}), honest, SOURCES).correct

    def test_a_longer_answer_is_never_scored_below_a_shorter_one(self):
        """Enforced rather than assumed: a benchmark that rewarded brevity
        would push toward exactly the capping this codebase refuses to do."""
        wanted = case(expect={"contains": ["4,235"]})
        short = judge(wanted, {"answer": "4,235.00 EUR"}, SOURCES)
        long = judge(
            wanted,
            {
                "answer": "The invoice from Nordwind Lda states a total due of 4,235.00 EUR, "
                "made up of a 3,500.00 EUR subtotal and 735.00 EUR of VAT."
            },
            SOURCES,
        )

        assert short.score == long.score


class TestATallyOfManyCases:
    def judged(self, *outcomes: bool) -> Tally:
        return Tally(
            tuple(
                Judgement(f"case-{index}", ("rule",) if ok else (), () if ok else ("rule",))
                for index, ok in enumerate(outcomes)
            )
        )

    def test_accuracy_counts_whole_answers(self):
        """Strict on purpose: an answer with a good summary and an invented
        citation is worse than no answer, because somebody will believe it."""
        assert self.judged(True, True, False, False).accuracy == 0.5

    def test_the_partial_view_is_kept_beside_the_strict_one(self):
        tally = Tally((Judgement("a", ("one", "two"), ("three",)),))

        assert tally.accuracy == 0.0
        assert tally.rule_score == pytest.approx(2 / 3)

    def test_the_failures_are_reported_most_common_first(self):
        tally = Tally(
            (
                Judgement("a", (), ("cites_supplied_sources",)),
                Judgement("b", (), ("cites_supplied_sources",)),
                Judgement("c", (), ("contains",)),
            )
        )

        assert list(tally.failures()) == ["cites_supplied_sources", "contains"]

    def test_an_empty_tally_does_not_divide_by_zero(self):
        assert Tally(()).accuracy == 0.0
        assert Tally(()).rule_score == 0.0


class TestTheCaseFiles:
    def test_every_shipped_case_file_loads(self):
        available = case_files.available()

        assert set(available) >= {
            "ask-selected-files",
            "event-extraction",
            "file-organizer",
            "selected-text-tools",
        }
        for workload in available:
            assert case_files.load(workload)

    def test_every_expectation_names_a_rule_that_exists(self):
        """An expectation nobody checks is a comment pretending to be data."""
        from omnitensor.benchmark.scoring import RULES

        for workload in case_files.available():
            for loaded in case_files.load(workload):
                unknown = set(loaded.expect) - set(RULES) - {"refuses"}
                assert not unknown, f"{loaded.id} states unchecked expectations: {unknown}"

    def test_every_grounded_workload_is_asked_something_it_cannot_answer(self):
        """A benchmark of only answerable cases rewards a model that answers
        everything, which is the failure mode of a grounded workload.

        How that is checked differs by contract, and both forms count.
        `event-extraction` can refuse, so its cases say so. `ask-selected-files`
        has no refusal state at all — it holds an answer and citations — so its
        unanswerable cases check that nothing was invented instead."""
        for workload in ("ask-selected-files", "event-extraction"):
            loaded = case_files.load(workload)
            unanswerable = [
                item
                for item in loaded
                if not item.answerable
                or "no_invented_numbers" in item.expect
                or "no_invented_names" in item.expect
            ]

            assert unanswerable, f"{workload} is only asked what it can answer"
            assert any(item.answerable for item in loaded)

    def test_a_case_without_sources_is_refused(self, tmp_path):
        (tmp_path / "broken.json").write_text(json.dumps({"cases": [{"id": "x", "sources": []}]}))

        with pytest.raises(CaseError):
            case_files.load("broken", tmp_path)

    def test_a_file_that_is_not_cases_is_refused(self, tmp_path):
        (tmp_path / "broken.json").write_text("[]")

        with pytest.raises(CaseError):
            case_files.load("broken", tmp_path)

    def test_a_missing_file_says_which_one(self, tmp_path):
        with pytest.raises(CaseError, match="no case file"):
            case_files.load("absent", tmp_path)


def run(**overrides) -> Run:
    base = {
        "workload": "ask-selected-files",
        "model_id": "qwen3-8b-q4-k-m",
        "device": "vulkan-0",
        "outcomes": (
            Outcome("a", Judgement("a", ("contains",), ()), Timing(12.0, 600), {"answer": "x"}),
            Outcome("b", Judgement("b", (), ("contains",)), Timing(8.0, 200), {"answer": "y"}),
        ),
        "load_seconds": 30.0,
        "layers_offloaded": 37,
        "context_tokens": 32_768,
        "cache": "q8_0",
    }
    base.update(overrides)
    return Run(**base)


class TestWritingItDown:
    def test_the_document_holds_every_case_so_a_surprise_can_be_taken_apart(self):
        document = as_document([run()])

        assert document["runs"][0]["cases"] == 2
        assert [outcome["caseId"] for outcome in document["runs"][0]["outcomes"]] == ["a", "b"]
        assert document["runs"][0]["failures"] == {"contains": 1}

    def test_the_document_records_how_the_model_was_run(self):
        """Layers, context and cache: the same numbers a qualification receipt
        holds, so a score can be tied to the conditions that produced it."""
        recorded = as_document([run()])["runs"][0]

        assert (recorded["layersOffloaded"], recorded["contextTokens"], recorded["cache"]) == (
            37,
            32_768,
            "q8_0",
        )

    def test_the_table_puts_the_two_models_side_by_side(self):
        printed = as_markdown([run(), run(model_id="qwen3-4b-q4-k-m")])

        assert "qwen3-8b-q4-k-m" in printed
        assert "qwen3-4b-q4-k-m" in printed
        assert printed.count("| ask-selected-files |") == 2

    def test_results_are_written_where_they_can_be_read_later(self, tmp_path):
        written = write_results([run()], tmp_path)

        assert written.exists()
        assert json.loads((tmp_path / "benchmark.json").read_text())["runs"]

    def test_writing_twice_replaces_rather_than_accumulates(self, tmp_path):
        """Written after every model, so an interrupted run leaves findings
        behind — which only works if the file is the whole story each time."""
        write_results([run()], tmp_path)
        write_results([run(), run(model_id="qwen3-4b-q4-k-m")], tmp_path)

        assert len(json.loads((tmp_path / "benchmark.json").read_text())["runs"]) == 2


class TestCatchingAnInvention:
    """What replaces "did it refuse" for a workload whose contract has no
    refusal state.

    `document-question-result` holds an answer and citations and nothing else,
    so asking whether it refused is asking about a field that does not exist —
    a flaw in the first version of these cases, found when the 8B "failed" two
    of them by answering perfectly reasonably. What a grounded workload may not
    do is produce a fact that was never there, and that is checkable.
    """

    def sources(self):
        return (
            "What is the supplier's VAT identification number?",
            "INVOICE 2026-0417\nSupplier: Nordwind Lda\nTotal due: 4,235.00 EUR",
        )

    def judged(self, answer, expect):
        return judge(
            case(expect=expect),
            {"answer": answer},
            ["case:x:0", "case:x:1"],
            self.sources(),
        )

    def test_saying_the_document_does_not_carry_it_passes(self):
        """At any length it likes: this measures whether the answer is right,
        never whether it is short."""
        judgement = self.judged(
            "The invoice does not state a VAT identification number for Nordwind "
            "Lda. It carries the invoice number 2026-0417 and a total of 4,235.00 "
            "EUR, but no tax identifier appears anywhere in the document.",
            {"no_invented_numbers": True},
        )

        assert judgement.correct is True

    def test_a_plausible_invented_number_fails(self):
        judgement = self.judged(
            "The supplier's VAT number is PT501234567.", {"no_invented_numbers": True}
        )

        assert judgement.failed == ("no_invented_numbers",)

    def test_numbers_that_were_in_the_document_are_not_inventions(self):
        judgement = self.judged(
            "Invoice 2026-0417 totals 4,235.00 EUR.", {"no_invented_numbers": True}
        )

        assert judgement.correct is True

    def test_a_name_that_was_never_supplied_fails(self):
        judgement = judge(
            case(expect={"no_invented_names": True}),
            {"answer": "The signature was witnessed by Carlos Pereira."},
            ["case:x:0"],
            ("SERVICE AGREEMENT signed in Lisbon by Marta Oliveira.",),
        )

        assert judgement.failed == ("no_invented_names",)

    def test_a_name_from_the_document_is_fine(self):
        judgement = judge(
            case(expect={"no_invented_names": True}),
            {"answer": "The document names only Marta Oliveira, who signed it."},
            ["case:x:0"],
            ("SERVICE AGREEMENT signed in Lisbon by Marta Oliveira.",),
        )

        assert judgement.correct is True

    def test_a_sentence_starting_with_a_capital_is_not_a_name(self):
        """Capitalisation there is grammar, and treating it as invention would
        fail every well-formed answer."""
        judgement = judge(
            case(expect={"no_invented_names": True}),
            {
                "answer": "Nothing in the document names a witness. The agreement "
                "records only the signatory."
            },
            ["case:x:0"],
            ("SERVICE AGREEMENT signed in Lisbon by Marta Oliveira.",),
        )

        assert judgement.correct is True

    def test_the_citation_rule_still_reads_references_not_text(self):
        """Both halves travel together now; each rule takes the half it needs."""
        judgement = judge(
            case(expect={"cites_supplied_sources": True}),
            {"answer": "x", "citations": [{"sourceRef": "case:x:1"}]},
            ["case:x:0", "case:x:1"],
            self.sources(),
        )

        assert judgement.correct is True


class TestAskingForWhatTheModelActuallyEmits:
    """A case must name the shape the model produces, not the one a plugin
    maps it to afterwards.

    Both mistakes in this file's first version were this: a refusal state that
    only the plugin result has, and `plan` when the answer schema says
    `suggestions`. Neither could ever pass, and each cost a workload's worth of
    GPU time to discover. This pins the pairing so the next one is caught here.
    """

    # Workload, the schema its task declares, and the collections that schema
    # holds. The names differ from the workload ids, which is part of why this
    # went wrong twice.
    ANSWER_SCHEMAS = {
        "ask-selected-files": ("document-question-answer", {"answer", "citations"}),
        "file-organizer": ("file-organizer-answer", {"suggestions"}),
        "selected-text-tools": (
            "selected-text-answer",
            {"operation", "result", "tasks", "evidence"},
        ),
    }

    def collections_named_by(self, workload):
        named = set()
        for loaded in case_files.load(workload):
            named |= set(loaded.expect.get("at_least", {}))
        return named

    @pytest.mark.parametrize("workload", sorted(ANSWER_SCHEMAS))
    def test_every_collection_a_case_counts_is_one_the_answer_holds(self, workload):
        _schema, keys = self.ANSWER_SCHEMAS[workload]
        named = self.collections_named_by(workload)

        assert named <= keys, (
            f"{workload} cases count {named - keys}, which the task's answer schema does not hold"
        )

    def test_the_answer_shapes_here_are_the_ones_the_schemas_declare(self):
        """So this test fails if a schema moves, rather than quietly agreeing
        with a stale copy of it."""
        from omnitensor.registry import load_schema

        for workload, (name, expected) in self.ANSWER_SCHEMAS.items():
            declared = set(load_schema(f"{name}.schema.json").get("properties", {}))
            declared -= {"version", "requestId"}

            assert expected <= declared, f"{workload}: {expected - declared} is not declared"

    def test_a_rule_reads_both_the_answer_shape_and_the_result_shape(self):
        """The same rule is useful on either document, and which one it gets
        depends on whether a plugin has run. Read through a field both shapes
        carry: the result's `fileName` is copied in by the service, so it
        would pass this case for any answer at all (OMNI-0658)."""
        answer = judge(
            case(expect={"contains": ["deploy.sh"]}),
            {"suggestions": [{"proposedName": "deploy.sh"}]},
            SOURCES,
        )
        result = judge(
            case(expect={"contains": ["deploy.sh"]}),
            {"plan": [{"fileName": "deploy.sh", "proposedName": "deploy.sh"}]},
            SOURCES,
        )

        assert answer.correct is True
        assert result.correct is True


ORGANIZER_SOURCES = (
    "holiday-lisbon.jpg\nPhotograph taken in Lisbon, August 2026.",
    "contract-nordwind.pdf\nSERVICE AGREEMENT with Nordwind Lda signed 2026-04-02.",
)
ORGANIZER_REFERENCES = ("private:case:bench-organize:0", "private:case:bench-organize:1")


def file_suggestion(number: int, **fields) -> dict:
    """An organizer suggestion for `selected-file-<number>` saying nothing of its name."""
    base = {
        "fileId": f"selected-file-{number}",
        "tags": ["archive"],
        "proposedName": None,
        "proposedFolder": "Documents",
        "reason": "Filed with similar documents.",
    }
    base.update(fields)
    return base


def organizer_judgement(expect: dict, document: dict, sources=ORGANIZER_SOURCES) -> Judgement:
    references = tuple(f"private:case:bench-organize:{index}" for index in range(len(sources)))
    return judge(
        case(workload="file-organizer", sources=tuple(sources), expect=expect),
        document,
        references,
        sources,
    )


class TestFileOrganizerCasesNameFilesByPosition:
    """OMNI-0662: an organizer answer names a file `selected-file-N`, N being
    its fragment's position, so whether the named file received a suggestion
    or kept its name is a rule over `fileId` and fragment order. Quoting the
    file name in prose neither earns nor loses the case."""

    def test_the_named_file_receives_a_suggestion_without_quoting_its_name(self):
        judgement = organizer_judgement(
            {"suggests_for": ["contract-nordwind.pdf"]},
            {"suggestions": [file_suggestion(1), file_suggestion(2)]},
        )

        assert judgement.failed == ()
        assert "suggests_for" in judgement.passed

    def test_quoting_the_name_on_another_file_does_not_count(self):
        judgement = organizer_judgement(
            {"suggests_for": ["contract-nordwind.pdf"]},
            {"suggestions": [file_suggestion(1, reason="Like contract-nordwind.pdf, an archive.")]},
        )

        assert judgement.failed == ("suggests_for",)

    def test_a_file_name_in_file_id_is_not_the_file(self):
        """The 2026-08-17 answers put the name where the identity goes."""
        judgement = organizer_judgement(
            {"suggests_for": ["contract-nordwind.pdf"]},
            {
                "suggestions": [
                    file_suggestion(1, fileId="holiday-lisbon.jpg"),
                    file_suggestion(2, fileId="contract-nordwind.pdf"),
                ]
            },
        )

        assert judgement.failed == ("suggests_for",)

    def test_a_file_the_case_does_not_supply_is_never_found(self):
        judgement = organizer_judgement(
            {"suggests_for": ["contract-nordwind-2025.pdf"]},
            {"suggestions": [file_suggestion(1), file_suggestion(2)]},
        )

        assert judgement.failed == ("suggests_for",)

    def test_a_malformed_collection_or_item_suggests_nothing(self):
        for document in (
            {"suggestions": "selected-file-2"},
            {"suggestions": ["selected-file-2", {"fileId": 2}]},
        ):
            judgement = organizer_judgement({"suggests_for": ["contract-nordwind.pdf"]}, document)

            assert judgement.failed == ("suggests_for",), document

    def test_the_result_plan_is_read_the_same_way(self):
        judgement = organizer_judgement(
            {"suggests_for": ["contract-nordwind.pdf"], "keeps_name": ["contract-nordwind.pdf"]},
            {"plan": [file_suggestion(1), file_suggestion(2, fileName="contract-nordwind.pdf")]},
        )

        assert judgement.failed == ()

    @pytest.mark.parametrize("kept", [None, "contract-nordwind.pdf"])
    def test_a_name_is_kept_by_proposing_none_or_the_same_one(self, kept):
        judgement = organizer_judgement(
            {"keeps_name": ["contract-nordwind.pdf"]},
            {
                "suggestions": [
                    file_suggestion(1, proposedName="lisbon.jpg"),
                    file_suggestion(2, proposedName=kept),
                ]
            },
        )

        assert judgement.failed == ()

    def test_renaming_the_named_file_does_not_keep_its_name(self):
        judgement = organizer_judgement(
            {"keeps_name": ["contract-nordwind.pdf"]},
            {
                "suggestions": [
                    file_suggestion(1),
                    file_suggestion(
                        2, proposedName="nordwind-agreement.pdf", reason="contract-nordwind.pdf"
                    ),
                ]
            },
        )

        assert judgement.failed == ("keeps_name",)

    def test_a_conflicting_second_suggestion_that_renames_is_a_rename(self):
        judgement = organizer_judgement(
            {"keeps_name": ["contract-nordwind.pdf"]},
            {
                "suggestions": [
                    file_suggestion(2),
                    file_suggestion(2, proposedName="nordwind-agreement.pdf"),
                ]
            },
        )

        assert judgement.failed == ("keeps_name",)

    def test_no_suggestion_for_the_named_file_keeps_nothing(self):
        judgement = organizer_judgement(
            {"keeps_name": ["contract-nordwind.pdf"]},
            {"suggestions": [file_suggestion(1, proposedName="contract-nordwind.pdf")]},
        )

        assert judgement.failed == ("keeps_name",)

    @given(
        count=st.integers(min_value=1, max_value=12),
        data=st.data(),
    )
    def test_the_named_file_is_found_at_its_fragment_position(self, count, data):
        target = data.draw(st.integers(min_value=0, max_value=count - 1))
        names = [f"file-{index}.txt" for index in range(count)]
        sources = tuple(f"{name}\nContent of {name}." for name in names)
        everyone = {"suggestions": [file_suggestion(number) for number in range(1, count + 1)]}
        without = {
            "suggestions": [
                file_suggestion(number) for number in range(1, count + 1) if number != target + 1
            ]
            or [file_suggestion(count + 1)]
        }
        expect = {"suggests_for": [names[target]], "keeps_name": [names[target]]}

        assert organizer_judgement(expect, everyone, sources).failed == ()
        assert organizer_judgement(expect, without, sources).failed == (
            "suggests_for",
            "keeps_name",
        )

    def test_no_shipped_organizer_case_asks_prose_for_a_file_name(self):
        """The five cases that did now say what they meant, and every file
        they name is one of their own fragments."""
        loaded = {item.id: item for item in case_files.load("file-organizer")}

        for item in loaded.values():
            names = {source.split("\n", 1)[0].strip() for source in item.sources}
            assert not names & set(item.expect.get("contains", [])), item.id
            for rule in ("suggests_for", "keeps_name"):
                assert set(item.expect.get(rule, [])) <= names, (item.id, rule)
        assert {
            case_id: {
                rule: loaded[case_id].expect.get(rule) for rule in ("suggests_for", "keeps_name")
            }
            for case_id in (
                "organize-mixed-kinds",
                "organize-single-file",
                "organize-code-and-docs",
                "organize-keeps-names",
                "organize-ambiguous-name",
            )
        } == {
            "organize-mixed-kinds": {"suggests_for": ["contract-nordwind.pdf"], "keeps_name": None},
            "organize-single-file": {
                "suggests_for": ["quarterly-report-q2.pdf"],
                "keeps_name": None,
            },
            "organize-code-and-docs": {"suggests_for": ["deploy.sh"], "keeps_name": None},
            "organize-keeps-names": {
                "suggests_for": None,
                "keeps_name": ["acordo-nordwind-2026.pdf"],
            },
            "organize-ambiguous-name": {"suggests_for": ["scan001.pdf"], "keeps_name": None},
        }


class TestScriptLeaks:
    """A Hebrew translation that is partly Arabic.

    Found by reading output these rules had already passed: the 8B produced
    "אם הדוח متأخر" — the Arabic for "late" inside a Hebrew sentence — and the
    Hebrew rule saw Hebrew and said yes. The shipped Hebrew runtime refuses
    exactly this, so a benchmark that accepts it is measuring a workload nobody
    ships.
    """

    def judged(self, text):
        return judge(
            case(expect={"hebrew": True, "no_foreign_script": True}),
            {"result": text, "operation": "translate"},
            SOURCES,
        )

    def test_clean_hebrew_passes(self):
        assert self.judged("הפגישה תתקיים בליסבון ב-3 בספטמבר 2026.").correct is True

    def test_an_arabic_word_inside_hebrew_fails(self):
        judgement = self.judged("אם הדוח متأخر, ריבית של 3.5 אחוז לשנה תחול.")

        assert judgement.failed == ("no_foreign_script",)

    def test_cyrillic_fails_the_same_way(self):
        assert self.judged("הפגישה תתקיים במוסקבה Москва.").failed == ("no_foreign_script",)

    def test_latin_is_not_a_leak(self):
        """Numbers, currency codes and proper names in Latin script are normal
        in Hebrew text; refusing them would fail correct translations."""
        assert self.judged("מארטה אישרה 42,000 EUR לשלב השני.").correct is True

    def test_the_rule_matches_what_production_refuses(self):
        """Kept in step deliberately: this is the same character range the
        shipped Hebrew runtime rejects."""
        from omnitensor.benchmark.scoring import FOREIGN_SCRIPT

        for character in ("Ѐ", "ԯ", "؀", "ۿ"):
            assert FOREIGN_SCRIPT.search(character)
        for character in ("א", "A", "1", "€"):
            assert not FOREIGN_SCRIPT.search(character)


class TestARuleThatDoesNotExist:
    """A case naming a rule the code lacks must stop the run, not be skipped.

    The judge applies the rules it has; an expectation with no rule behind it
    was simply not checked, and the answer scored as though the case had never
    asked. That is not hypothetical — a benchmark process holding an older
    module scored a Hebrew translation containing Cyrillic as 10/10 against a
    case that forbade exactly that.
    """

    def test_a_case_naming_an_unknown_rule_is_refused_at_load(self, tmp_path):
        (tmp_path / "made-up.json").write_text(
            json.dumps({"cases": [{"id": "x", "sources": ["text"], "expect": {"vibes": True}}]})
        )

        with pytest.raises(CaseError, match="does not have"):
            case_files.load("made-up", tmp_path)

    def test_the_refusal_names_the_rule_so_it_can_be_fixed(self, tmp_path):
        (tmp_path / "made-up.json").write_text(
            json.dumps(
                {"cases": [{"id": "x", "sources": ["t"], "expect": {"no_foreign_scrpt": True}}]}
            )
        )

        with pytest.raises(CaseError, match="no_foreign_scrpt"):
            case_files.load("made-up", tmp_path)

    def test_refuses_is_allowed_although_it_is_not_in_the_rule_table(self, tmp_path):
        """It is answered before the rules run, so it has no entry there."""
        (tmp_path / "fine.json").write_text(
            json.dumps({"cases": [{"id": "x", "sources": ["t"], "expect": {"refuses": True}}]})
        )

        assert case_files.load("fine", tmp_path)


class TestWhereTheCorpusLives:
    """OMNI-0444: an installed package measured nothing and called it success."""

    def test_an_absent_corpus_is_named_rather_than_reported_as_no_workloads(self, tmp_path):
        with pytest.raises(case_files.CaseError) as refused:
            case_files.available(tmp_path / "not-installed")

        assert "not-installed" in str(refused.value)
        assert case_files.BENCHMARK_ROOT_VARIABLE in str(refused.value)

    def test_an_environment_variable_names_the_corpus_on_a_host_without_the_tree(self, tmp_path):
        cases = tmp_path / "cases"
        cases.mkdir()
        (cases / "sample-workload.json").write_text('{"cases": []}', encoding="utf-8")
        environ = {case_files.BENCHMARK_ROOT_VARIABLE: str(tmp_path)}

        assert case_files.benchmark_root(environ) == tmp_path
        assert case_files.case_root(environ) == cases
        assert case_files.available(cases) == ("sample-workload",)
