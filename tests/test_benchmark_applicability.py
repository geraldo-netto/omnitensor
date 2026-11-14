"""OMNI-0656: an archived report says which contract its answers kept.

Archived benchmark reports are preserved exactly as written, and nothing said
whether the answers they scored satisfied the answer contract they were
generated under. Most 2026-08-17 reports scored answers citing `case:` where
the schema required `private:`, so their accuracy columns supported quality
claims they could not. `benchmarks/results/applicability.json` is the derived
label for every archived run, and these tests keep it whole and true.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from omnitensor.benchmark import applicability
from omnitensor.registry import load_schema

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
RECORD = RESULTS / applicability.RECORD_NAME


def record() -> dict:
    return json.loads(RECORD.read_text(encoding="utf-8"))


def archived_runs():
    for entry in record()["reports"]:
        report = json.loads((RESULTS / entry["report"]).read_text(encoding="utf-8"))
        yield entry, report["runs"], entry["runs"]


def test_every_archived_report_is_labelled_once():
    labelled = sorted(entry["report"] for entry in record()["reports"])
    archived = sorted(
        str(path.relative_to(RESULTS)) for path in applicability.report_paths(RESULTS)
    )

    assert labelled == archived


def test_every_run_of_every_report_is_labelled_in_order():
    for entry, runs, labels in archived_runs():
        assert [(run["workload"], run.get("modelId", "")) for run in runs] == [
            (label["workload"], label["modelId"]) for label in labels
        ], entry["report"]


def test_labels_agree_with_todays_contract_and_their_own_counts():
    for entry, runs, labels in archived_runs():
        for run, label in zip(runs, labels, strict=True):
            schema = load_schema(applicability.ANSWER_SCHEMAS[run["workload"]])
            invalid_now, _first = applicability.violations(run, schema)
            assert label["invalidNow"] == invalid_now, entry["report"]
            assert label["documents"] == applicability.documents(run), entry["report"]
            assert label["label"] == applicability.label_for(
                label["documents"], label["invalidAtRuntime"], label["invalidNow"]
            ), entry["report"]


def test_the_reported_case_citation_is_not_a_current_quality_claim():
    """The example the finding named: `case:bench-ask-who-signed:1` marked
    correct although the answer contract requires `private:`."""
    entry = next(item for item in record()["reports"] if item["report"].startswith("qualif"))
    ask = next(run for run in entry["runs"] if run["workload"] == "ask-selected-files")

    assert ask["label"] == applicability.INVALID
    assert ask["invalidAtRuntime"] == ask["documents"] == 10


def test_only_current_runs_back_the_gpu_layer_claims():
    for name in ("gpu-layers-20/benchmark.json", "gpu-layers-all/benchmark.json"):
        entry = next(item for item in record()["reports"] if item["report"] == name)
        assert {run["label"] for run in entry["runs"]} == {applicability.CURRENT}


def _git(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(ROOT), *arguments], capture_output=True, text=True, check=False
    )


def test_runtime_contracts_match_history_where_history_is_present():
    """Re-derived from git when the archiving commits are reachable; a shallow
    checkout cannot see them and says so rather than passing quietly."""
    entries = record()["reports"]
    if any(_git("cat-file", "-e", f"{e['archivedIn']}^{{commit}}").returncode for e in entries):
        pytest.skip("archiving commits are not in this checkout's history")
    history = applicability.GitHistory(ROOT)
    for entry, runs, labels in archived_runs():
        assert (
            history.archived_in(Path("benchmarks/results") / entry["report"]) == entry["archivedIn"]
        )
        for run, label in zip(runs, labels, strict=True):
            then = history.schema_at(entry["archivedIn"], label["answerSchema"])
            assert hashlib.sha256(then).hexdigest() == label["runtimeSchemaSha256"]
            invalid, _first = applicability.violations(run, json.loads(then))
            assert invalid == label["invalidAtRuntime"], entry["report"]


@pytest.mark.parametrize(
    ("documents", "then", "now", "label"),
    [
        (3, 0, 0, applicability.CURRENT),
        (3, 0, 3, applicability.SUPERSEDED),
        (3, 1, 0, applicability.INVALID),
        (3, 2, 2, applicability.INVALID),
        (0, 0, 0, applicability.EMPTY),
    ],
)
def test_a_label_follows_from_the_documents_and_two_contract_checks(documents, then, now, label):
    assert applicability.label_for(documents, then, now) == label


def test_a_run_that_returned_no_documents_backs_no_claim():
    """The DictaLM Hebrew run errored on every case: it measured nothing."""
    entry = next(item for item in record()["reports"] if item["report"] == "hebrew/benchmark.json")
    dictalm = next(run for run in entry["runs"] if run["modelId"].startswith("dictalm"))

    assert (dictalm["documents"], dictalm["label"]) == (0, applicability.EMPTY)


def test_violations_skip_failed_generations_and_name_the_first_breach():
    schema = {"type": "object", "required": ["answer"]}
    run = {
        "outcomes": [
            {"caseId": "ok", "document": {"answer": "yes"}},
            {"caseId": "failed", "document": None},
            {"caseId": "broken", "document": {"other": 1}},
            {"caseId": "worse", "document": {}},
        ]
    }

    count, first = applicability.violations(run, schema)

    assert count == 2
    assert first.startswith("broken: ")
    assert applicability.documents(run) == 3


def test_assess_run_reports_a_breach_of_either_contract():
    loose = {"type": "object"}
    strict = {"type": "object", "required": ["answer"]}
    run = {"workload": "ask-selected-files", "outcomes": [{"caseId": "c", "document": {}}]}

    superseded = applicability.assess_run(run, runtime_schema=loose, current_schema=strict)

    assert superseded["label"] == applicability.SUPERSEDED
    assert superseded["firstViolation"].startswith("c: ")
    assert superseded["modelId"] == ""


def test_the_answer_schemas_are_the_ones_the_tasks_run():
    vulkan = pytest.importorskip("omnitensor_vulkan_runtime")
    tasks = vulkan.workload_tasks()

    assert set(tasks) == set(applicability.ANSWER_SCHEMAS)
    for workload, factory in tasks.items():
        assert factory().output_schema == load_schema(applicability.ANSWER_SCHEMAS[workload])


def test_the_audit_regenerates_the_committed_record(tmp_path, capsys):
    """The record is derived, so deriving it again changes nothing."""
    entries = record()["reports"]
    if any(_git("cat-file", "-e", f"{e['archivedIn']}^{{commit}}").returncode for e in entries):
        pytest.skip("archiving commits are not in this checkout's history")

    assert applicability.main(["--root", str(ROOT)]) == 0

    assert json.loads(capsys.readouterr().out) == record()


def test_writing_the_record_targets_the_results_directory(tmp_path):
    class History:
        def archived_in(self, _relative):
            return "c0ffee"

        def schema_at(self, _commit, _name):
            return b'{"type": "object"}'

    results = tmp_path / "benchmarks" / "results" / "run"
    results.mkdir(parents=True)
    (tmp_path / "schemas").mkdir()
    (tmp_path / "schemas" / "selected-text-answer.schema.json").write_text('{"type": "object"}')
    (results / "benchmark.json").write_text(
        json.dumps({"runs": [{"workload": "selected-text-tools", "outcomes": []}]})
    )

    audited = applicability.audit(tmp_path, History())

    assert audited["reports"] == [
        {
            "report": "run/benchmark.json",
            "archivedIn": "c0ffee",
            "runs": [
                {
                    "workload": "selected-text-tools",
                    "modelId": "",
                    "documents": 0,
                    "invalidAtRuntime": 0,
                    "invalidNow": 0,
                    "firstViolation": "",
                    "label": applicability.EMPTY,
                    "answerSchema": "selected-text-answer.schema.json",
                    "runtimeSchemaSha256": hashlib.sha256(b'{"type": "object"}').hexdigest(),
                }
            ],
        }
    ]


def test_write_replaces_the_committed_record_under_root(tmp_path, monkeypatch):
    (tmp_path / "benchmarks" / "results").mkdir(parents=True)
    monkeypatch.setattr(applicability, "audit", lambda root: {"version": 1, "root": str(root)})

    assert applicability.main(["--root", str(tmp_path), "--write"]) == 0

    written = tmp_path / "benchmarks" / "results" / applicability.RECORD_NAME
    assert json.loads(written.read_text()) == {"version": 1, "root": str(tmp_path)}


@given(
    documents=st.integers(min_value=0, max_value=50),
    then=st.integers(min_value=0, max_value=50),
    now=st.integers(min_value=0, max_value=50),
)
def test_only_documents_valid_under_both_contracts_are_current(documents, then, now):
    label = applicability.label_for(documents, then, now)

    assert label in applicability.LABELS
    assert (label == applicability.CURRENT) is (documents > 0 and then == 0 and now == 0)
    assert (label == applicability.EMPTY) is (documents == 0)
