"""Which archived benchmark reports may still support a quality claim (OMNI-0656).

A report scores the documents a model returned against the rules of its day.
The harness never checked a returned document against the answer contract the
task was generated under, so a report can count answers that broke it: the
2026-08-17 runs cite `case:` references where every answer schema required
`private:` (the fixture defect OMNI-0655 fixed), and their organizer answers
name files where the schema wanted `selected-file-N`. Such a report is a true
record of what happened, and no evidence of quality.

Reports are preserved as they were written. Their applicability is a separate,
derived record, `benchmarks/results/applicability.json`, with one label per run:

- ``current``: every document satisfies the contract it was generated under and
  today's contract; the scores may support a current claim.
- ``superseded-contract``: every document satisfied its run-time contract, which
  is no longer the one in force; history of that contract, not of today's.
- ``contract-invalid``: at least one document broke its own run-time contract;
  unsuitable for any quality claim.
- ``no-documents``: no case returned a document at all; the run measured
  nothing, so it supports no quality claim either.

Regenerate after archiving a run::

    .venv/bin/python -m omnitensor.benchmark.applicability --write
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from jsonschema import Draft202012Validator

# The answer contract each workload's generation task carries as its output
# schema. Pinned by a test against the tasks the provider actually runs.
ANSWER_SCHEMAS: dict[str, str] = {
    "ask-selected-files": "document-question-answer.schema.json",
    "event-extraction": "event-extraction-result.schema.json",
    "file-organizer": "file-organizer-answer.schema.json",
    "selected-text-tools": "selected-text-answer.schema.json",
}
CURRENT = "current"
SUPERSEDED = "superseded-contract"
INVALID = "contract-invalid"
EMPTY = "no-documents"
LABELS = (CURRENT, SUPERSEDED, INVALID, EMPTY)
REPORT_NAME = "benchmark.json"
RECORD_NAME = "applicability.json"
RECORD_VERSION = 1


def label_for(documents: int, invalid_at_runtime: int, invalid_now: int) -> str:
    """What a run may support, from its document count and two contract checks."""
    if not documents:
        return EMPTY
    if invalid_at_runtime:
        return INVALID
    return SUPERSEDED if invalid_now else CURRENT


def violations(run: Mapping, schema: Mapping) -> tuple[int, str]:
    """How many of a run's documents break `schema`, and the first breach.

    An outcome without a document is a failed generation, already scored as
    one; it has nothing to hold against a contract.
    """
    validator = Draft202012Validator(schema)
    count = 0
    first = ""
    for outcome in run.get("outcomes", ()):
        document = outcome.get("document")
        if document is None:
            continue
        error = next(iter(validator.iter_errors(document)), None)
        if error is None:
            continue
        count += 1
        first = first or f"{outcome.get('caseId')}: {error.message}"
    return count, first


def documents(run: Mapping) -> int:
    return sum(1 for outcome in run.get("outcomes", ()) if outcome.get("document") is not None)


def assess_run(
    run: Mapping,
    *,
    runtime_schema: Mapping,
    current_schema: Mapping,
) -> dict:
    invalid_then, first = violations(run, runtime_schema)
    invalid_now, first_now = violations(run, current_schema)
    count = documents(run)
    return {
        "workload": run["workload"],
        "modelId": run.get("modelId", ""),
        "documents": count,
        "invalidAtRuntime": invalid_then,
        "invalidNow": invalid_now,
        "firstViolation": first or first_now,
        "label": label_for(count, invalid_then, invalid_now),
    }


def report_paths(results: Path) -> list[Path]:
    return sorted(results.rglob(REPORT_NAME))


class GitHistory:
    """The commit that archived a report, and a schema as it stood there."""

    def __init__(
        self, root: Path, run: Callable[..., subprocess.CompletedProcess] = subprocess.run
    ):
        self._root = root
        self._run = run

    def _git(self, *arguments: str) -> str:
        completed = self._run(
            ["git", "-C", str(self._root), *arguments],
            capture_output=True,
            text=True,
            check=True,
        )
        return completed.stdout

    def archived_in(self, relative: Path) -> str:
        commit = self._git("log", "-1", "--format=%H", "--", str(relative)).strip()
        if not commit:
            raise LookupError(f"{relative} has no history")
        return commit

    def schema_at(self, commit: str, name: str) -> bytes:
        return self._git("show", f"{commit}:schemas/{name}").encode("utf-8")


def audit(root: Path, history: GitHistory | None = None) -> dict:
    """The applicability record for every archived report under `root`."""
    history = history or GitHistory(root)
    results = root / "benchmarks" / "results"
    reports = []
    for path in report_paths(results):
        relative = path.relative_to(root)
        commit = history.archived_in(relative)
        report = json.loads(path.read_text(encoding="utf-8"))
        runs = []
        for run in report.get("runs", ()):
            name = ANSWER_SCHEMAS[run["workload"]]
            then = history.schema_at(commit, name)
            now = json.loads((root / "schemas" / name).read_text(encoding="utf-8"))
            assessed = assess_run(run, runtime_schema=json.loads(then), current_schema=now)
            assessed["answerSchema"] = name
            assessed["runtimeSchemaSha256"] = hashlib.sha256(then).hexdigest()
            runs.append(assessed)
        reports.append(
            {
                "report": str(path.relative_to(results)),
                "archivedIn": commit,
                "runs": runs,
            }
        )
    return {
        "version": RECORD_VERSION,
        "note": (
            "Derived by omnitensor.benchmark.applicability; the reports themselves are "
            "preserved unchanged. Only runs labelled current may support a current quality "
            "claim."
        ),
        "reports": reports,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--write", action="store_true", help="update the committed record")
    arguments = parser.parse_args(argv)
    record = json.dumps(audit(arguments.root), indent=2, sort_keys=True) + "\n"
    if arguments.write:
        (arguments.root / "benchmarks" / "results" / RECORD_NAME).write_text(
            record, encoding="utf-8"
        )
    else:
        print(record, end="")
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())


__all__ = [
    "ANSWER_SCHEMAS",
    "CURRENT",
    "EMPTY",
    "INVALID",
    "LABELS",
    "RECORD_NAME",
    "SUPERSEDED",
    "GitHistory",
    "assess_run",
    "audit",
    "label_for",
    "main",
    "violations",
]
