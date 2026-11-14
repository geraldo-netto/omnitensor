# Event importer migration validation

ie-arch-50 / OMNI-0647 merges the lostutils calendar parser into the production workload and moves its maintained format regressions and two PDF fixtures here. Model/cache/backend implementation tests retire with the standalone runtime; OmniTensor's existing provider, privacy, schema, and confirmation tests cover their current owners. Unsupported recurrence features are explicitly refused as documented in [event extraction](event-extraction.md).

The scoped suite passed 228 tests on Python 3.12 with icalendar 7.3.0 and PyMuPDF 1.28.2. Every changed module exceeds 80% statement coverage: calendar_layout 97%, event_native 100%, icalendar_input 100%, event_workload 86%, event_cli 99%, event_submission 100%, events 91%, extraction 99%, and fragments 96%. Tests include real local socket submission, PDF parsing, mocked model omissions and OCR, cancellation, malformed ICS, recurrence export, split-page provenance, and Hypothesis calendar/date/state-transition checks. No live GPU model acceptance run was performed for this parser/client change.

Behavioral regressions were demonstrated failing before their fixes: calendar/ICS candidates omitted by generation, unsupported repeated/invalid dates, recurrence loss, unnecessary ICS generation, the former 1 MiB result-read ceiling (OMNI-0648), and lost OCR provenance (OMNI-0649). Their tests remain in the normal suite. The existing result contract already resolves the ceiling/provenance contradictions, so those ledger rows were removed with the fixes.

Scoped mutmut checks covered 27 callables and 890 mutants: 802 killed, one detected by timeout, and 87 survivors. Every selected callable meets the repository's 80% mutation gate; the exact counts and selectors are in `quality/event-import-mutations.json`. Declarative dataclass fields and uninstrumented dataclass methods retain behavioral/property coverage. The test configuration is `quality/event-import-mutmut.toml`; the broad maintainer campaign and its saved state were untouched.

To reproduce in a fresh temporary copy from the repository root:

```python
import json
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

root = Path.cwd()
work = Path(tempfile.mkdtemp(prefix="event-import-mutmut-"))
config = tomllib.loads((root / "quality/event-import-mutmut.toml").read_text())
for name in ("src", "schemas", "generation-models", "plugin-manifests", "tests/fixtures"):
    shutil.copytree(root / name, work / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
for name in config["tool"]["mutmut"]["pytest_add_cli_args_test_selection"] + [
    "tests/test_socket_transport.py"
]:
    shutil.copy2(root / name, work / name)
shutil.copy2(root / "quality/event-import-mutmut.toml", work / "pyproject.toml")
selectors = json.loads((root / "quality/event-import-mutations.json").read_text())["callables"]
engine = [str(root / ".venv/bin/python"), "-m", "omnitensor.mutation_engine"]
subprocess.run(engine + ["run", *[name + "__mutmut_*" for name in selectors]], cwd=work, check=True)
report = subprocess.check_output(engine + ["results", "--all", "true"], cwd=work, text=True)
from omnitensor.mutation_quality import mutation_failures

assert not mutation_failures(report, tuple(selectors), 80)
print(work)
```
