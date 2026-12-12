# Event extraction workload

`event-extraction` turns files selected by the user into evidence-backed event
candidates. It is a manual, private workflow: OmniTensor never watches or scans
a directory for it, and no source text, path, native token, or event result is
put in the public runtime snapshot.

## Install and model setup

Install base support with `pip install omnitensor`. PDF, image decoding, and
OCR use the optional isolated-worker dependency:

```sh
pip install 'omnitensor[events]'
```

Plain text and Markdown need no optional package. The `events` extra installs `icalendar` for UTF-8 iCalendar input and PyMuPDF for PDF, PNG, JPEG, and WebP. Parsing happens inside the workload process. A scanned page or an image has no text layer, and is read through VulkanOCR on the workload's GPU with the pinned PP-OCRv6 pair (`ppocrv6-medium-det`, `ppocrv6-medium-rec`), the reader Ask selected files uses; there is no CPU OCR. Without the pair such a page is refused with `ocr-unavailable`, and a missing parser with `adapter-unavailable`.

The model is intentionally not bundled or downloaded. Follow
[Qwen event providers](qwen-event-providers.md), place the two pinned artifacts
in a private directory, then verify them without loading the model:

```sh
omnitensor-import-events check-model /absolute/private/model-directory
```

GPU through llama.cpp/Vulkan is the default. Declared partial offload reports the actual accelerator/total layer split; CPU-only inference remains refused. NPU through OpenVINO GenAI requires explicit configuration and local qualification; it may fall back to GPU only before generation starts. `plugin-manifests/event-extraction.json`, the provider
catalog, frozen evaluation corpus, and grounded result schema are the
coordinated contracts. Why the result schema has the shape it has — the
`needs`-based partial events, the `readAs` evidence, and the measurements that
forced both — is the design record in
[The event contract](event-extraction-contract.md). A catalog entry is not runtime qualification evidence.

The manifest in this repository is a packaging template, not a bundled live
profile. A provider distribution makes the workload available by shipping that
manifest as its single `omnitensor-plugin.json` resource and an
`omnitensor.workloads` entry point named `event-extraction`. Its factory must
construct `EventExtractionPlugin` with a qualified GPU or explicitly selected
NPU/GPU router, private fragment store, recovery journal, and native provider.
The core service discovers only this metadata; it never imports provider code.

After installation and consent, restart the service and inspect
`DescribePlugins`. The workload is usable only when its entry has
`workerState: "ready"`, advertises `execute`, every declared permission is
granted, and every declared artifact is ready. Empty or unqualified routers and
changed or missing pinned Qwen artifacts fail worker startup before `ready`.
If the provider distribution is absent, the template alone does not appear in
the inventory and `SubmitJob` refuses the workload ID.

## Consent and execution

Grant `files:read-selected` to the plugin. Each request must carry 1–32
absolute paths chosen in that user action. Directories, symlinks, empty files,
files above 128 MiB, unsupported suffixes, and selecting one inode twice are
rejected before parsing. The plugin cannot derive a directory from settings and
has no periodic or event trigger.

The service copies only those validated regular files into a private,
per-request broker directory. The worker sees that directory through one
read-only sandbox mount; it never sees the original path or the rest of its
parent directory. Copies are removed after success, refusal, or cancellation.
The broker opens sources without following symlinks, detects inode reuse and
changes during copying, and never writes, moves, renames, or deletes an
original file.

Extraction, OCR, and the native model run in the killable plugin worker.
Progress exposes only `select`, `extract`, `generate`, `validate`, and
`terminal`; it never includes content or paths. Cancellation is checked between
every source and before generation. The recovery journal stores only a request
ID and stage, then clears abandoned entries on restart. Temporary private
fragments are discarded on success, refusal, cancellation, or crash.
`SubmitJob` routes an installed plugin ID only while that exact worker remains
ready, the `execute` protocol capability was negotiated, its permissions are
active, and the submitted object satisfies the manifest input schema.

## Extract selected files

After provider installation, model setup, and consent, submit files directly from the client:

```sh
omnitensor-import-events extract /absolute/invitation.pdf /absolute/calendar.ics --output /absolute/private/result.json
omnitensor-import-events extract /absolute/selected/folder --recursive --output /absolute/private/result.json
```

`--socket /absolute/control.sock` selects another local service socket. Explicit directory selection expands in the client; an unreadable directory fails the request. The service still receives only validated file paths. The client polls until the job finishes, attempts cancellation if interrupted or polling fails, and writes pending JSON atomically to a new path with mode `0600`. It never overwrites an existing result. A partial result is saved for review and returns exit code 2; a complete result, including no events found, returns 0. Submission, extraction, and output errors return 2 without exposing selected paths in error output.

The calendar layout parser handles month/day hierarchies, compact tables, multilingual headings, explicit years, and loose clock forms. It supplements model candidates with rows found in the original pages, skips explicit no-activity rows, and keeps tentative events marked tentative. Missing time and timezone remain questions for review. Each layout candidate cites the original pages from its own file, including heading context; synthesized ISO lines never replace source evidence.

ICS components are parsed structurally without generation. Dates, floating or named-zone times, end dates/durations, title, description, location, status, and supported recurrence fields become pending candidates. The current result contract supports standard frequency/count/interval and BYDAY/BYMONTHDAY/BYMONTH/BYSETPOS rules, date-only UNTIL, and date-only exceptions. Rules requiring timed cutoffs/exceptions, RDATE, overrides, or other unsupported fields are explicitly refused with `calendar-unsupported`; they are never silently flattened into a single event. Invalid dates and incomplete source extraction fail the job. Plain text, PDF, and images continue through the existing generation/OCR path.

## Preview and export

The private job-result client can render a pending result without source text:

```sh
omnitensor-import-events preview /absolute/private/result.json
```

Export requires exactly one explicit decision for every candidate. The output
must be a new absolute path, so an existing calendar cannot be overwritten:

```sh
omnitensor-import-events export /absolute/private/result.json \
  --confirm event-1 --reject event-2 --output /absolute/private/confirmed.ics
```

No model result writes a calendar. An application can instead pass the same
confirmed immutable result to the `CalendarSink` port.

## Migration from lostutils

`omnitensor-import-events extract` replaces `lostutils/import_events.py`. Calendar hierarchy/table parsing, format regressions, and PDF fixtures moved into this repository under ie-arch-50 / OMNI-0647. OmniTensor owns model setup, generation, source privacy, result validation, and confirmed ICS export. Use the commands above and the current canonical result format; the separate importer, its runtime/cache options, and `legacy-files` are retired.

Parser regression and migration gate evidence is recorded in [event import validation](event-import-validation.md).
