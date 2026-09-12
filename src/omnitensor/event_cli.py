"""Extract, preview, and confirm private grounded events."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from omnitensor.preparation import file_digest

from .atomicio import write_bytes_atomic as _write_bytes_atomic
from .event_submission import EventSubmissionError, extract_events
from .plugins.event_workload import EventWorkloadError, confirmed_ics, select_sources
from .plugins.events import EventResultError, parse_grounded_event_result
from .plugins.generation_catalog import load_generation_catalog
from .plugins.generation_contracts import GenerationProviderError
from .socket_transport import ControlSocketError
from .stable_error import StableError


class EventClientError(StableError, ValueError):
    """Why an event import could not be completed."""


def _place(event) -> str | None:
    if event.where is None:
        return None
    stated = event.where.address.full if event.where.address else event.where.venue
    return stated or event.where.url


def preview_document(document: object) -> dict:
    """Return editable preview metadata without source paths or source text."""
    result = parse_grounded_event_result(document)
    return {
        "requestId": result.request_id,
        "outcome": result.outcome,
        "confirmationState": result.confirmation_state,
        "duplicatesDropped": result.duplicates_dropped,
        "events": [
            {
                "candidateId": event.candidate_id,
                "label": event.label.text,
                "date": event.when.date,
                "time": event.when.time,
                "timezone": None if event.when.timezone is None else event.when.timezone.name,
                "place": _place(event),
                # What a person still has to supply before a calendar can place
                # this. Shown rather than resolved: the calendar application is
                # where they answer it.
                "needs": list(event.when.needs),
                "status": event.status,
                "evidenceCount": len(event.evidence),
            }
            for event in result.events
        ],
    }


def verify_event_artifacts(root: Path) -> dict:
    """Verify the pinned model files already placed in a private artifact root."""
    catalog = load_generation_catalog()
    checked = []
    for source in catalog.sources:
        path = Path(root) / source.filename
        ready = path.is_file() and path.stat().st_size == source.size_bytes
        ready = ready and file_digest(path) == source.sha256
        checked.append(
            {
                "role": source.role,
                "filename": source.filename,
                "sha256": source.sha256,
                "ready": ready,
            }
        )
    return {
        "modelId": catalog.model_id,
        "version": catalog.version,
        "license": catalog.license_spdx,
        "ready": all(item["ready"] for item in checked),
        "artifacts": checked,
    }


def selected_files(paths: Sequence[Path], *, recursive: bool = False) -> tuple[str, ...]:
    """Expand only explicitly selected directories, refusing incomplete scans."""
    chosen = []
    for path in paths:
        if path.is_dir():
            chosen.extend(_directory_files(path, recursive))
        else:
            chosen.append(str(path))
    return tuple(source.item.path for source in select_sources("event-import", chosen))


def _directory_files(root: Path, recursive: bool) -> list[str]:
    if not root.is_absolute() or root.is_symlink():
        raise EventClientError("directory-invalid", "input must be an existing absolute directory")
    paths = []
    for directory, children, files in os.walk(root, onerror=_scan_error, followlinks=False):
        children[:] = sorted(children) if recursive else []
        paths.extend(str(Path(directory) / name) for name in sorted(files))
    return sorted(paths)


def _scan_error(error: OSError) -> None:
    raise EventClientError(
        "directory-unreadable", "selected directory could not be read"
    ) from error


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnitensor-import-events",
        description="Extract, preview, or explicitly export private grounded events.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    preview = commands.add_parser("preview", help="show pending candidates")
    preview.add_argument("result", type=Path)
    export = commands.add_parser("export", help="write confirmed candidates as ICS")
    export.add_argument("result", type=Path)
    export.add_argument("--confirm", action="append", default=[])
    export.add_argument("--reject", action="append", default=[])
    export.add_argument("--output", type=Path, required=True)
    setup = commands.add_parser("check-model", help="verify pinned local model artifacts")
    setup.add_argument("artifact_root", type=Path)
    extract = commands.add_parser("extract", help="extract events from explicitly selected files")
    extract.add_argument("sources", nargs="+", type=Path)
    extract.add_argument("--recursive", action="store_true")
    extract.add_argument("--output", type=Path, required=True)
    extract.add_argument("--socket", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "check-model":
            document = verify_event_artifacts(args.artifact_root)
            _print_json(document)
            return 0 if document["ready"] else 1
        if args.command == "extract":
            return _extract(args)
        document = _read_result(args.result)
        if args.command == "preview":
            _print_json(preview_document(document))
            return 0
        rendered = confirmed_ics(document, args.confirm, args.reject)
        _write_new(args.output, rendered.encode("utf-8"))
        _print_json({"written": True, "output": str(args.output), "confirmed": len(args.confirm)})
        return 0
    except (
        EventClientError,
        EventSubmissionError,
        ControlSocketError,
        EventResultError,
        EventWorkloadError,
        GenerationProviderError,
        OSError,
        ValueError,
    ) as error:
        code = getattr(error, "code", "client-failed")
        print(json.dumps({"ok": False, "code": str(code)}, sort_keys=True), file=sys.stderr)
        return 2


def _extract(args) -> int:
    if not args.output.is_absolute() or args.output.exists():
        raise EventClientError("output-invalid", "output must be a new absolute path")
    sources = selected_files(args.sources, recursive=args.recursive)
    document = asyncio.run(extract_events(sources, socket_path=args.socket))
    _write_new(
        args.output, json.dumps(document, ensure_ascii=False, allow_nan=False).encode("utf-8")
    )
    _print_json(preview_document(document))
    return 2 if document["outcome"] == "partial" else 0


def _read_result(path: Path) -> dict:
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise EventClientError("result-unreadable", "result is not readable JSON") from error
    if not isinstance(document, dict):
        raise EventClientError("result-invalid", "result root must be an object")
    return document


def _write_new(path: Path, content: bytes) -> None:
    target = Path(path)
    if not target.is_absolute():
        raise EventClientError("output-invalid", "output path must be absolute")
    _write_bytes_atomic(
        target,
        content,
        0o600,
        replace=False,
        prefix=".event-export-",
    )


def _print_json(document: object) -> None:
    print(json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
