"""Opt-in 30-day observation of published scheduler and eBPF aggregates."""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from ..acceptance_probes import confirm_snapshot_publisher
from ..atomicio import write_json_atomic
from ..paths import SNAPSHOT_PATH
from ..plugins.kernel_telemetry import UnixSocketAggregateSource
from .scheduler_report import BUCKETS, SERIES, campaign_report
from .snapshot_recording import load_runtime_snapshot

DAY_MS = 86_400_000


def cumulative_buckets(kernel: dict) -> tuple[tuple[int, ...], ...] | None:
    """Accept the two microsecond histograms emitted by the installed BPF object."""
    if kernel["state"] != "ready":
        return None
    histograms = {entry["name"]: entry for entry in kernel["histograms"]}
    result = []
    for name in SERIES:
        histogram = histograms.get(name)
        if histogram is None or histogram["unit"] != "us" or len(histogram["buckets"]) != BUCKETS:
            return None
        result.append(tuple(histogram["buckets"]))
    return tuple(result)


def interval_buckets(previous, current):
    """Negative deltas indicate a counter reset. The next interval starts here."""
    if previous is None or current is None:
        return None
    delta = [
        [b - a for a, b in zip(old, new, strict=True)]
        for old, new in zip(previous, current, strict=True)
    ]
    return None if any(count < 0 for row in delta for count in row) else delta


def initialize(db, now_ms):
    db.execute(
        "CREATE TABLE IF NOT EXISTS campaign (id INTEGER PRIMARY KEY, ends INTEGER NOT NULL)"
    )
    db.execute("INSERT OR IGNORE INTO campaign VALUES (1, ?)", (now_ms + 30 * DAY_MS,))
    db.execute(
        "CREATE TABLE IF NOT EXISTS samples (at INTEGER PRIMARY KEY, snapshot INTEGER,"
        " queue INTEGER, running INTEGER, succeeded INTEGER, failed INTEGER, revision INTEGER,"
        " kernel_state TEXT, from_ms INTEGER, to_ms INTEGER, delta_us_buckets TEXT)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS previous (id INTEGER PRIMARY KEY,"
        " boot TEXT, at INTEGER, buckets TEXT)"
    )
    return db.execute("SELECT ends FROM campaign WHERE id=1").fetchone()[0]


def save_histograms(db, boot, kernel):
    buckets = cumulative_buckets(kernel)
    if buckets is None:
        db.execute("DELETE FROM previous")
        return (None, None, None)
    at = kernel["collectedAtMs"]
    last = db.execute("SELECT boot, at, buckets FROM previous WHERE id=1").fetchone()
    if last and last[0] == boot and at <= last[1]:
        return (None, None, None)
    db.execute(
        "INSERT OR REPLACE INTO previous VALUES (1, ?, ?, ?)", (boot, at, json.dumps(buckets))
    )
    old = json.loads(last[2]) if last and last[0] == boot else None
    delta = interval_buckets(old, buckets)
    return (last[1], at, json.dumps(delta)) if delta is not None else (None, at, None)


def save_snapshot(db, now_ms, snapshot, boot):
    metrics = snapshot["metrics"]
    plugins = snapshot["pluginTelemetry"]["plugins"]
    kernel = snapshot["kernelTelemetry"]
    state = kernel["state"]
    if state == "ready" and cumulative_buckets(kernel) is None:
        state = "helper-invalid"
    db.execute(
        "INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            now_ms,
            snapshot["generatedAt"],
            metrics["queueDepth"],
            metrics["runningProfiles"],
            sum(p["successes"] for p in plugins),
            sum(p["failures"] for p in plugins),
            snapshot["policy"]["revision"],
            state,
            *save_histograms(db, boot, kernel),
        ),
    )


def _current_kernel():
    return UnixSocketAggregateSource().read().document()


def _observed_snapshot(snapshot, now_ms, confirm, read_kernel):
    age = now_ms - snapshot["generatedAt"]
    if age < 0:
        return None
    if "publisherInstance" not in snapshot:
        return snapshot if age <= 60_000 else None
    if not confirm(snapshot["publisherInstance"]):
        return None
    return {**snapshot, "kernelTelemetry": read_kernel()}


def sample_snapshot(
    db,
    now_ms,
    snapshot_path,
    boot,
    *,
    confirm=confirm_snapshot_publisher,
    read_kernel=_current_kernel,
):
    try:
        snapshot = load_runtime_snapshot(snapshot_path)
    except (ValueError, OSError):
        state = "snapshot-unavailable"
    else:
        observed = _observed_snapshot(snapshot, now_ms, confirm, read_kernel)
        if observed is not None:
            save_snapshot(db, now_ms, observed, boot)
            return
        state = "snapshot-stale"
    db.execute("INSERT INTO samples (at, kernel_state) VALUES (?, ?)", (now_ms, state))
    db.execute("DELETE FROM previous")


def capture(db, now_ms, snapshot_path, boot):
    """One transaction admits one sample per minute and enforces the original deadline."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        end = initialize(db, now_ms)
        if now_ms >= end:
            return False
        (last,) = db.execute("SELECT MAX(at) FROM samples").fetchone()
        if last is not None and now_ms - last < 60_000:
            return True
        sample_snapshot(db, now_ms, snapshot_path, boot)
        return True


def run_campaign(db, args):
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    while capture(db, time.time_ns() // 1_000_000, args.snapshot, boot):
        if args.once:
            return
        time.sleep(60)
    with db:
        report = campaign_report(db, time.time_ns() // 1_000_000)
    write_json_atomic(args.directory / "report.json", report, ".summary-")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, required=True, help="private observation directory"
    )
    parser.add_argument("--snapshot", type=Path, default=Path(SNAPSHOT_PATH).expanduser())
    parser.add_argument("--once", action="store_true", help="take one observation and exit")
    parser.add_argument("--report", action="store_true", help="print the campaign so far")
    args = parser.parse_args(argv)
    args.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.directory.stat().st_mode & 0o077:
        parser.error("observation directory must be private (mode 0700)")
    database = args.directory / "scheduler.sqlite3"
    if args.report and not database.is_file():
        parser.error("observation campaign has not started")
    with closing(sqlite3.connect(database)) as db:
        if args.report:
            db.execute("BEGIN")
            print(json.dumps(campaign_report(db, time.time_ns() // 1_000_000)))
        else:
            run_campaign(db, args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
