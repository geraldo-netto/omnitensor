"""OMNI-0091. Persistent observation uses elapsed calendar time and aggregate deltas."""

import json
import sqlite3

from hypothesis import given
from hypothesis import strategies as st

from omnitensor.training import scheduler_observation as obs


def snapshot(at, count):
    return {
        "generatedAt": at,
        "metrics": {"queueDepth": 3, "runningProfiles": 2},
        "pluginTelemetry": {"plugins": [{"id": "private", "successes": 4, "failures": 1}]},
        "policy": {"revision": 7},
        "kernelTelemetry": {
            "state": "ready",
            "collectedAtMs": at,
            "histograms": [
                {"name": name, "unit": "us", "buckets": [count] * 27} for name in obs.SERIES
            ],
        },
    }


def test_month_handles_duplicates_resets_gaps_and_restart(tmp_path, monkeypatch):
    now = 1_000_000
    current = snapshot(now, 2)
    monkeypatch.setattr(obs, "load_runtime_snapshot", lambda _path: current)
    path = tmp_path / "test.db"
    db = sqlite3.connect(path)
    try:
        assert obs.capture(db, now, None, "boot")
        assert obs.capture(db, now + 1, None, "boot")
        for step, count, boot in ((1, 5, "boot"), (2, 1, "boot"), (3, 5, "new")):
            current = snapshot(now + step * 60_000, count)
            assert obs.capture(db, current["generatedAt"], None, boot)
        current["kernelTelemetry"]["state"] = "helper-absent"
        current["generatedAt"] += 60_000
        assert obs.capture(db, current["generatedAt"], None, "new")
        assert obs.capture(db, now + 8 * 60_000, None, "new")
        current["generatedAt"] = now + 9 * 60_000
        current["kernelTelemetry"]["state"] = "ready"
        current["kernelTelemetry"]["histograms"][0]["unit"] = "ns"
        assert obs.capture(db, current["generatedAt"], None, "new")
        rows = db.execute(
            "select kernel_state,delta_us_buckets from samples order by at"
        ).fetchall()
        assert len(rows) == 7
        assert json.loads(rows[1][1]) == [[3] * 27] * 2
        assert [x[1] for x in rows[2:]] == [None] * 5
        assert [x[0] for x in rows[-3:]] == ["helper-absent", "snapshot-stale", "helper-invalid"]
        assert "private" not in repr(db.execute("select * from samples").fetchall())
    finally:
        db.close()
    with sqlite3.connect(path) as restarted:
        assert not obs.capture(restarted, now + 30 * obs.DAY_MS, None, "new")
    restarted.close()


@given(st.integers(min_value=0, max_value=2**53 - 1), st.integers(min_value=0, max_value=2**53 - 1))
def test_bucket_deltas_never_wrap(old, new):
    assert obs.interval_buckets([[old]], [[new]]) == ([[new - old]] if new >= old else None)


def test_cli_once_records_an_unavailable_source(tmp_path):
    directory = tmp_path / "private"
    assert (
        obs.main(["--directory", str(directory), "--snapshot", str(tmp_path / "absent"), "--once"])
        == 0
    )
    with sqlite3.connect(directory / "scheduler.sqlite3") as db:
        assert db.execute("select kernel_state,queue from samples").fetchall() == [
            ("snapshot-unavailable", None)
        ]
    db.close()


def test_repeated_kernel_timestamp_is_not_counted_twice():
    db = sqlite3.connect(":memory:")
    try:
        obs.initialize(db, 1000)
        kernel = snapshot(1000, 5)["kernelTelemetry"]
        assert obs.save_histograms(db, "boot", kernel) == (None, 1000, None)
        assert obs.save_histograms(db, "boot", kernel) == (None, None, None)
    finally:
        db.close()


def test_report_distinguishes_kernel_coverage_and_sampled_queue(tmp_path, monkeypatch, capsys):
    import argparse
    from contextlib import closing

    directory = tmp_path / "observer"
    directory.mkdir(mode=0o700)
    args = argparse.Namespace(directory=directory, once=False, snapshot=None)
    with closing(sqlite3.connect(directory / "scheduler.sqlite3")) as db:
        with db:
            end = obs.initialize(db, 1000)
            obs.save_snapshot(db, 1000, snapshot(1000, 0), "boot")
            obs.save_snapshot(db, 61000, snapshot(61000, 1), "boot")
        monkeypatch.setattr(obs.time, "time_ns", lambda: end * 1_000_000)
        obs.run_campaign(db, args)
        report = json.loads((directory / "report.json").read_text())
        assert report["complete"] and report["kernelIntervals"] == 1
        assert report["kernelStates"] == {"ready": 2}
        assert report["queuedSamples"] == report["busySamples"] == report["schedulerSamples"] == 2
        assert report["peakQueue"] == 3 and "Replay" in report["recommendation"]
        assert report["latency"]["runq_latency_us"] == {
            "events": 27,
            "p50": {"minUs": 8192, "maxUs": 16383},
            "p95": {"minUs": 33554432, "maxUs": 67108863},
        }
        db.execute("UPDATE samples SET queue=0, running=0")
        assert "Keep" in obs.campaign_report(db, end)["recommendation"]
    assert obs.main(["--directory", str(directory), "--report"]) == 0
    assert json.loads(capsys.readouterr().out) == report


def test_percentile_range_includes_zero_and_overflow():
    from omnitensor.training.scheduler_report import percentile_bucket

    assert percentile_bucket([0] * 27, 95) is None
    assert percentile_bucket([4] + [0] * 26, 50) == {"minUs": 0, "maxUs": 1}
    assert percentile_bucket([0] * 26 + [4], 95) == {"minUs": 1 << 26, "maxUs": None}


def test_omni_0478_observer_requires_matching_publisher_and_samples_the_helper(monkeypatch):
    from contextlib import closing

    original = snapshot(1000, 1)
    original["publisherInstance"] = "a" * 32
    monkeypatch.setattr(obs, "load_runtime_snapshot", lambda _path: original)
    now = 301_000
    identities = []

    def confirm(token):
        identities.append(token)
        return len(identities) < 3

    reads = []

    def kernel():
        reads.append(len(reads) + 1)
        return snapshot(now + (len(reads) - 1) * 60_000, reads[-1] * 4)["kernelTelemetry"]

    with closing(sqlite3.connect(":memory:")) as db:
        obs.initialize(db, now)
        for step in range(3):
            obs.sample_snapshot(
                db, now + 60_000 * step, None, "boot", confirm=confirm, read_kernel=kernel
            )
        rows = db.execute(
            "SELECT kernel_state, delta_us_buckets FROM samples ORDER BY at"
        ).fetchall()
        assert rows[0] == ("ready", None)
        assert json.loads(rows[1][1]) == [[4] * 27] * 2
        assert rows[2] == ("snapshot-stale", None)
        assert reads == [1, 2]
        assert identities == ["a" * 32] * 3
        assert original["kernelTelemetry"]["collectedAtMs"] == 1000


def test_direct_observer_reports_absent_helper(tmp_path, monkeypatch):
    from omnitensor.plugins.kernel_telemetry import UnixSocketAggregateSource

    monkeypatch.setattr(
        obs, "UnixSocketAggregateSource", lambda: UnixSocketAggregateSource(tmp_path / "absent")
    )
    assert obs._current_kernel()["state"] == "helper-absent"
