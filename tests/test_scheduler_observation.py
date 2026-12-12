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
