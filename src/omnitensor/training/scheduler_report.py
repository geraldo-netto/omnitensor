"""Summarize one private observation campaign for a human tuning decision."""

from __future__ import annotations

import json

SERIES = ("runq_latency_us", "block_latency_us")
BUCKETS = 27


def percentile_bucket(counts, percentile):
    """Integer bounds of the kernel's log2 bucket. Its final bucket is open-ended."""
    total = sum(counts)
    if not total:
        return None
    target = (total * percentile + 99) // 100
    cumulative = 0
    for index, count in enumerate(counts):
        cumulative += count
        if cumulative >= target:
            return {
                "minUs": 0 if index == 0 else 1 << index,
                "maxUs": None if index == BUCKETS - 1 else (1 << (index + 1)) - 1,
            }
    raise ValueError("invalid histogram")


def latency_summary(db):
    totals = [[0] * BUCKETS for _ in SERIES]
    intervals = 0
    for (encoded,) in db.execute(
        "SELECT delta_us_buckets FROM samples WHERE delta_us_buckets IS NOT NULL"
    ):
        intervals += 1
        for accumulator, row in zip(totals, json.loads(encoded), strict=True):
            for index, count in enumerate(row):
                accumulator[index] += count
    return intervals, {
        name: {
            "events": sum(counts),
            "p50": percentile_bucket(counts, 50),
            "p95": percentile_bucket(counts, 95),
        }
        for name, counts in zip(SERIES, totals, strict=True)
    }


def campaign_report(db, now_ms):
    end = db.execute("SELECT ends FROM campaign WHERE id=1").fetchone()[0]
    states = dict(db.execute("SELECT kernel_state, COUNT(*) FROM samples GROUP BY kernel_state"))
    observed, busy, queued, peak = db.execute(
        "SELECT COUNT(queue), COUNT(*) FILTER (WHERE running>0 OR queue>0), "
        "COUNT(*) FILTER (WHERE queue>0), MAX(queue) FROM samples"
    ).fetchone()
    intervals, latency = latency_summary(db)
    if intervals == 0:
        recommendation = (
            "Enable or repair the kernel telemetry helper and verify advancing counters."
        )
    elif queued:
        recommendation = (
            "Replay alternative placements against the observed queue before changing weights."
        )
    else:
        recommendation = "Keep the current weights. No sampled queue backlog supports a change."
    return {
        "endsAtMs": end,
        "complete": now_ms >= end,
        "plannedMinutes": 30 * 24 * 60,
        "recordedSamples": sum(states.values()),
        "kernelStates": states,
        "schedulerSamples": observed,
        "busySamples": busy,
        "queuedSamples": queued,
        "peakQueue": peak,
        "kernelIntervals": intervals,
        "latency": latency,
        "recommendation": recommendation,
    }
