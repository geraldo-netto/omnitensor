"""The one GPU lease: a lock per card, shared by workers, calibration and benchmarks.

A lease exists to stop two processes loading a model onto one card at once. That
is as true for a job's worker as for a calibration child or a benchmark, so all
of them take the same file for the same card. Cards are different memory and
different queues, so work on two cards never waits on each other. The card is
named by the id the runtime publishes (`gpu-renderD128`), which comes from the
render node and says which card it is.
"""

from __future__ import annotations

from pathlib import Path


def card_lease_path(root: Path, device_id: str) -> Path:
    """The lease file of one card under `root`, created private if absent."""
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = root / f"accelerator-{device_id}.lease"
    path.touch(exist_ok=True)
    path.chmod(0o600)
    return path.resolve()


__all__ = ["card_lease_path"]
