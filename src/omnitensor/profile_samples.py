"""One collector's own training samples, kept locally and nowhere else.

Owner decision 2026-12-12 (OMNI-0575): each collector may persist training
samples for its own profile.  Three rules make that safe to say yes to:

* **Local only.**  Samples are rows of numbers appended under the runtime's
  state directory (``paths.TELEMETRY_RECORDS_ROOT``).  Nothing here opens a
  socket, and no document the runtime publishes carries them.
* **Its own profile.**  A handle is bound to one profile id when it is made and
  has no way to name another, so a collector cannot write, read or delete a
  neighbour's history.
* **Forgettable.**  :meth:`ProfileSamples.delete` removes the profile's whole
  history, and ``omnitensor-delete-training-samples`` does the same from a
  shell.

Rows are numbers only (see :mod:`omnitensor.telemetry_recorder`): no path, title
or text can enter the corpus.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from omnitensor.telemetry_recorder import TelemetryRecorder
from omnitensor.telemetry_types import FeatureRow, RecorderError

from . import paths


class ProfileSamples:
    """The recorded samples of exactly one profile."""

    def __init__(self, profile_id: str, root: Path | str | None = None) -> None:
        if not isinstance(profile_id, str) or not profile_id:
            raise RecorderError("profile-invalid", "profile id must be a non-empty string")
        self._profile_id = profile_id
        location = Path(root) if root is not None else Path(paths.TELEMETRY_RECORDS_ROOT)
        self._recorder = TelemetryRecorder(location.expanduser())

    @property
    def profile_id(self) -> str:
        return self._profile_id

    def record(self, features: Mapping[str, float], observed_at_ms: int) -> FeatureRow | None:
        """Keep one observation; ``None`` when this instant is already kept."""
        return self._recorder.record_unique(self._profile_id, features, observed_at_ms)

    def rows(self) -> tuple[FeatureRow, ...]:
        return self._recorder.rows(self._profile_id)

    def delete(self) -> int:
        """Forget every sample of this profile; how many rows went."""
        return self._recorder.delete(self._profile_id)
