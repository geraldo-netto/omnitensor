"""OMNI-0575: a collector may keep samples for its own profile, locally."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

import omnitensor.plugins.collection as collection_module
import omnitensor.profile_samples as profile_samples
import omnitensor.telemetry_recorder as recorder_module
from omnitensor.plugins.collection import SourceSnapshot
from omnitensor.plugins.hardware_collection import HardwareHealthCollector, HardwareSample
from omnitensor.plugins.triggers import SourceStatus, Trigger, TriggerKind
from omnitensor.profile_samples import ProfileSamples
from omnitensor.telemetry_types import RecorderError
from omnitensor.training.cli import delete_samples_main
from omnitensor.training.training_record_cli import SAMPLE_DELETION_CONFIRMATION


class _Source:
    def __init__(self, items, observed_at_ms=5_000):
        self._items = items
        self._observed = observed_at_ms

    async def readiness(self):
        raise AssertionError("not used")

    async def snapshot(self):
        return SourceSnapshot(SourceStatus.READY, self._observed, tuple(self._items))


class _Allow:
    def __init__(self, denied=()):
        self._denied = set(denied)

    def allows(self, permission):
        return permission not in self._denied


def _sensor(identity, value):
    from omnitensor.telemetry_types import SensorHealth, SensorKind

    return HardwareSample(
        identity, SensorKind.THERMAL, SensorHealth.OK, value, "mdegC", identity, 1
    )


class _Keeping(HardwareHealthCollector):
    plugin_id = "hardware-health"

    def sample_features(self, items):
        return {item.stable_id: float(item.value) for item in items}


def _trigger():
    return Trigger("hardware-health", "t1", TriggerKind.MANUAL, {}, 0)


def _collect(collector):
    return asyncio.run(collector.collect(_trigger()))


def test_a_collector_keeps_one_row_per_collection_for_its_own_profile(tmp_path):
    samples = ProfileSamples("hardware-health", tmp_path)
    collector = _Keeping(
        _Source([_sensor("cpu0", 41_000), _sensor("cpu1", 43_000)]),
        _Allow(),
        {"cpu0", "cpu1"},
        samples=samples,
    )

    _collect(collector)

    [row] = samples.rows()
    assert row.profile_id == "hardware-health"
    assert row.observed_at_ms == 5_000
    assert row.features == {"cpu0": 41_000.0, "cpu1": 43_000.0}
    assert (tmp_path / "hardware-health").is_dir()


def test_only_allowlisted_and_granted_items_are_ever_kept(tmp_path):
    samples = ProfileSamples("hardware-health", tmp_path)
    collector = _Keeping(
        _Source([_sensor("cpu0", 1), _sensor("cpu1", 2), _sensor("secret", 3)]),
        _Allow(denied={"read:hardware-sensor/cpu1"}),
        {"cpu0", "cpu1"},
        samples=samples,
    )

    _collect(collector)

    assert samples.rows()[0].features == {"cpu0": 1.0}


def test_a_collector_that_defines_no_features_keeps_nothing(tmp_path):
    samples = ProfileSamples("hardware-health", tmp_path)
    collector = HardwareHealthCollector(
        _Source([_sensor("cpu0", 1)]), _Allow(), {"cpu0"}, samples=samples
    )

    _collect(collector)

    assert samples.rows() == ()


def test_without_a_sink_nothing_is_written(tmp_path):
    collector = _Keeping(_Source([_sensor("cpu0", 1)]), _Allow(), {"cpu0"})

    _collect(collector)

    assert list(tmp_path.iterdir()) == []


def test_a_collector_refuses_samples_that_belong_to_another_profile(tmp_path):
    with pytest.raises(ValueError, match="own profile"):
        _Keeping(
            _Source([]), _Allow(), set(), samples=ProfileSamples("network-peripherals", tmp_path)
        )


def test_a_failed_sample_costs_the_sample_not_the_collection(tmp_path, caplog):
    samples = ProfileSamples("hardware-health", tmp_path)
    collector = _Keeping(_Source([_sensor("cpu0", 1)]), _Allow(), {"cpu0"}, samples=samples)
    collector._samples = ProfileSamples("hardware-health", tmp_path)
    collector._samples.record({"cpu0": 1}, 9_000)  # newer history: 5_000 is now unordered

    output = _collect(collector)

    assert output.payload["items"]
    assert "training sample was not kept" in caplog.text


def test_a_profile_handle_names_no_other_profile_and_validates_its_own(tmp_path):
    with pytest.raises(RecorderError):
        ProfileSamples("", tmp_path)
    mine = ProfileSamples("mine", tmp_path)
    other = ProfileSamples("other", tmp_path)
    mine.record({"a": 1}, 1)
    assert other.rows() == ()
    assert mine.record({"a": 1}, 1) is None
    assert mine.delete() == 1
    assert mine.delete() == 0


def test_the_default_location_is_under_the_state_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    samples = ProfileSamples("mine")
    samples.record({"a": 1}, 1)

    assert (tmp_path / ".local/state/omnitensor/telemetry/mine").is_dir()


def test_nothing_that_keeps_samples_can_send_them_anywhere():
    """Local only: none of the modules that hold or write samples reaches a network."""
    forbidden = ("socket", "urllib", "http.client", "requests", "asyncio.open_connection")
    for module in (profile_samples, recorder_module):
        source = Path(module.__file__).read_text(encoding="utf-8")
        for name in forbidden:
            assert f"import {name}" not in source and f"from {name}" not in source, (module, name)
    assert "samples" in Path(collection_module.__file__).read_text(encoding="utf-8")


def test_the_delete_command_forgets_a_profile_and_needs_the_phrase(tmp_path, capsys):
    root = tmp_path / "records"
    ProfileSamples("hardware-health", root).record({"a": 1}, 1)
    arguments = ["--profile", "hardware-health", "--records-root", str(root)]

    assert delete_samples_main([*arguments, "--confirm-delete", "yes"]) == 1
    assert ProfileSamples("hardware-health", root).rows()

    assert delete_samples_main([*arguments, "--confirm-delete", SAMPLE_DELETION_CONFIRMATION]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "profileId": "hardware-health",
        "removedRows": 1,
    }
    assert ProfileSamples("hardware-health", root).rows() == ()


def test_the_delete_command_reports_a_bad_profile(tmp_path, capsys):
    code = delete_samples_main(
        [
            "--profile",
            "!!!",
            "--records-root",
            str(tmp_path),
            "--confirm-delete",
            SAMPLE_DELETION_CONFIRMATION,
        ]
    )

    assert code == 1
    assert "sample deletion failed" in capsys.readouterr().err


def test_the_guide_documents_where_samples_go_and_how_to_delete_them():
    guide = (Path(__file__).resolve().parents[1] / "docs" / "local-training.md").read_text(
        encoding="utf-8"
    )
    assert "omnitensor-delete-training-samples" in guide
    assert "never sent over a socket" in guide
    assert "~/.local/state/omnitensor/telemetry" in guide


def test_the_sample_recording_command_records_and_reports_failures(tmp_path, capsys):
    from omnitensor.training.cli import record_main

    root = str(tmp_path / "records")
    ok = ["--profile", "p", "--feature", "a=1.5", "--feature", "b=2", "--records-root", root]
    assert record_main([*ok, "--observed-at-ms", "7"]) == 0
    assert json.loads(capsys.readouterr().out)["t"] == 7
    assert ProfileSamples("p", root).rows()[0].features == {"a": 1.5, "b": 2.0}

    for bad in (["--feature", "a=x"], ["--feature", "a=1", "--feature", "a=2"], ["--feature", "q"]):
        assert record_main(["--profile", "p", *bad, "--records-root", root]) == 1
        assert "recording failed" in capsys.readouterr().err


def test_the_snapshot_recording_command_reports_an_unreadable_snapshot(tmp_path, capsys):
    from omnitensor.training.cli import snapshot_record_main

    code = snapshot_record_main(
        [
            "--profile",
            "p",
            "--selector",
            "queueDepth",
            "--snapshot",
            str(tmp_path / "missing.json"),
            "--records-root",
            str(tmp_path),
        ]
    )

    assert code == 1
    assert "snapshot recording failed" in capsys.readouterr().err
