from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from conftest import add_pcie_tpu, sample_manifest, snapshot_blocks, write_workload

from omnitensor.acceptance_checks import (
    REQUIRED_SCHEMAS,
    check_applet,
    check_bus,
    check_executable,
    check_isolation,
    check_plugin_discovery,
    check_provider_imports,
    check_schemas,
    check_service,
    check_snapshot,
    check_workload_catalog,
    verify_installation,
)
from omnitensor.acceptance_cli import load_applet_checksums, main
from omnitensor.acceptance_contracts import Check, InstallationReport
from omnitensor.acceptance_probes import SocketApplyCommandProbe, SystemdUserServiceProbe
from omnitensor.control import CONTROL_VERSION
from omnitensor.discovery import detect_devices
from omnitensor.snapshot import build_snapshot


class StubService:
    def __init__(self, running, detail):
        self._state = (running, detail)

    def unit_state(self):
        return self._state


class StubBus:
    def __init__(self, reply=None, error=None):
        self._reply = reply
        self._error = error
        self.calls = []

    def apply_command(self, text):
        self.calls.append(text)
        if self._error is not None:
            raise self._error
        return self._reply


def acknowledgement(**changes):
    document = {
        "version": CONTROL_VERSION,
        "commandId": "invalid",
        "status": "rejected",
        "revision": 4,
        "appliedAt": 1_700_000_000_000,
        "message": "Command is not valid JSON",
        "portfolio": {
            "paused": False,
            "profiles": {},
            "deviceChoices": {},
            "modelChoices": {},
            "defaultDevices": {},
            "pluginSlots": None,
            "gpuLayers": None,
            "gpuLayerChoices": {},
        },
    }
    document.update(changes)
    return json.dumps(document)


def snapshot_file(tmp_path, fake_nodes, *, generated_at_ms=1_000_000):
    add_pcie_tpu(fake_nodes)
    document = build_snapshot(
        devices=detect_devices(fake_nodes),
        metrics={},
        profiles={},
        generated_at_ms=generated_at_ms,
        **snapshot_blocks(),
    )
    path = tmp_path / "state.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_a_passing_report_is_ok_and_renders_every_check():
    report = verify_installation(
        [Check("service", True, "active"), Check("control", True, "answered")]
    )
    assert report.ok is True
    assert report.failures == ()
    assert report.render() == "PASS  service: active\nPASS  control: answered"


def test_one_failure_fails_the_whole_report():
    report = verify_installation(
        [Check("service", True, "active"), Check("control", False, "no reply")]
    )
    assert report.ok is False
    assert [check.name for check in report.failures] == ["control"]
    assert "FAIL  control: no reply" in report.render()


def test_a_missing_executable_is_reported():
    assert check_executable("omnitensor", resolver=lambda _n: None).ok is False
    found = check_executable("omnitensor", resolver=lambda _n: "/usr/bin/omnitensor")
    assert found.ok is True
    assert "/usr/bin/omnitensor" in found.detail


@pytest.mark.parametrize(
    ("running", "detail"), [(True, "omnitensor.service is active"), (False, "inactive")]
)
def test_the_service_check_reports_the_probe_verbatim(running, detail):
    check = check_service(StubService(running, detail))
    assert check.ok is running
    assert check.detail == detail


def test_the_systemd_probe_reads_is_active():
    calls = []

    def runner(argv):
        calls.append(argv)
        return 0, "active\n"

    probe = SystemdUserServiceProbe(runner=runner)
    running, detail = probe.unit_state()

    assert running is True
    assert detail == "omnitensor.service is active"
    assert calls == [["systemctl", "--user", "is-active", "omnitensor.service"]]


@pytest.mark.parametrize(("code", "output"), [(3, "inactive\n"), (0, "activating\n"), (1, "")])
def test_the_systemd_probe_reports_anything_but_active_as_down(code, output):
    probe = SystemdUserServiceProbe(runner=lambda _argv: (code, output))
    running, _detail = probe.unit_state()
    assert running is False


def test_every_canonical_schema_is_installed_and_valid():
    check = check_schemas()
    assert check == Check(
        "schemas",
        True,
        f"{len(REQUIRED_SCHEMAS)} canonical schemas installed and valid",
    )


def test_a_missing_schema_fails_the_check():
    check = check_schemas(("absent-b.schema.json", "absent-a.schema.json"))
    assert check == Check(
        "schemas",
        False,
        "missing absent-a.schema.json, absent-b.schema.json",
    )


def test_an_invalid_schema_fails_the_check(monkeypatch, tmp_path):
    """Present but invalid is worse than absent: it fails at runtime instead."""
    packaged = tmp_path / "schemas"
    packaged.mkdir()
    (packaged / "broken.schema.json").write_text('{"type": 7}', encoding="utf-8")
    import omnitensor.registry as registry

    monkeypatch.setattr(registry, "_PACKAGED_SCHEMAS", packaged)
    monkeypatch.setattr(registry, "_SOURCE_SCHEMAS", None)

    check = check_schemas(("broken.schema.json",))

    assert check == Check("schemas", False, "invalid broken.schema.json")


def test_missing_and_invalid_schema_failures_are_reported_together(monkeypatch, tmp_path):
    packaged = tmp_path / "schemas"
    packaged.mkdir()
    for name in ("broken-b.schema.json", "broken-a.schema.json"):
        (packaged / name).write_text('{"type": 7}', encoding="utf-8")
    import omnitensor.registry as registry

    monkeypatch.setattr(registry, "_PACKAGED_SCHEMAS", packaged)
    monkeypatch.setattr(registry, "_SOURCE_SCHEMAS", None)

    check = check_schemas(
        (
            "broken-b.schema.json",
            "absent-b.schema.json",
            "broken-a.schema.json",
            "absent-a.schema.json",
        )
    )

    assert check == Check(
        "schemas",
        False,
        "missing absent-a.schema.json, absent-b.schema.json; "
        "invalid broken-a.schema.json, broken-b.schema.json",
    )


def test_the_bundled_workload_catalog_loads():
    check = check_workload_catalog()
    assert check.ok is True
    assert "bundled workloads loaded" in check.detail


def test_an_empty_workload_catalog_fails(tmp_path):
    check = check_workload_catalog(tmp_path)
    assert check.ok is False
    assert "no bundled workloads" in check.detail


def test_an_invalid_bundled_manifest_fails(tmp_path):
    write_workload(tmp_path, sample_manifest())
    (tmp_path / "sample-workload/manifest.json").write_text("{nope", encoding="utf-8")
    check = check_workload_catalog(tmp_path)
    assert check.ok is False
    assert "bundled catalog is invalid" in check.detail


def test_discovery_failure_is_reported_without_raising():
    def explode():
        raise OSError("entry points unreadable")

    check = check_plugin_discovery(explode)
    assert check.ok is False
    assert "discovery raised OSError" in check.detail


def test_successful_discovery_counts_candidates():
    check = check_plugin_discovery(lambda: (object(), object()))
    assert check.ok is True
    assert "2 plugin candidates" in check.detail


class StubDistribution:
    def __init__(self, name, version):
        self.name = name
        self.version = version


class StubEntryPoint:
    """An installed provider entry point, loadable or not."""

    def __init__(self, name, value, dist=None, error=None):
        self.name = name
        self.value = value
        self.dist = dist
        self.error = error

    def load(self):
        if self.error is not None:
            raise self.error
        return object()


def test_a_provider_importing_a_name_the_service_dropped_is_named(tmp_path):
    """The skew that killed a worker with only `truncated-frame` to show for it.

    Removing MAX_VISUALS and reinstalling only the root package left the
    installed media-transcription wheel importing a name that no longer exists.
    Discovery never noticed, because it enumerates entry points without loading
    them.
    """
    broken = StubEntryPoint(
        "media-transcription",
        "omnitensor_media_transcription.formats:plugin",
        StubDistribution("omnitensor-media-transcription", "1.4.0"),
        ImportError("cannot import name 'MAX_VISUALS' from 'omnitensor.plugins'"),
    )
    healthy = StubEntryPoint("event-extraction", "omnitensor_event_extraction:plugin")

    check = check_provider_imports(lambda group: (healthy, broken))

    assert check.ok is False
    assert "media-transcription" in check.detail
    assert "omnitensor-media-transcription 1.4.0" in check.detail
    assert "MAX_VISUALS" in check.detail
    assert "reinstall" in check.detail


def test_providers_that_all_import_are_counted():
    entry_points = (
        StubEntryPoint("event-extraction", "omnitensor_event_extraction:plugin"),
        StubEntryPoint("file-organizer", "omnitensor_file_organizer:plugin"),
    )

    check = check_provider_imports(lambda group: entry_points)

    assert check.ok is True
    assert "2 installed providers" in check.detail


def test_unreadable_entry_point_metadata_fails_the_check():
    def explode(group):
        raise OSError("entry points unreadable")

    check = check_provider_imports(explode)

    assert check.ok is False
    assert "OSError" in check.detail


class StubSpec:
    def __init__(self, plugin_id, sandbox):
        self.plugin_id = plugin_id
        self.sandbox = sandbox


def test_an_unsandboxed_worker_fails_the_isolation_check():
    check = check_isolation([StubSpec("alpha", object()), StubSpec("beta", None)])
    assert check.ok is False
    assert "beta" in check.detail


def test_all_sandboxed_workers_pass_the_isolation_check():
    check = check_isolation([StubSpec("alpha", object())])
    assert check.ok is True
    assert "1 external workers are sandboxed" in check.detail


def test_the_bus_check_accepts_a_contract_valid_rejection():
    bus = StubBus(reply=acknowledgement())
    check = check_bus(bus)
    assert check.ok is True
    assert "revision 4" in check.detail
    assert bus.calls == ["not-json"], "the probe must not mutate policy"


def test_the_bus_check_reports_a_transport_failure():
    check = check_bus(StubBus(error=ConnectionRefusedError("no bus")))
    assert check.ok is False
    assert "ConnectionRefusedError" in check.detail


def test_the_bus_check_rejects_a_non_json_reply():
    check = check_bus(StubBus(reply="not-json"))
    assert check.ok is False
    assert "did not return JSON" in check.detail


def test_the_bus_check_rejects_a_reply_that_violates_the_contract():
    check = check_bus(StubBus(reply=json.dumps({"version": 1})))
    assert check.ok is False
    assert "violates contract" in check.detail


def test_the_bus_check_rejects_an_accepted_invalid_command():
    check = check_bus(StubBus(reply=acknowledgement(status="applied")))
    assert check.ok is False
    assert "was not rejected" in check.detail


def test_omni_0673_snapshot_published_after_verification_starts(tmp_path, fake_nodes, monkeypatch):
    from omnitensor import acceptance_cli

    # The control probe can publish a snapshot while the report is being built.
    seconds = [1000]
    monkeypatch.setattr("time.time", lambda: seconds[0])

    def report_with_late_snapshot(snapshot_path, applet_root, applet_checksums, **clock):
        seconds[0] += 3
        path = snapshot_file(tmp_path, fake_nodes, generated_at_ms=seconds[0] * 1000)
        assert path == snapshot_path
        return verify_installation([check_snapshot(path, **clock)])

    monkeypatch.setattr(acceptance_cli, "build_default_report", report_with_late_snapshot)
    assert main(["--snapshot", str(tmp_path / "state.json")]) == 0


def test_a_fresh_contract_valid_snapshot_passes(tmp_path, fake_nodes):
    path = snapshot_file(tmp_path, fake_nodes, generated_at_ms=1_000_000)
    check = check_snapshot(path, clock_ms=lambda: 1_005_000, max_age_ms=30_000)
    assert check.ok is True
    assert "5000 ms old" in check.detail


def test_a_stale_snapshot_fails_even_though_it_is_valid(tmp_path, fake_nodes):
    """The failure that looks most like success: the applet renders it happily."""
    path = snapshot_file(tmp_path, fake_nodes, generated_at_ms=1_000_000)
    check = check_snapshot(path, clock_ms=lambda: 1_060_000, max_age_ms=30_000)
    assert check.ok is False
    assert "60000 ms old" in check.detail


def test_a_missing_snapshot_fails(tmp_path):
    check = check_snapshot(tmp_path / "absent.json", clock_ms=lambda: 1)
    assert check.ok is False
    assert "no snapshot" in check.detail


def test_an_unreadable_snapshot_fails(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("{nope", encoding="utf-8")
    check = check_snapshot(path, clock_ms=lambda: 1)
    assert check.ok is False
    assert "unreadable" in check.detail


def test_a_snapshot_that_violates_the_contract_fails(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"version": 1}), encoding="utf-8")
    check = check_snapshot(path, clock_ms=lambda: 1)
    assert check.ok is False
    assert "violates contract" in check.detail


def applet_tree(tmp_path, files):
    root = tmp_path / "applet"
    checksums = {}
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        checksums[relative] = hashlib.sha256(content).hexdigest()
    return root, checksums


def test_a_matching_applet_tree_passes(tmp_path):
    root, checksums = applet_tree(tmp_path, {"applet.js": b"code", "lib/x.js": b"more"})
    check = check_applet(root, checksums)
    assert check == Check("applet", True, "2 applet files match their checksums")


def test_a_half_copied_applet_tree_fails(tmp_path):
    root, checksums = applet_tree(tmp_path, {"applet.js": b"code", "lib/x.js": b"more"})
    (root / "lib/x.js").unlink()
    check = check_applet(root, checksums)
    assert check.ok is False
    assert "missing 1 file" in check.detail


def test_an_altered_applet_file_fails(tmp_path):
    root, checksums = applet_tree(tmp_path, {"applet.js": b"code"})
    (root / "applet.js").write_bytes(b"tampered")
    check = check_applet(root, checksums)
    assert check.ok is False
    assert "altered 1 file" in check.detail


def test_an_absent_applet_directory_fails(tmp_path):
    root = tmp_path / "absent"
    assert check_applet(root, {"applet.js": "0" * 64}) == Check(
        "applet", False, f"no applet installed at {root}"
    )


def test_applet_check_reports_all_missing_and_altered_categories_exactly(tmp_path):
    root, checksums = applet_tree(
        tmp_path,
        {"a.js": b"a", "b.js": b"b", "c.js": b"c"},
    )
    (root / "a.js").unlink()
    (root / "b.js").unlink()
    (root / "c.js").write_bytes(b"altered")

    assert check_applet(root, checksums) == Check(
        "applet",
        False,
        "missing 2 file(s): a.js, b.js; altered 1 file(s): c.js",
    )


def test_checksum_manifests_are_parsed_and_validated(tmp_path):
    path = tmp_path / "SHA256SUMS"
    path.write_text(f"{'a' * 64}  applet.js\n{'b' * 64}  lib/x.js\n", encoding="utf-8")
    assert load_applet_checksums(path) == {"applet.js": "a" * 64, "lib/x.js": "b" * 64}


def test_an_empty_checksum_manifest_is_rejected(tmp_path):
    path = tmp_path / "SHA256SUMS"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no checksums"):
        load_applet_checksums(path)


def test_a_malformed_checksum_line_is_rejected(tmp_path):
    path = tmp_path / "SHA256SUMS"
    path.write_text("garbage\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed checksum line"):
        load_applet_checksums(path)


def test_the_cli_reports_failures_and_exits_non_zero(monkeypatch, capsys, tmp_path):
    from omnitensor import acceptance_cli

    monkeypatch.setattr(
        acceptance_cli,
        "build_default_report",
        lambda **_kwargs: InstallationReport(
            (Check("service", True, "active"), Check("control", False, "no reply"))
        ),
    )

    code = main(["--snapshot", str(tmp_path / "state.json")])

    assert code == 1
    output = capsys.readouterr().out
    assert "PASS  service: active" in output
    assert "FAIL  control: no reply" in output


def test_the_cli_exits_zero_when_everything_passes(monkeypatch, capsys, tmp_path):
    from omnitensor import acceptance_cli

    monkeypatch.setattr(
        acceptance_cli,
        "build_default_report",
        lambda **_kwargs: InstallationReport((Check("service", True, "active"),)),
    )

    assert main(["--snapshot", str(tmp_path / "state.json")]) == 0
    assert "PASS  service: active" in capsys.readouterr().out


def test_the_socket_probe_accepts_a_socket_path_override(tmp_path):
    probe = SocketApplyCommandProbe(socket_path=tmp_path / "control.sock")
    assert probe._socket_path == tmp_path / "control.sock"


def test_the_socket_probe_retries_transient_service_startup_errors():
    attempts = []

    async def caller(text):
        attempts.append(text)
        if len(attempts) < 3:
            raise ConnectionRefusedError("service is starting")
        return acknowledgement()

    probe = SocketApplyCommandProbe(
        timeout_s=1,
        retry_interval_s=0,
        caller=caller,
    )

    assert probe.apply_command("not-json") == acknowledgement()
    assert attempts == ["not-json", "not-json", "not-json"]


@pytest.mark.parametrize(
    ("timeout_s", "retry_interval_s"),
    [(0, 0.25), (-1, 0.25), (30, -0.1)],
)
def test_the_socket_probe_rejects_invalid_retry_timing(timeout_s, retry_interval_s):
    with pytest.raises(ValueError, match="timing"):
        SocketApplyCommandProbe(
            timeout_s=timeout_s,
            retry_interval_s=retry_interval_s,
        )


def test_a_snapshot_read_a_moment_after_it_was_written_is_not_negative(tmp_path, fake_nodes):
    """Publisher and verifier read the same clock microseconds apart."""
    path = snapshot_file(tmp_path, fake_nodes, generated_at_ms=1_000_100)

    check = check_snapshot(path, clock_ms=lambda: 1_000_000, max_age_ms=30_000)

    assert check.ok is True
    assert "0 ms old" in check.detail
    assert "-100 ms" not in check.detail


def test_a_snapshot_stamped_in_the_future_fails_rather_than_reading_as_fresh(tmp_path, fake_nodes):
    """A future timestamp would otherwise pass the staleness check forever."""
    path = snapshot_file(tmp_path, fake_nodes, generated_at_ms=2_000_000)

    check = check_snapshot(path, clock_ms=lambda: 1_000_000, max_age_ms=30_000)

    assert check.ok is False
    assert "in the future" in check.detail


def test_an_install_with_no_accelerator_runtime_fails_the_report():
    """The whole report passing while nothing can execute is the worst state."""
    from omnitensor.acceptance_checks import check_backends

    check = check_backends((("gpu", "a_runtime_that_is_not_installed", "install [gpu]"),))

    assert check.ok is False
    assert "no accelerator runtime is importable" in check.detail
    assert "install [gpu]" in check.detail


def test_an_available_runtime_is_named_rather_than_merely_counted():
    from omnitensor.acceptance_checks import check_backends

    check = check_backends((("gpu", "json", "install [gpu]"),))

    assert check.ok is True
    assert "gpu:json" in check.detail


def test_a_broken_distribution_is_not_counted_as_installed(monkeypatch):
    from omnitensor import acceptance_checks

    def explode(name):
        raise ValueError("broken distribution metadata")

    monkeypatch.setattr("importlib.util.find_spec", explode)

    assert acceptance_checks.check_backends((("gpu", "ncnn", "install [gpu]"),)).ok is False


def test_no_backend_entry_names_the_cpu():
    """A CPU-only runtime is not a backend here, by design."""
    from omnitensor.acceptance_checks import BACKEND_RUNTIMES

    assert "cpu" not in {backend for backend, _module, _remedy in BACKEND_RUNTIMES}


def test_every_shipped_schema_is_one_the_install_check_requires():
    """A check that lists its own expectations falls behind them.

    ``runtime-contract.schema.json`` shipped, was resolvable, and answered on
    the bus while this check still reported eleven schemas — so an install
    missing it would have passed.
    """
    from omnitensor.acceptance_checks import REQUIRED_SCHEMAS
    from omnitensor.registry import schema_names

    assert sorted(REQUIRED_SCHEMAS) == sorted(schema_names())


def test_a_runtime_the_executor_refuses_is_not_reported_as_usable():
    """The check used to ask the import system a question only the executor
    can answer.

    A plain ``onnxruntime`` wheel ships ``CPUExecutionProvider`` only, and
    ``executors/gpu.py`` refuses it by design — there is no CPU backend here.
    Importability reported the GPU lane available while dispatch answered
    ``runtime-unusable`` for the same install, so the acceptance gate told an
    operator the opposite of what the runtime would do.
    """
    from omnitensor.acceptance_checks import check_backends

    runtimes = (("gpu", "onnxruntime", "install a vendor extra"),)
    check = check_backends(runtimes)

    assert check.ok is False
    assert "no installed accelerator runtime is usable" in check.detail
    assert "onnxruntime" in check.detail
    assert "provider" in check.detail, "the executor's own reason is the remedy"


def test_an_absent_device_is_an_install_that_is_waiting_not_one_that_is_wrong():
    """A Coral that is not plugged in does not make tflite-runtime unusable."""
    from omnitensor.acceptance_probes import UNUSABLE, USABLE, runtime_state

    state, reason = runtime_state("tflite_runtime")
    assert state != UNUSABLE or reason == "tflite-runtime is not installed"
    assert runtime_state("not-a-runtime") == (USABLE, "")


def test_a_runtime_nothing_can_import_still_reports_its_remedy():
    from omnitensor.acceptance_checks import check_backends

    check = check_backends((("npu", "no_such_module", "install the [npu] extra"),))

    assert check.ok is False
    assert "no accelerator runtime is importable" in check.detail
    assert "install the [npu] extra" in check.detail


class _FakeLane:
    """An executor that answers its availability without touching a device."""

    def __init__(self, availability):
        self._availability = availability

    def availability(self):
        return self._availability


def test_the_usable_lane_is_the_one_that_serves_jobs(monkeypatch):
    """OMNI-0704: the check and dispatch must agree about every lane.

    This used to ask the real executors, so a plain run enumerated Vulkan
    through ncnn on every card, the display GPU included. Each lane now answers
    from a fake, one of every kind of availability, and no device is opened.
    """
    from omnitensor import acceptance_probes
    from omnitensor.acceptance_checks import BACKEND_RUNTIMES
    from omnitensor.acceptance_probes import DEVICE_MISSING, UNUSABLE, USABLE, runtime_state
    from omnitensor.executors.base import DEVICE_ABSENT, Availability

    answers = {
        "ncnn": Availability(False, "no Vulkan device can run this", "runtime-broken"),
        "onnxruntime": Availability(True),
        "openvino": Availability(False, "no NPU is plugged in", DEVICE_ABSENT),
        "tflite_runtime": Availability(False, "the delegate failed to load", "delegate-failed"),
    }
    monkeypatch.setattr(
        acceptance_probes, "_executor_for", lambda module: _FakeLane(answers[module])
    )

    states = {module: runtime_state(module) for _backend, module, _remedy in BACKEND_RUNTIMES}

    assert states == {
        "ncnn": (UNUSABLE, "no Vulkan device can run this"),
        "onnxruntime": (USABLE, ""),
        "openvino": (DEVICE_MISSING, "no NPU is plugged in"),
        "tflite_runtime": (UNUSABLE, "the delegate failed to load"),
    }
    for state, reason in states.values():
        if state == UNUSABLE:
            assert reason and reason != DEVICE_ABSENT


def test_a_directory_with_no_applet_in_it_is_a_broken_payload(tmp_path):
    from omnitensor.acceptance_checks import check_applet_contract

    snapshot = tmp_path / "state.json"
    snapshot.write_text("{}", encoding="utf-8")
    empty = tmp_path / "applet"
    empty.mkdir()

    check = check_applet_contract(empty, snapshot)

    assert check.ok is False
    assert "no applet is installed" in check.detail


def _helper_applet(root: Path, state_path: str) -> Path:
    """The current payload shape: an applet, a setting, and no schema mirror."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "applet.js").write_text("// helper\n", encoding="utf-8")
    (root / "settings-schema.json").write_text(
        json.dumps({"runtime-state-path": {"type": "entry", "default": state_path}}),
        encoding="utf-8",
    )
    return root


def _published(snapshot: Path) -> Path:
    snapshot.write_text(
        json.dumps(
            {
                "version": 1,
                "generatedAt": 1_700_000_000_000,
                "devices": [],
                "metrics": {"queueDepth": 0, "runningProfiles": 0},
                "profiles": {},
                "alerts": [],
            }
        ),
        encoding="utf-8",
    )
    return snapshot


def test_a_panel_that_ships_no_schema_is_checked_on_what_it_actually_reads(tmp_path):
    """The helper carries no mirror; the client validates the document."""
    from omnitensor.acceptance_checks import check_applet_contract

    snapshot = _published(tmp_path / "state.json")
    root = _helper_applet(tmp_path / "applet", str(snapshot))

    check = check_applet_contract(root, snapshot)

    assert check.ok is True
    assert "reads the snapshot this service publishes" in check.detail


def test_a_schema_beside_the_panel_is_not_a_contract_the_check_reads(tmp_path):
    """The panel ships no schema, so a stray file there decides nothing."""
    from omnitensor.acceptance_checks import check_applet_contract

    snapshot = _published(tmp_path / "state.json")
    root = _helper_applet(tmp_path / "applet", str(snapshot))
    (root / "runtime-snapshot.schema.json").write_text(
        json.dumps({"type": "object", "additionalProperties": False}), encoding="utf-8"
    )

    check = check_applet_contract(root, snapshot)

    assert check.ok is True
    assert "installed panel reads" in check.detail


def test_a_snapshot_missing_what_the_panel_draws_is_named(tmp_path):
    from omnitensor.acceptance_checks import check_applet_contract

    snapshot = tmp_path / "state.json"
    snapshot.write_text(json.dumps({"version": 1}), encoding="utf-8")
    root = _helper_applet(tmp_path / "applet", str(snapshot))

    check = check_applet_contract(root, snapshot)

    assert check.ok is False
    assert "omits what the panel reads" in check.detail
    assert "devices" in check.detail


def test_a_panel_pointed_at_another_file_is_named_rather_than_read_as_a_dead_service(tmp_path):
    """Both sides name the path independently, so a mismatch is silent."""
    from omnitensor.acceptance_checks import check_applet_contract

    snapshot = _published(tmp_path / "state.json")
    root = _helper_applet(tmp_path / "applet", str(tmp_path / "somewhere-else.json"))

    check = check_applet_contract(root, snapshot)

    assert check.ok is False
    assert "set the same path on both sides" in check.detail


def test_an_unreadable_pair_is_reported_rather_than_raised(tmp_path):
    from omnitensor.acceptance_checks import check_applet_contract

    root = _helper_applet(tmp_path / "applet", str(tmp_path / "absent.json"))
    check = check_applet_contract(root, tmp_path / "absent.json")

    assert check.ok is False
    assert "could not compare contracts" in check.detail


@pytest.mark.live_runtime
def test_the_installed_applet_reads_what_this_service_publishes():
    """The real pair on this host, which is the only place the order matters."""
    from omnitensor.acceptance_checks import check_applet_contract
    from omnitensor.acceptance_cli import DEFAULT_APPLET_ROOT

    root = Path(DEFAULT_APPLET_ROOT).expanduser()
    snapshot = Path("~/.local/state/xpu-workload-manager/state.json").expanduser()
    if not root.is_dir() or not snapshot.is_file():
        pytest.skip("no applet and snapshot pair is installed on this host")

    assert check_applet_contract(root, snapshot).ok is True


def test_a_lane_with_no_hardware_passes_but_is_not_called_usable(monkeypatch):
    """OMNI-0450: the report promised a lane that refuses the first job."""
    from omnitensor import acceptance_checks as checks
    from omnitensor.acceptance_checks import check_backends
    from omnitensor.acceptance_probes import DEVICE_MISSING, USABLE

    # Two importable stand-ins, so the probe reaches the state check at all.
    states = {"io": (DEVICE_MISSING, "no Coral is present"), "json": (USABLE, "")}
    monkeypatch.setattr(checks, "runtime_state", lambda module: states[module])

    waiting = check_backends((("tpu", "io", "plug in a Coral"),))
    assert waiting.ok is True
    assert "usable" not in waiting.detail
    assert "waiting for hardware: tpu:io (no Coral is present)" in waiting.detail

    both = check_backends((("tpu", "io", "plug in a Coral"), ("gpu", "json", "unused")))
    assert both.ok is True
    assert "accelerator runtimes usable: gpu:json" in both.detail
    assert "waiting for hardware: tpu:io" in both.detail


@pytest.mark.parametrize(
    "matched,age,expected", [(True, 300_000, True), (False, 1, False), (True, -60_000, False)]
)
def test_omni_0478_install_check_verifies_the_live_publisher(
    tmp_path, fake_nodes, matched, age, expected
):
    path = snapshot_file(tmp_path, fake_nodes, generated_at_ms=1_000_000)
    document = json.loads(path.read_text())
    token = "b" * 32
    document["publisherInstance"] = token
    path.write_text(json.dumps(document))
    asked = []

    def confirm(identity):
        asked.append(identity)
        return matched

    check = check_snapshot(path, clock_ms=lambda: 1_000_000 + age, confirm_publisher=confirm)
    assert check.ok is expected
    assert asked == ([] if age < 0 else [token])


@pytest.mark.parametrize(
    "response,confirmed", [("same", True), ("other", False), ("missing", False), ("invalid", False)]
)
def test_publisher_probe_validates_reply_and_correlation(monkeypatch, response, confirmed):
    from omnitensor import socket_transport
    from omnitensor.acceptance_probes import confirm_snapshot_publisher
    from omnitensor.contract import capabilities_document_text

    async def call(method, *, timeout_s):
        assert (method, timeout_s) == ("describe-capabilities", 2)
        if response == "missing":
            raise socket_transport.ControlSocketError("connect-failed", "offline")
        if response == "invalid":
            return {"publisherInstance": "a" * 32}
        token = ("a" if response == "same" else "b") * 32
        return json.loads(capabilities_document_text(token))

    monkeypatch.setattr(socket_transport, "call_control", call)
    assert confirm_snapshot_publisher("a" * 32) is confirmed
