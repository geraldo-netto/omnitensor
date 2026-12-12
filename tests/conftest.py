from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from hypothesis import HealthCheck, settings

from omnitensor.discovery import DiscoveryPaths
from omnitensor.kernel_telemetry import KernelAggregate, KernelTelemetryState

# Deterministic, faster hypothesis runs under mutation testing so kills are
# reproducible and the mutmut wall clock stays bounded.
settings.register_profile(
    "mutmut",
    deadline=None,
    derandomize=True,
    max_examples=20,
    suppress_health_check=list(HealthCheck),
)
if os.environ.get("MUTANT_UNDER_TEST"):
    settings.load_profile("mutmut")


@pytest.fixture
def fake_nodes(tmp_path: Path) -> DiscoveryPaths:
    dev = tmp_path / "dev"
    sys = tmp_path / "sys"
    dev.mkdir()
    sys.mkdir()
    return DiscoveryPaths(dev=dev, sys=sys)


def add_pcie_tpu(paths: DiscoveryPaths, index: int = 0) -> None:
    (paths.dev / f"apex_{index}").touch()


def add_usb_tpu(paths: DiscoveryPaths, vendor: str = "18d1", product: str = "9302") -> None:
    device = paths.sys / "bus/usb/devices/1-1"
    device.mkdir(parents=True)
    (device / "idVendor").write_text(f"{vendor}\n")
    (device / "idProduct").write_text(f"{product}\n")


def add_npu(paths: DiscoveryPaths, index: int = 0, vendor: str | None = "0x8086") -> None:
    (paths.dev / "accel").mkdir(exist_ok=True)
    (paths.dev / f"accel/accel{index}").touch()
    if vendor is not None:
        vendor_dir = paths.sys / f"class/accel/accel{index}/device"
        vendor_dir.mkdir(parents=True)
        (vendor_dir / "vendor").write_text(f"{vendor}\n")


def add_gpu(
    paths: DiscoveryPaths,
    node: int = 128,
    vendor: str | None = "0x10de",
    device: str = "0x1234",
) -> None:
    (paths.dev / "dri").mkdir(exist_ok=True)
    (paths.dev / f"dri/renderD{node}").touch()
    if vendor is not None:
        vendor_dir = paths.sys / f"class/drm/renderD{node}/device"
        vendor_dir.mkdir(parents=True)
        (vendor_dir / "vendor").write_text(f"{vendor}\n")
        (vendor_dir / "device").write_text(f"{device}\n")


def add_display(
    paths: DiscoveryPaths,
    node: int,
    *,
    boot_vga: str | None = None,
    connectors: dict[str, str] | None = None,
    card: int | None = None,
) -> None:
    """Give a render node's card the sysfs a display-driving card has.

    ``connectors`` maps a connector name to its kernel status, as
    ``card1-HDMI-A-1/status`` reads (``connected``, ``disconnected``).
    """
    device = paths.sys / f"class/drm/renderD{node}/device"
    device.mkdir(parents=True, exist_ok=True)
    if boot_vga is not None:
        (device / "boot_vga").write_text(f"{boot_vga}\n")
    card_name = f"card{node - 128 if card is None else card}"
    for connector, status in (connectors or {}).items():
        entry = device / "drm" / card_name / f"{card_name}-{connector}"
        entry.mkdir(parents=True)
        (entry / "status").write_text(f"{status}\n")


def snapshot_blocks(**overrides) -> dict:
    """Every block ``build_snapshot`` requires, as an unconfigured idle runtime
    publishes them: no roots, no telemetry helper, no plugin, no policy yet.

    The schema requires all five, so a test that only cares about one of them
    overrides that one and takes the rest from here.
    """
    blocks = {
        "plugin_telemetry": [],
        "inputs": {"roots": [], "maxBytes": 0},
        "selected_files": {"roots": [], "maxBytes": 0},
        "kernel_telemetry": KernelAggregate(KernelTelemetryState.HELPER_ABSENT).document(),
        "policy": {"revision": 0, "paused": False, "runtimePluginSlots": 4, "profiles": {}},
    }
    blocks.update(overrides)
    return blocks


def sample_manifest(workload_id: str = "sample-workload", **requirement_overrides) -> dict:
    requirements = {
        "runtimeApi": 1,
        "accelerator": "tpu",
        "acceleratorPreference": ["tpu", "npu", "gpu"],
        "minimumDevices": 1,
        "model": None,
    }
    requirements.update(requirement_overrides)
    model = requirements.get("model")
    return {
        "manifestVersion": 2,
        "id": workload_id,
        "version": "1.0.0",
        "capabilities": ["classify"],
        "requirements": requirements,
        "ui": {
            "title": "Sample workload",
            "group": "Examples",
            "description": "Classifies bounded sample inputs",
            "icon": "applications-science-symbolic",
            "order": 10,
        },
        "defaults": {"enabled": True, "weight": 2},
        "pipeline": {"hostResponsibilities": ["Decode bounded inputs"]},
        "acceptance": [],
        "plugin": {
            "entryPoint": workload_id,
            "protocol": {"minimum": 1, "maximum": 1, "capabilities": []},
            "schemas": {
                name: {"type": "object", "additionalProperties": False}
                for name in ("configuration", "input", "output")
            },
            "triggers": ["manual"],
            # A bundled profile declares the model it routes to as its artifact.
            "artifacts": [
                {
                    **{key: model[key] for key in ("id", "version", "format", "sha256")},
                    "selectable": True,
                }
            ]
            if isinstance(model, dict) and model.get("sha256")
            else [],
            "permissions": [],
        },
    }


def sample_plugin_manifest(workload_id: str = "sample-plugin") -> dict:
    manifest = sample_manifest(workload_id)
    manifest["plugin"] = {
        "entryPoint": workload_id,
        "protocol": {
            "minimum": 1,
            "maximum": 1,
            "capabilities": ["cancel", "health"],
        },
        "schemas": {
            "configuration": {"type": "object", "additionalProperties": False},
            "input": {"type": "object", "additionalProperties": False},
            "output": {"type": "object", "additionalProperties": False},
        },
        "triggers": ["manual"],
        "artifacts": [],
        "permissions": [],
    }
    return manifest


def write_workload(root: Path, manifest: dict) -> None:
    directory = root / manifest["id"]
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text(json.dumps(manifest))


def pytest_addoption(parser):
    """Rewrite the reviewed workload prompts instead of asserting against them.

    A golden file is only worth having if updating it is deliberate, so this
    is a flag somebody types and a diff they then read — never something a
    failing run does for itself.
    """
    parser.addoption(
        "--update-workload-prompts",
        action="store_true",
        help="rewrite tests/golden/workload-prompts from the current tasks",
    )


#: Opt-ins a person sets on purpose; they name no location, so they survive.
_KEPT_OPT_INS = frozenset({"OMNITENSOR_E2E", "OMNITENSOR_NUMERIC_GPU"})
#: Where a running service keeps its socket, state, policy, grants and models,
#: and where every default under ``omnitensor.paths`` expands from.
_HOME_VARIABLES = {
    "HOME": "home",
    "XDG_RUNTIME_DIR": "run",
    "XDG_STATE_HOME": "state",
    "XDG_DATA_HOME": "data",
    "XDG_CONFIG_HOME": "config",
    "XDG_CACHE_HOME": "cache",
}


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "live_runtime: reads the running service or what is installed for it; "
        "isolated like every other test unless OMNITENSOR_E2E=1",
    )


@pytest.fixture(autouse=True)
def isolated_runtime_paths(request, tmp_path_factory, monkeypatch) -> Path | None:
    """Give every test a home, runtime directory and XDG roots of its own.

    OMNI-0698: the codec benchmark's test sent `describe-plugins` to the
    running service's control socket and read its state file, because the
    socket defaults to `$XDG_RUNTIME_DIR/omnitensor/control.sock`, every
    location in `omnitensor.paths` expands `~`, and nothing here moved either.
    A default nobody in a test passed now resolves under a temporary
    directory, and every `OMNITENSOR_*` variable a shell exported is dropped,
    so a plain pytest run cannot reach the live runtime by accident.

    The one way past it is deliberate twice over: a test marked
    `live_runtime`, run with `OMNITENSOR_E2E=1`.
    """
    if request.node.get_closest_marker("live_runtime") and os.environ.get("OMNITENSOR_E2E") == "1":
        return None
    root = tmp_path_factory.mktemp("isolated-home")
    for variable, name in _HOME_VARIABLES.items():
        directory = root / name
        directory.mkdir(mode=0o700)
        monkeypatch.setenv(variable, str(directory))
    for variable in list(os.environ):
        if variable.startswith("OMNITENSOR_") and variable not in _KEPT_OPT_INS:
            monkeypatch.delenv(variable)
    return root
