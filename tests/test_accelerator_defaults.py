"""A default device per accelerator kind, set from a client (OMNI-0684).

The default GPU was policy; the default NPU and TPU were the unit variables
OMNITENSOR_NPU_DEVICE and OMNITENSOR_TPU_DEVICE, which reordered discovery and
which no client could change. Now each kind has its own default in the policy
store, and an NPU or TPU default decides which detected device that backend's
one executor stands for and which NPU node a plugin worker mounts.

This host has a GPU and nothing else, so every NPU and TPU here is a fake
device node: what is proved is the routing, not a load on real hardware.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from conftest import add_gpu, add_npu, add_pcie_tpu, add_usb_tpu

from omnitensor import composition
from omnitensor.artifact_readiness import plugin_accelerator_devices
from omnitensor.control import CONTROL_VERSION
from omnitensor.discovery import Device, detect_devices
from omnitensor.execution import build_executors
from omnitensor.executors.base import DEVICE_ABSENT


def npu(index: int) -> Device:
    return Device(f"npu-accel{index}", "npu", "Intel NPU", "accel")


def tpu(identity: str) -> Device:
    return Device(identity, "tpu", "Coral", "pcie")


class TestTheExecutorStandsForTheChosenDevice:
    def test_with_no_default_it_is_the_first_detected(self):
        executors = build_executors([npu(0), npu(3), tpu("tpu-pcie-0"), tpu("tpu-usb")])

        assert executors.device_id("npu", None) == "npu-accel0"
        assert executors.device_id("tpu", None) == "tpu-pcie-0"

    def test_a_default_chooses_which_detected_device(self):
        executors = build_executors(
            [npu(0), npu(3), tpu("tpu-pcie-0"), tpu("tpu-usb")],
            defaults={"npu": "npu-accel3", "tpu": "tpu-usb"},
        )

        assert executors.device_id("npu", None) == "npu-accel3"
        assert executors.device_id("tpu", None) == "tpu-usb"
        assert executors.executor_for_device("npu", "npu-accel3") is executors["npu"]
        assert executors.executor_for_device("npu", "npu-accel0") is None

    def test_a_default_that_is_not_detected_leaves_the_backend_unavailable(self):
        """Never another NPU standing in for the one a person chose."""
        executors = build_executors([npu(0)], defaults={"npu": "npu-accel9"})

        status = executors["npu"].availability()

        assert (status.available, status.code) == (False, DEVICE_ABSENT)
        assert status.reason == "Selected NPU npu-accel9 is unavailable"
        assert executors.device_id("npu", None) is None

    def test_a_rebuild_keeps_the_executor_when_nothing_moved_and_replaces_it_when_it_did(self):
        devices = [npu(0), npu(3)]
        first = build_executors(devices, defaults={"npu": "npu-accel3"})

        same = build_executors(
            devices,
            defaults={"npu": "npu-accel3"},
            previous_devices=devices,
            previous_executors=first,
        )
        moved = build_executors(
            devices,
            defaults={"npu": "npu-accel0"},
            previous_devices=devices,
            previous_executors=same,
        )
        missing = build_executors(
            devices,
            defaults={"npu": "npu-accel9"},
            previous_devices=devices,
            previous_executors=moved,
        )
        back = build_executors(devices, previous_devices=devices, previous_executors=missing)

        assert same["npu"] is first["npu"]
        assert moved["npu"] is not same["npu"]
        assert moved.device_id("npu", None) == "npu-accel0"
        assert missing["npu"].availability().code == DEVICE_ABSENT
        # Back to the runtime's own choice: a usable executor again, not the
        # stand-in that said the chosen one was missing.
        assert back["npu"] is not missing["npu"]
        assert back.device_id("npu", None) == "npu-accel0"

    def test_a_gpu_default_does_not_rebind_the_gpu_alias(self):
        """GPUs are bound one executor per card and chosen per job."""
        gpu = Device("gpu-renderD128", "gpu", "GPU", "dri")
        executors = build_executors([gpu], defaults={"gpu": "gpu-renderD128"})

        assert executors["gpu"] is executors.device_executors["gpu-renderD128"]


class TestAPluginWorkerMountsTheChosenNpu:
    def test_the_first_npu_without_a_choice(self):
        assert plugin_accelerator_devices([npu(0), npu(3)]) == {"npu": Path("/dev/accel/accel0")}

    def test_the_chosen_npu(self):
        chosen = plugin_accelerator_devices([npu(0), npu(3)], {"npu": "npu-accel3"})

        assert chosen == {"npu": Path("/dev/accel/accel3")}

    def test_no_npu_when_the_chosen_one_is_gone(self):
        assert plugin_accelerator_devices([npu(0)], {"npu": "npu-accel3"}) == {}


def _service(fake_nodes, tmp_path):
    workloads = tmp_path / "workloads"
    workloads.mkdir(exist_ok=True)
    return composition.build_service(
        snapshot_path=tmp_path / "state/runtime-snapshot.json",
        policy_path=tmp_path / "state/policy.json",
        workloads_path=workloads,
        discovery_paths=fake_nodes,
    )


def _set_default(service, kind, device_id, revision):
    return json.loads(
        asyncio.run(
            service.control.apply_command_text(
                json.dumps(
                    {
                        "version": CONTROL_VERSION,
                        "id": f"default-{kind}-{revision}",
                        "issuedAt": 1,
                        "expectedRevision": revision,
                        "operation": "set-default-device",
                        "profileId": None,
                        "value": {"kind": kind, "deviceId": device_id},
                    }
                )
            )
        )
    )


class Users:
    """A plugin runtime that says which plugins mount which kind."""

    def __init__(self, using):
        self.using = using

    def plugins_using_accelerator(self, kind):
        return self.using.get(kind, ())


class TestTheServiceFollowsAChangedDefault:
    def test_every_detected_npu_and_tpu_is_published_and_choosable(self, fake_nodes, tmp_path):
        add_gpu(fake_nodes, node=128)
        add_npu(fake_nodes, index=0)
        add_npu(fake_nodes, index=3)
        add_pcie_tpu(fake_nodes, index=0)
        add_usb_tpu(fake_nodes)
        service = _service(fake_nodes, tmp_path)

        assert [device.id for device in detect_devices(fake_nodes)] == [
            "gpu-renderD128",
            "npu-accel0",
            "npu-accel3",
            "tpu-pcie-0",
            "tpu-usb",
        ]
        npu_reply = _set_default(service, "npu", "npu-accel3", 0)
        tpu_reply = _set_default(service, "tpu", "tpu-usb", 1)

        assert npu_reply["status"] == "applied", npu_reply
        assert tpu_reply["portfolio"]["defaultDevices"] == {
            "npu": "npu-accel3",
            "tpu": "tpu-usb",
        }
        assert service._executors.device_id("npu", None) == "npu-accel3"
        assert service._executors.device_id("tpu", None) == "tpu-usb"
        assert service._device_identity("any-profile", "npu") == "npu-accel3"
        assert service._plugin_runtime._accelerator_devices("any-profile") == {
            "gpu": Path("/dev/dri/renderD128"),
            "npu": Path("/dev/accel/accel3"),
        }

    def test_a_default_for_a_kind_that_is_not_detected_is_refused(self, fake_nodes, tmp_path):
        add_gpu(fake_nodes, node=128)
        service = _service(fake_nodes, tmp_path)

        reply = _set_default(service, "npu", "npu-accel0", 0)

        assert reply["status"] == "rejected"
        assert reply["message"] == "NPU device is unavailable: npu-accel0"

    def test_a_changed_npu_default_replaces_only_the_workers_that_mount_an_npu(
        self, fake_nodes, tmp_path
    ):
        add_npu(fake_nodes, index=0)
        add_npu(fake_nodes, index=3)
        service = _service(fake_nodes, tmp_path)
        service._plugin_ids = lambda: frozenset({"reads-npu", "reads-gpu"})
        service._plugin_runtime = Users({"npu": ("reads-npu",), "gpu": ("reads-gpu",)})
        reloaded = []
        service._schedule_plugin_reload = lambda profiles=None: reloaded.append(set(profiles))

        service.control.state.default_devices["npu"] = "npu-accel3"
        service._policy_changed()
        service._policy_changed()

        assert reloaded == [{"reads-npu"}]
        assert service._executors.device_id("npu", None) == "npu-accel3"

    def test_a_changed_tpu_default_replaces_no_worker_that_mounts_none(self, fake_nodes, tmp_path):
        add_pcie_tpu(fake_nodes, index=0)
        add_pcie_tpu(fake_nodes, index=1)
        service = _service(fake_nodes, tmp_path)
        service._plugin_ids = lambda: frozenset({"reads-gpu"})
        service._plugin_runtime = Users({"gpu": ("reads-gpu",)})
        reloaded = []
        service._schedule_plugin_reload = lambda profiles=None: reloaded.append(set(profiles))

        service.control.state.default_devices["tpu"] = "tpu-pcie-1"
        service._policy_changed()

        assert reloaded == []
        assert service._executors.device_id("tpu", None) == "tpu-pcie-1"

    def test_a_runtime_that_cannot_say_who_mounts_what_replaces_every_worker(
        self, fake_nodes, tmp_path
    ):
        add_npu(fake_nodes, index=0)
        add_npu(fake_nodes, index=3)
        service = _service(fake_nodes, tmp_path)
        service._plugin_ids = lambda: frozenset({"one", "two"})
        service._plugin_runtime = object()
        reloaded = []
        service._schedule_plugin_reload = lambda profiles=None: reloaded.append(set(profiles))

        service.control.state.default_devices["npu"] = "npu-accel3"
        service._policy_changed()

        assert reloaded == [{"one", "two"}]

    def test_the_plugin_runtime_names_the_plugins_that_declare_a_kind(self, tmp_path):
        from omnitensor.plugins.discovery import PluginSource  # noqa: PLC0415
        from omnitensor.plugins.identity import PluginCatalog, ResolvedPlugin  # noqa: PLC0415
        from omnitensor.plugins.loading import (  # noqa: PLC0415
            InstalledPluginRuntime,
            InstalledPluginSnapshot,
        )

        def plugin(identifier, permissions, source=PluginSource.EXTERNAL):
            manifest = {"plugin": {"permissions": list(permissions)}}
            return ResolvedPlugin(
                identifier, "1.0.0", source, "dist", "1.0.0", identifier, "m:f", None, manifest
            )

        runtime = InstalledPluginRuntime(tmp_path)
        runtime._snapshot = InstalledPluginSnapshot(
            PluginCatalog(
                (
                    plugin("reads-npu", ["accelerator:npu", "accelerator:gpu"]),
                    plugin("reads-gpu", ["accelerator:gpu"]),
                    plugin("bundled", ["accelerator:npu"], PluginSource.BUNDLED),
                ),
                (),
            ),
            (),
        )

        assert runtime.plugins_using_accelerator("npu") == {"reads-npu"}
        assert runtime.plugins_using_accelerator("gpu") == {"reads-npu", "reads-gpu"}
        assert runtime.plugins_using_accelerator("tpu") == frozenset()
