"""The policy this runtime enforces, published where a client can read it.

The snapshot told a client everything except the one thing a client changes.
So the desktop client kept its own copy of enabled, weight and device — and
two stores for one fact drift: on the desk this was written for, one profile
was weight 2 in the store the scheduler obeys and weight 1 in the copy the
window drew, at the same moment.

Publishing it from the store that answers `apply-command` makes that
impossible by construction rather than by discipline. The revision travels with
it for a second reason: a client that has read a snapshot never has to guess
what to send as `expectedRevision`, which is what a cold client used to do.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from conftest import (
    add_gpu,
    add_npu,
    add_pcie_tpu,
    sample_manifest,
    snapshot_blocks,
    write_workload,
)

from omnitensor import composition
from omnitensor.discovery import Device
from omnitensor.plugin_admission import DEFAULT_MAX_CONCURRENT
from omnitensor.registry import validate_document
from omnitensor.snapshot import build_snapshot
from omnitensor.state import PolicyState, ProfilePolicy

PROFILE = "sample-workload"


def device():
    return Device(id="tpu-pcie-0", backend="tpu", name="Coral PCIe Edge TPU", kind="pcie")


def service(fake_nodes, tmp_path):
    workloads_root = tmp_path / "workloads"
    workloads_root.mkdir(exist_ok=True)
    write_workload(workloads_root, sample_manifest())
    return composition.build_service(
        snapshot_path=tmp_path / "state/runtime-snapshot.json",
        policy_path=tmp_path / "state/policy.json",
        workloads_path=workloads_root,
        discovery_paths=fake_nodes,
    )


def published(fake_nodes, tmp_path, command=None):
    """One published snapshot, after optionally applying one command."""

    async def scenario():
        add_pcie_tpu(fake_nodes)
        add_npu(fake_nodes)
        built = service(fake_nodes, tmp_path)
        built._scheduler.start()
        if command is not None:
            reply = await built.control.apply_command_text(json.dumps(command))
            assert json.loads(reply)["status"] == "applied", reply
        snapshot = built.publish_once()
        await built._scheduler.stop()
        return snapshot, built.control.state

    return asyncio.run(scenario())


def command(operation, profile_id=None, value=None, revision=0):
    return {
        "version": 2,
        "id": f"test-{operation}",
        "issuedAt": 1_700_000_000_000,
        "expectedRevision": revision,
        "operation": operation,
        "profileId": profile_id,
        "value": value,
    }


class TestTheDocument:
    def test_a_state_publishes_its_revision_pause_and_every_profile(self):
        state = PolicyState(
            paused=True,
            profiles={
                PROFILE: ProfilePolicy(enabled=False, weight=3),
                "hardware-health": ProfilePolicy(enabled=True, weight=1),
            },
            device_choices={PROFILE: "gpu-renderD128"},
            revision=7,
        )

        assert state.snapshot_document() == {
            "revision": 7,
            "paused": True,
            "runtimePluginSlots": DEFAULT_MAX_CONCURRENT,
            "profiles": {
                "hardware-health": {"enabled": True, "weight": 1},
                PROFILE: {
                    "enabled": False,
                    "weight": 3,
                    "deviceId": "gpu-renderD128",
                },
            },
        }

    def test_the_device_sits_on_the_profile_it_belongs_to(self):
        """A client draws one row per profile, so the choice travels on the row
        rather than in a second map it would have to join."""
        state = PolicyState(
            profiles={"a": ProfilePolicy(enabled=True, weight=1)},
            device_choices={"a": "gpu-renderD129"},
        )

        assert state.snapshot_document()["profiles"]["a"]["deviceId"] == "gpu-renderD129"

    def test_a_profile_nobody_pinned_carries_no_device(self):
        """Absent means the runtime chooses, which is not the same as a client
        having chosen the runtime's current pick."""
        state = PolicyState(profiles={"a": ProfilePolicy(enabled=True, weight=1)})

        assert "deviceId" not in state.snapshot_document()["profiles"]["a"]

    def test_a_chosen_default_device_is_published_beside_the_pause(self):
        state = PolicyState(
            default_devices={"npu": "npu-accel3", "gpu": "gpu-renderD128"}, revision=2
        )

        assert state.snapshot_document() == {
            "revision": 2,
            "paused": False,
            "runtimePluginSlots": DEFAULT_MAX_CONCURRENT,
            "profiles": {},
            "defaultDevices": {"gpu": "gpu-renderD128", "npu": "npu-accel3"},
        }
        assert state.portfolio()["defaultDevices"] == {
            "gpu": "gpu-renderD128",
            "npu": "npu-accel3",
        }

    def test_chosen_plugin_slots_are_published_beside_the_pause(self):
        state = PolicyState(plugin_slots=2, revision=3)

        assert state.snapshot_document() == {
            "revision": 3,
            "paused": False,
            "runtimePluginSlots": DEFAULT_MAX_CONCURRENT,
            "profiles": {},
            "pluginSlots": 2,
        }
        assert state.portfolio()["pluginSlots"] == 2
        assert "pluginSlots" not in PolicyState().snapshot_document()
        assert PolicyState().portfolio()["pluginSlots"] is None

    def test_the_runtimes_own_width_is_published_whether_or_not_one_was_chosen(self):
        """A client says what handing the choice back comes to (xpuwlm H17)
        without guessing the runtime's width."""
        assert PolicyState().snapshot_document()["runtimePluginSlots"] == DEFAULT_MAX_CONCURRENT
        chosen = PolicyState(plugin_slots=9).snapshot_document()
        assert (chosen["pluginSlots"], chosen["runtimePluginSlots"]) == (9, DEFAULT_MAX_CONCURRENT)

    def test_chosen_plugin_slots_are_published_contract_valid(self, fake_nodes, tmp_path):
        add_gpu(fake_nodes, node=128)
        snapshot, state = published(fake_nodes, tmp_path, command("set-plugin-slots", value=1))

        assert snapshot["policy"]["pluginSlots"] == 1
        assert state.plugin_slots == 1
        assert validate_document("runtime-snapshot.schema.json", snapshot) == []

    def test_omni_0697_a_width_past_the_old_ceiling_is_published_contract_valid(
        self, fake_nodes, tmp_path
    ):
        """The snapshot schema carried `maximum: 32` on both widths; a width
        a person chose above it made the published snapshot invalid."""
        add_gpu(fake_nodes, node=128)
        snapshot, state = published(fake_nodes, tmp_path, command("set-plugin-slots", value=4096))

        assert snapshot["policy"]["pluginSlots"] == 4096
        assert state.plugin_slots == 4096
        assert validate_document("runtime-snapshot.schema.json", snapshot) == []
        snapshot["policy"]["runtimePluginSlots"] = 4096
        assert validate_document("runtime-snapshot.schema.json", snapshot) == []

    def test_a_chosen_gpu_layer_budget_is_published_globally_and_per_profile(self):
        """OMNI-0675: the global budget beside the pause, a profile's own on it."""
        state = PolicyState(
            profiles={"a": ProfilePolicy(enabled=True, weight=1)},
            gpu_layers=20,
            gpu_layer_choices={"a": -1},
            revision=4,
        )

        document = state.snapshot_document()

        assert document["gpuLayers"] == 20
        assert document["profiles"]["a"]["gpuLayers"] == -1
        assert state.portfolio()["gpuLayers"] == 20
        assert state.portfolio()["gpuLayerChoices"] == {"a": -1}

    def test_no_gpu_layer_budget_publishes_no_key(self):
        """Absent means the runtime's own: every layer."""
        state = PolicyState(profiles={"a": ProfilePolicy(enabled=True, weight=1)})

        assert "gpuLayers" not in state.snapshot_document()
        assert "gpuLayers" not in state.snapshot_document()["profiles"]["a"]
        assert state.portfolio()["gpuLayers"] is None
        assert state.portfolio()["gpuLayerChoices"] == {}

    def test_a_chosen_gpu_layer_budget_is_published_contract_valid(self, fake_nodes, tmp_path):
        add_gpu(fake_nodes, node=128)
        snapshot, state = published(fake_nodes, tmp_path, command("set-gpu-layers", value=-1))

        assert snapshot["policy"]["gpuLayers"] == -1
        assert state.gpu_layers == -1
        assert validate_document("runtime-snapshot.schema.json", snapshot) == []

    def test_a_profile_gpu_layer_budget_is_published_contract_valid(self, fake_nodes, tmp_path):
        add_gpu(fake_nodes, node=128)
        snapshot, state = published(
            fake_nodes, tmp_path, command("set-profile-gpu-layers", PROFILE, 12)
        )

        assert snapshot["policy"]["profiles"][PROFILE]["gpuLayers"] == 12
        assert state.gpu_layers_for(PROFILE) == 12
        assert validate_document("runtime-snapshot.schema.json", snapshot) == []

    def test_no_default_device_publishes_no_key(self):
        """Absent means the runtime chooses, the same as on a profile."""
        assert "defaultDevices" not in PolicyState().snapshot_document()
        assert PolicyState().portfolio()["defaultDevices"] == {}


class TestTheContract:
    def test_a_snapshot_carrying_policy_is_contract_valid(self):
        snapshot = build_snapshot(
            devices=[device()],
            metrics={"queueDepth": 0, "runningProfiles": 0},
            profiles={},
            **snapshot_blocks(
                policy={"revision": 3, "paused": False, "runtimePluginSlots": 4, "profiles": {}}
            ),
        )

        assert validate_document("runtime-snapshot.schema.json", snapshot) == []
        assert snapshot["policy"]["revision"] == 3

    def test_a_snapshot_without_policy_is_refused(self):
        """Required: a client renders policy from here, so a snapshot that
        leaves it out cannot be drawn without guessing."""
        snapshot = build_snapshot(
            devices=[device()],
            metrics={"queueDepth": 0, "runningProfiles": 0},
            profiles={},
            **snapshot_blocks(),
        )
        snapshot.pop("policy")

        assert validate_document("runtime-snapshot.schema.json", snapshot) != []

    @pytest.mark.parametrize(
        "policy",
        [
            {"paused": False, "profiles": {}},
            {"revision": 1, "profiles": {}},
            {"revision": 1, "paused": False},
            {"revision": 1, "paused": False, "profiles": {"a": {"enabled": True}}},
            {"revision": 1, "paused": False, "profiles": {"a": {"enabled": True, "weight": 9}}},
            {
                "revision": 1,
                "paused": False,
                "profiles": {"a": {"enabled": True, "weight": 1, "deviceId": "card0"}},
            },
        ],
    )
    def test_a_policy_block_that_says_less_than_the_contract_is_refused(self, policy):
        """A half-published policy is worse than none: a client cannot tell a
        profile it may govern from one the field forgot."""
        snapshot = {
            **build_snapshot(
                devices=[device()],
                metrics={"queueDepth": 0, "runningProfiles": 0},
                profiles={},
                **snapshot_blocks(),
            ),
            "policy": policy,
        }

        assert validate_document("runtime-snapshot.schema.json", snapshot) != []


class TestWhatTheServicePublishes:
    def test_the_published_policy_is_the_store_that_answers_commands(self, fake_nodes, tmp_path):
        """One source by construction. Anything else is the drift this exists
        to remove."""
        snapshot, state = published(fake_nodes, tmp_path)

        assert snapshot["policy"] == state.snapshot_document()

    def test_an_applied_command_is_visible_in_the_next_snapshot(self, fake_nodes, tmp_path):
        snapshot, state = published(
            fake_nodes,
            tmp_path,
            command("set-profile-weight", PROFILE, 4),
        )

        assert snapshot["policy"]["profiles"][PROFILE]["weight"] == 4
        assert snapshot["policy"]["revision"] == state.revision

    def test_a_chosen_default_device_is_published_and_contract_valid(self, fake_nodes, tmp_path):
        """The window that offers the choice reads it back from here."""
        add_gpu(fake_nodes, node=128)
        snapshot, state = published(
            fake_nodes,
            tmp_path,
            command("set-default-device", value={"kind": "gpu", "deviceId": "gpu-renderD128"}),
        )

        assert snapshot["policy"]["defaultDevices"] == {"gpu": "gpu-renderD128"}
        assert state.default_devices == {"gpu": "gpu-renderD128"}
        assert validate_document("runtime-snapshot.schema.json", snapshot) == []

    def test_a_chosen_npu_default_is_published_and_contract_valid(self, fake_nodes, tmp_path):
        """OMNI-0684: a fake NPU, since this host has none; `published` adds one."""
        snapshot, state = published(
            fake_nodes,
            tmp_path,
            command("set-default-device", value={"kind": "npu", "deviceId": "npu-accel0"}),
        )

        assert snapshot["policy"]["defaultDevices"] == {"npu": "npu-accel0"}
        assert state.device_for(PROFILE, "npu") == "npu-accel0"
        assert validate_document("runtime-snapshot.schema.json", snapshot) == []

    def test_pausing_everything_is_published_as_runtime_state(self, fake_nodes, tmp_path):
        """A client that closed does not un-pause a runtime, so the pause has
        to be legible to the next client that opens."""
        snapshot, _state = published(fake_nodes, tmp_path, command("set-paused", value=True))

        assert snapshot["policy"]["paused"] is True

    def test_the_revision_a_client_must_send_next_is_the_one_published(self, fake_nodes, tmp_path):
        """The reason a cold client had to guess, and then retry on the
        rejection its guess earned."""
        snapshot, state = published(
            fake_nodes, tmp_path, command("set-profile-enabled", PROFILE, False)
        )

        assert snapshot["policy"]["revision"] == state.revision
        assert snapshot["policy"]["profiles"][PROFILE]["enabled"] is False


class TestChoosingAModel:
    """A person choosing which model a workload runs.

    The reason this exists: `dictalm2-hebrew-q4-k-m` is installed and
    qualified, `HebrewTranslationRuntime` is written and working, and until the
    receipt could hold more than one model per workload there was no way to ask
    for either. Choosing is intent, so it is a command and a published fact,
    exactly like the card a profile is pinned to.
    """

    def control(self, tmp_path, declared=("qwen3-8b-q4-k-m", "qwen3-4b-q4-k-m")):
        from omnitensor.control import ControlService
        from omnitensor.state import PolicyStore

        store = PolicyStore(
            tmp_path / "policy.json",
            {PROFILE: ProfilePolicy(enabled=True, weight=1)},
        )
        return ControlService(
            store,
            profile_exists=lambda profile_id: profile_id == PROFILE,
            profile_models=lambda profile_id: declared if profile_id == PROFILE else (),
        )

    def apply(self, control, value, revision=0, profile_id=PROFILE):
        text = json.dumps(command("set-profile-model", profile_id, value, revision))
        return json.loads(asyncio.run(control.apply_command_text(text)))

    def test_a_declared_model_is_accepted_and_published(self, tmp_path):
        control = self.control(tmp_path)

        reply = self.apply(control, "qwen3-4b-q4-k-m")

        assert reply["status"] == "applied"
        assert control.state.snapshot_document()["profiles"][PROFILE]["modelId"] == (
            "qwen3-4b-q4-k-m"
        )

    def test_a_model_the_manifest_never_pinned_is_refused(self, tmp_path):
        """Every declared artifact has a digest this service verifies; anything
        else has none, so choosing it could only end at a worker that refuses
        to start. Better refused where the refusal can be read."""
        control = self.control(tmp_path)

        reply = self.apply(control, "some-model-from-the-internet")

        assert reply["status"] == "rejected"
        assert "not declared by this workload" in reply["message"]
        assert control.state.model_choices == {}

    def test_omni_0499_two_profiles_retain_independent_model_choices(self, tmp_path):
        from omnitensor.control import ControlService
        from omnitensor.state import PolicyStore

        small = "qwen3-5-4b-q4-k-m"
        large = "qwen3-5-9b-q4-k-m"
        profiles = ("ask-selected-files", "selected-text-tools")
        store = PolicyStore(
            tmp_path / "policy.json", dict.fromkeys(profiles, ProfilePolicy(True, 1))
        )
        control = ControlService(
            store, profile_exists=profiles.__contains__, profile_models=lambda _id: (small, large)
        )
        for profile, model in zip(profiles, (small, large), strict=True):
            assert (
                self.apply(control, model, control.state.revision, profile)["status"] == "applied"
            )
        assert store.load().model_choices == dict(zip(profiles, (small, large), strict=True))
        assert self.apply(control, None, control.state.revision, profiles[0])["status"] == "applied"
        assert store.load().model_choices == {profiles[1]: large}

    def test_clearing_the_choice_returns_the_workload_to_its_default(self, tmp_path):
        """Absent is not the same fact as having chosen what the receipt
        defaults to, so it is published as absent."""
        control = self.control(tmp_path)
        self.apply(control, "qwen3-4b-q4-k-m")

        reply = self.apply(control, None, revision=control.state.revision)

        assert reply["status"] == "applied"
        assert "modelId" not in control.state.snapshot_document()["profiles"][PROFILE]

    def test_a_profile_nobody_installed_is_refused(self, tmp_path):
        control = self.control(tmp_path)

        reply = self.apply(control, "qwen3-4b-q4-k-m", profile_id="not-installed")

        assert reply["status"] == "rejected"
        assert "Unknown workload profile" in reply["message"]

    def test_the_choice_survives_a_restart(self, tmp_path):
        """A policy this service enforces with no client attached, so it is
        stored here rather than in whichever window happened to set it."""
        from omnitensor.state import PolicyStore

        control = self.control(tmp_path)
        self.apply(control, "qwen3-4b-q4-k-m")

        reloaded = PolicyStore(tmp_path / "policy.json", {}).load()

        assert reloaded.model_choices == {PROFILE: "qwen3-4b-q4-k-m"}

    def test_a_snapshot_carrying_a_chosen_model_is_contract_valid(self):
        snapshot = build_snapshot(
            devices=[device()],
            metrics={"queueDepth": 0, "runningProfiles": 0},
            profiles={},
            **snapshot_blocks(
                policy={
                    "revision": 4,
                    "paused": False,
                    "runtimePluginSlots": 4,
                    "profiles": {
                        PROFILE: {
                            "enabled": True,
                            "weight": 1,
                            "modelId": "dictalm2-hebrew-q4-k-m",
                        }
                    },
                }
            ),
        )

        assert validate_document("runtime-snapshot.schema.json", snapshot) == []


class TestAChangedModelReplacesTheWorker:
    """A worker holds its model for as long as it lives — the weights are
    mapped at load — so changing the choice means replacing the worker, exactly
    as changing its card does. Without this a person would choose a model, see
    the command accepted, and keep getting answers from the old one until
    something else happened to restart it."""

    class Runtime:
        def __init__(self):
            self.reloaded = []

        def plugin_ids(self):
            return frozenset({PROFILE})

        async def reload_accelerators(self, profile_ids=None):
            self.reloaded.append(frozenset(profile_ids or ()))

    def service_with(self, fake_nodes, tmp_path):
        built = service(fake_nodes, tmp_path)
        built._plugin_runtime = self.Runtime()
        return built

    def test_choosing_a_different_model_marks_that_workload_for_reload(self, fake_nodes, tmp_path):
        built = self.service_with(fake_nodes, tmp_path)
        built.control.state.model_choices[PROFILE] = "qwen3-4b-q4-k-m"

        changed = built._changed_models()

        assert changed == {PROFILE}

    def test_choosing_the_same_model_again_changes_nothing(self, fake_nodes, tmp_path):
        """A reload costs every queued job on that workload its wait, so it
        happens when something actually changed."""
        built = self.service_with(fake_nodes, tmp_path)
        built.control.state.model_choices[PROFILE] = "qwen3-4b-q4-k-m"
        built._changed_models()

        assert built._changed_models() == set()

    def test_clearing_a_choice_is_a_change_too(self, fake_nodes, tmp_path):
        """Going back to the receipt's default is as much a different worker
        as choosing a model was."""
        built = self.service_with(fake_nodes, tmp_path)
        built.control.state.model_choices[PROFILE] = "qwen3-4b-q4-k-m"
        built._changed_models()
        built.control.state.model_choices.pop(PROFILE)

        assert built._changed_models() == {PROFILE}

    def test_the_worker_is_built_with_whatever_policy_says_now(self, fake_nodes, tmp_path):
        """Asked each time rather than cached, so a worker started after a
        change gets the change."""
        built = service(fake_nodes, tmp_path)

        assert built._plugin_runtime._profile_model_choice(PROFILE) is None
        built.control.state.model_choices[PROFILE] = "dictalm2-hebrew-q4-k-m"
        assert built._plugin_runtime._profile_model_choice(PROFILE) == "dictalm2-hebrew-q4-k-m"

    def test_the_worker_is_built_with_the_gpu_layer_budget_policy_resolves(
        self, fake_nodes, tmp_path
    ):
        """OMNI-0675: the profile's own budget, else the global one, asked each time."""
        built = service(fake_nodes, tmp_path)

        assert built._plugin_runtime._profile_gpu_layers(PROFILE) is None
        built.control.state.gpu_layers = 20
        assert built._plugin_runtime._profile_gpu_layers(PROFILE) == 20
        built.control.state.gpu_layer_choices[PROFILE] = -1
        assert built._plugin_runtime._profile_gpu_layers(PROFILE) == -1
