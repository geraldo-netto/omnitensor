"""The weighted pool that makes ``weight`` mean something for plugin jobs."""

from __future__ import annotations

import asyncio

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from omnitensor.dispatch_routing import PluginAwareDispatcher, admit_plugin_job
from omnitensor.plugin_admission import PluginAdmissionQueue
from omnitensor.profile_selection import plugin_profile_statuses
from omnitensor.state import PolicyState, ProfilePolicy


def pool(weights=None, admits=None, **kwargs) -> PluginAdmissionQueue:
    weights = weights or {}
    return PluginAdmissionQueue(
        weight_of=lambda profile_id: weights.get(profile_id, 1),
        admits=admits,
        **kwargs,
    )


def returning(value):
    async def body():
        return value

    return body


class TestBounds:
    def test_a_pool_without_a_slot_is_refused(self):
        for wrong in (0, -1, True, 2.0, "4"):
            with pytest.raises(ValueError, match="max_concurrent must be a whole number from 1"):
                pool(max_concurrent=wrong)

    def test_a_pool_width_has_no_ceiling(self):
        """OMNI-0697: 33 was refused by a constant nobody asked for."""
        assert pool(max_concurrent=33).max_concurrent == 33
        assert pool(max_concurrent=10_000).max_concurrent == 10_000

    def test_there_is_no_waiting_bound_to_configure(self):
        """OMNI-0699: ``max_waiting`` was a ceiling, not a setting; it is gone."""
        with pytest.raises(TypeError, match="max_waiting"):
            pool(max_waiting=64)

    async def test_an_uncontended_job_never_waits(self):
        queue = pool(max_concurrent=1)
        assert await queue.run("media-transcription", returning(7)) == 7
        assert queue.running() == 0
        assert queue.waiting() == 0


class TestWeighting:
    async def test_a_full_pool_serves_by_weight_not_by_arrival(self):
        """Stride: the weight-5 profile overtakes the weight-1 job queued before it."""
        queue = pool(weights={"heavy": 5, "light": 1}, max_concurrent=1)
        served: list[str] = []
        released = asyncio.Event()

        async def blocker():
            await released.wait()

        def record(profile_id):
            async def body():
                served.append(profile_id)

            return body

        held = asyncio.ensure_future(queue.run("blocker", blocker))
        await asyncio.sleep(0)

        waiting = [
            asyncio.ensure_future(queue.run("light", record("light"))),
            asyncio.ensure_future(queue.run("light", record("light"))),
            asyncio.ensure_future(queue.run("heavy", record("heavy"))),
        ]
        await asyncio.sleep(0)
        assert queue.waiting() == 3

        released.set()
        await held
        await asyncio.gather(*waiting)
        assert served == ["light", "heavy", "light"]

    async def test_weight_orders_nothing_when_the_pool_is_not_contended(self):
        queue = pool(weights={"heavy": 5, "light": 1}, max_concurrent=2)
        served: list[str] = []

        def record(profile_id):
            async def body():
                served.append(profile_id)

            return body

        await asyncio.gather(
            queue.run("light", record("light")),
            queue.run("heavy", record("heavy")),
        )
        assert served == ["light", "heavy"]


class TestPolicy:
    async def test_a_disabled_profile_is_held_and_runs_once_re_enabled(self):
        enabled = {"file-organizer": False}
        queue = pool(admits=lambda profile_id: enabled.get(profile_id, True), max_concurrent=1)
        done = asyncio.Event()

        async def body():
            done.set()

        waiter = asyncio.ensure_future(queue.run("file-organizer", body))
        await asyncio.sleep(0)
        assert queue.waiting() == 1
        assert not done.is_set()

        enabled["file-organizer"] = True
        queue.kick()
        await waiter
        assert done.is_set()
        assert queue.waiting() == 0

    async def test_a_held_profile_does_not_bank_credit_while_it_waits(self):
        """The clamp: being disabled must not buy a burst on re-enable."""
        enabled = {"held": False, "other": True}
        queue = pool(
            weights={"held": 1, "other": 1},
            admits=lambda profile_id: enabled.get(profile_id, True),
            max_concurrent=1,
        )
        served: list[str] = []
        released = asyncio.Event()

        async def blocker():
            await released.wait()

        def record(profile_id):
            async def body():
                served.append(profile_id)

            return body

        held_slot = asyncio.ensure_future(queue.run("blocker", blocker))
        await asyncio.sleep(0)
        waiting = [
            asyncio.ensure_future(queue.run("held", record("held"))),
            asyncio.ensure_future(queue.run("other", record("other"))),
            asyncio.ensure_future(queue.run("other", record("other"))),
        ]
        await asyncio.sleep(0)

        released.set()
        await held_slot
        await asyncio.sleep(0)
        enabled["held"] = True
        queue.kick()
        await asyncio.gather(*waiting)
        # "held" queued first but was not eligible, so it is served level with
        # the others rather than ahead of both of them.
        assert served.count("other") == 2
        assert served[0] == "other"

    async def test_a_held_profile_does_not_block_an_eligible_one_from_a_free_slot(self):
        enabled = {"held": False}
        queue = pool(admits=lambda profile_id: enabled.get(profile_id, True), max_concurrent=1)
        blocked = asyncio.ensure_future(queue.run("held", returning(1)))
        await asyncio.sleep(0)
        assert queue.waiting() == 1

        assert await queue.run("media-transcription", returning(2)) == 2

        blocked.cancel()
        await asyncio.gather(blocked, return_exceptions=True)

    async def test_cancelling_a_queued_job_leaves_no_slot_behind(self):
        queue = pool(max_concurrent=1)
        released = asyncio.Event()

        async def blocker():
            await released.wait()

        held = asyncio.ensure_future(queue.run("a", blocker))
        await asyncio.sleep(0)
        waiter = asyncio.ensure_future(queue.run("b", returning(1)))
        await asyncio.sleep(0)
        assert queue.waiting() == 1

        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert queue.waiting() == 0

        released.set()
        await held
        assert queue.running() == 0
        assert await queue.run("c", returning(2)) == 2


class TestAdmission:
    async def test_omni_0699_a_queue_far_past_the_old_ceiling_waits_and_drains_in_order(self):
        """64 waiting jobs used to refuse the 65th (at most 1024) with
        ``plugin-queue-full``. Every one now waits and runs, first in first out."""
        jobs = 3000
        queue = pool(max_concurrent=1)
        released = asyncio.Event()
        served: list[int] = []

        async def blocker():
            await released.wait()

        def recording(index):
            async def body():
                served.append(index)
                return index

            return body

        held = asyncio.ensure_future(queue.run("busy", blocker))
        await asyncio.sleep(0)
        waiting = [asyncio.ensure_future(queue.run("long", recording(i))) for i in range(jobs)]
        await asyncio.sleep(0)
        assert queue.waiting() == jobs
        assert queue.profile_stats()["long"] == {"queued": jobs, "running": 0}

        released.set()
        await held
        assert await asyncio.gather(*waiting) == list(range(jobs))
        assert served == list(range(jobs))
        assert queue.waiting() == 0
        assert queue.running() == 0

    async def test_omni_0699_a_long_queue_still_serves_by_weight(self):
        """No bound on length changes nothing about who goes next."""
        queue = pool(weights={"heavy": 5, "light": 1}, max_concurrent=1)
        released = asyncio.Event()
        served: list[str] = []

        async def blocker():
            await released.wait()

        def recording(profile):
            async def body():
                served.append(profile)

            return body

        held = asyncio.ensure_future(queue.run("busy", blocker))
        await asyncio.sleep(0)
        waiting = [
            asyncio.ensure_future(queue.run(profile, recording(profile)))
            for profile in ["light"] * 1200 + ["heavy"] * 1200
        ]
        await asyncio.sleep(0)
        assert queue.waiting() == 2400

        released.set()
        await held
        await asyncio.gather(*waiting)
        assert len(served) == 2400
        # While both wait, five heavy serves per light one.
        assert served[:12].count("heavy") == 10

    async def test_omni_0699_admission_admits_a_plugin_job_behind_a_long_queue(self):
        """Admission used to refuse once the pool held its waiting bound; it no
        longer reads the queue at all."""
        queue = pool(max_concurrent=1)
        loop = asyncio.get_running_loop()
        for _ in range(2000):
            queue._queue.push("file-organizer", loop.create_future())  # noqa: SLF001
        plugins = _RecordingPlugins()

        admit_plugin_job(
            _NoInference(),
            plugins,
            lambda: frozenset({"file-organizer"}),
            "file-organizer",
            {},
        )

        assert plugins.admitted == ["file-organizer"]
        assert queue.waiting() == 2000

    def test_a_plugin_job_that_can_wait_is_admitted(self):
        plugins = _RecordingPlugins()
        admit_plugin_job(
            _NoInference(),
            plugins,
            lambda: frozenset({"file-organizer"}),
            "file-organizer",
            {},
        )
        assert plugins.admitted == ["file-organizer"]

    async def test_the_worker_call_starts_only_once_a_slot_is_held(self):
        plugins = _RecordingPlugins()
        queue = pool(max_concurrent=1)
        dispatcher = PluginAwareDispatcher(_NoInference(), plugins, queue)
        released = asyncio.Event()

        async def blocker():
            await released.wait()

        held = asyncio.ensure_future(queue.run("busy", blocker))
        await asyncio.sleep(0)

        operation = asyncio.ensure_future(dispatcher.dispatch("job-1", "file-organizer", {}))
        await asyncio.sleep(0)
        assert plugins.dispatched == []

        released.set()
        await held
        await operation
        assert plugins.dispatched == [("job-1", "file-organizer")]


@settings(max_examples=25, deadline=None)
@given(
    arrivals=st.lists(st.sampled_from(["a", "b", "c"]), min_size=1, max_size=1500),
    width=st.integers(min_value=1, max_value=8),
)
def test_every_queued_job_runs_once_and_each_profile_in_arrival_order(arrivals, width):
    """OMNI-0699: whatever the queue's length or the width, nothing is refused,
    every job runs exactly once, and one profile's jobs keep their order."""

    async def scenario():
        queue = pool(weights={"a": 1, "b": 3, "c": 5}, max_concurrent=width)
        served: list[tuple[str, int]] = []

        def recording(profile, index):
            async def body():
                served.append((profile, index))
                await asyncio.sleep(0)

            return body

        jobs = [queue.run(profile, recording(profile, i)) for i, profile in enumerate(arrivals)]
        await asyncio.gather(*jobs)
        return queue, served

    queue, served = asyncio.run(scenario())

    assert sorted(index for _profile, index in served) == list(range(len(arrivals)))
    for profile in "abc":
        mine = [index for owner, index in served if owner == profile]
        assert mine == sorted(mine)
    assert queue.waiting() == 0
    assert queue.running() == 0


class TestPublishedStatus:
    def test_a_plugin_profile_reports_what_policy_does_to_it(self):
        policy = PolicyState(profiles={"file-organizer": ProfilePolicy(enabled=False, weight=3)})
        entry = plugin_profile_statuses(["file-organizer"], {}, policy)["file-organizer"]
        assert entry["status"] == "paused"
        assert entry["reason"] == "profile-disabled"

    def test_a_running_plugin_names_the_weight_its_queue_waits_at(self):
        policy = PolicyState(profiles={"file-organizer": ProfilePolicy(enabled=True, weight=4)})
        entry = plugin_profile_statuses(
            ["file-organizer"], {"file-organizer": {"queued": 2, "running": 1}}, policy
        )["file-organizer"]
        assert entry["status"] == "running"
        assert entry["queued"] == 2
        assert "weight 4" in entry["detail"]

    def test_an_idle_plugin_is_published_as_governed_rather_than_absent(self):
        entry = plugin_profile_statuses(["media-transcription"], {}, PolicyState())
        assert entry["media-transcription"]["status"] == "idle"

    def test_every_installed_plugin_is_published_however_many_there_are(self):
        """The 128-profile ceiling is gone: a plugin is never dropped to fit."""
        statuses = plugin_profile_statuses(
            [f"plugin-{index:03d}" for index in range(200)], {}, PolicyState()
        )
        assert len(statuses) == 200


class _RecordingPlugins:
    def __init__(self) -> None:
        self.admitted: list[str] = []
        self.dispatched: list[tuple[str, str]] = []

    def plugin_ids(self) -> frozenset[str]:
        return frozenset({"file-organizer", "media-transcription"})

    def admit(self, workload_id: str, payload: dict, entry_point: str | None) -> None:
        self.admitted.append(workload_id)

    async def dispatch(
        self, job_id: str, workload_id: str, payload: dict, entry_point: str | None
    ) -> dict:
        self.dispatched.append((job_id, workload_id))
        return {"ok": True}


class _NoInference:
    async def dispatch(
        self, job_id: str, workload_id: str, payload: dict, entry_point: str | None
    ) -> dict:
        raise AssertionError("inference dispatch is not part of the plugin pool")


class TestHostPressure:
    """The control that replaced the per-worker ceilings."""

    async def test_a_full_host_narrows_the_pool_without_closing_it(self):
        # One slot, never zero: the pressure is often somebody else's browser,
        # and a runtime that stopped until an unrelated process let go would be
        # worse than one that slows down.
        full = type("Reading", (), {"saturated": True})()
        queue = pool(max_concurrent=4, pressure=lambda: full)
        assert queue.width() == 1

        roomy = type("Reading", (), {"saturated": False})()
        assert pool(max_concurrent=4, pressure=lambda: roomy).width() == 4

    async def test_work_waits_for_room_rather_than_being_refused(self):
        state = {"full": True}
        reading = type("Reading", (), {"saturated": property(lambda _self: state["full"])})
        queue = pool(max_concurrent=4, pressure=reading)
        released = asyncio.Event()

        async def holder():
            await released.wait()

        held = asyncio.ensure_future(queue.run("a", holder))
        await asyncio.sleep(0)
        waiting = asyncio.ensure_future(queue.run("b", returning(2)))
        await asyncio.sleep(0)
        # The one slot is taken, so the second job waits — it is not refused.
        assert queue.waiting() == 1

        state["full"] = False
        queue.kick()
        assert await waiting == 2
        released.set()
        await held

    async def test_a_probe_that_fails_does_not_stop_the_runtime(self):
        def broken():
            raise OSError("/proc is not what this expects")

        queue = pool(max_concurrent=4, pressure=broken)

        assert queue.width() == 4
        assert await queue.run("a", returning(1)) == 1


class TestTheWidthIsPolicy:
    """OMNI-0676: the width was OMNITENSOR_PLUGIN_SLOTS, read once at start."""

    async def test_widening_serves_what_waits_at_once(self):
        queue = pool(max_concurrent=1)
        released = asyncio.Event()
        started: list[str] = []

        def holding(name):
            async def body():
                started.append(name)
                await released.wait()

            return body

        jobs = [asyncio.ensure_future(queue.run("p", holding(name))) for name in "abc"]
        await asyncio.sleep(0)
        assert (queue.running(), queue.waiting()) == (1, 2)

        queue.set_max_concurrent(3)
        await asyncio.sleep(0)

        assert (queue.running(), queue.waiting()) == (3, 0)
        assert queue.max_concurrent == 3
        released.set()
        await asyncio.gather(*jobs)
        assert sorted(started) == ["a", "b", "c"]

    async def test_narrowing_lets_running_jobs_finish_and_serves_the_rest_one_at_a_time(self):
        queue = pool(max_concurrent=2)
        gates = {name: asyncio.Event() for name in "abc"}

        def gated(name):
            async def body():
                await gates[name].wait()

            return body

        jobs = {name: asyncio.ensure_future(queue.run("p", gated(name))) for name in "abc"}
        await asyncio.sleep(0)
        queue.set_max_concurrent(1)
        assert (queue.running(), queue.waiting()) == (2, 1), "nothing running is stopped"

        gates["a"].set()
        await jobs["a"]
        await asyncio.sleep(0)
        assert (queue.running(), queue.waiting()) == (1, 1), "the narrower width holds the next"

        gates["b"].set()
        gates["c"].set()
        await asyncio.gather(*jobs.values())

    def test_a_width_outside_the_pool_is_refused(self):
        queue = pool()
        for wrong in (0, True, 2.0):
            with pytest.raises(ValueError, match="max_concurrent"):
                queue.set_max_concurrent(wrong)
        assert queue.max_concurrent == 4
        queue.set_max_concurrent(33)
        assert queue.max_concurrent == 33
