from __future__ import annotations

import json

import pytest

from omnitensor.guard import (
    GUARD_ERROR_VERSION,
    ControlGuard,
    GuardRefusedError,
    MethodQuota,
    asserted_identity_field,
    guarded,
)


class Clock:
    def __init__(self):
        self.now = 1_000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def guard(quotas=None, **changes):
    clock = Clock()
    return ControlGuard(quotas, clock=clock, **changes), clock


def test_omni_0668_complete_refusal_message():
    detail = "é" * 501
    refusal = GuardRefusedError("payload-invalid", detail, method="apply-command")
    assert json.loads(refusal.text())["message"] == detail


def test_a_call_within_quota_is_admitted():
    subject, _clock = guard()
    subject.admit("submit-job", "uid:1000", "{}")
    subject.release("submit-job", "uid:1000")


def test_a_caller_over_its_rate_is_refused_with_a_stable_code():
    subject, _clock = guard({"submit-job": MethodQuota(max_calls=2, max_concurrent=99)})

    subject.admit("submit-job", "uid:1000", "{}")
    subject.admit("submit-job", "uid:1000", "{}")

    with pytest.raises(GuardRefusedError) as refusal:
        subject.admit("submit-job", "uid:1000", "{}")
    assert refusal.value.code == "rate-limit-exceeded"
    assert refusal.value.method == "submit-job"


def test_one_noisy_caller_does_not_lock_out_another():
    """A global limit turns protection into a denial-of-service primitive."""
    subject, _clock = guard({"submit-job": MethodQuota(max_calls=1, max_concurrent=99)})

    subject.admit("submit-job", "uid:1000", "{}")
    with pytest.raises(GuardRefusedError):
        subject.admit("submit-job", "uid:1000", "{}")

    subject.admit("submit-job", "uid:1001", "{}")


def test_a_quota_is_per_method_not_shared_across_them():
    subject, _clock = guard({"submit-job": MethodQuota(max_calls=1, max_concurrent=99)})
    subject.admit("submit-job", "uid:1000", "{}")
    subject.admit("cancel-job", "uid:1000", "{}")


def test_the_rate_window_slides():
    subject, clock = guard({"submit-job": MethodQuota(max_calls=1, window_seconds=10)})
    subject.admit("submit-job", "uid:1000", "{}")

    clock.advance(11)

    subject.admit("submit-job", "uid:1000", "{}")


def test_calls_still_inside_the_window_keep_counting():
    subject, clock = guard({"submit-job": MethodQuota(max_calls=1, window_seconds=10)})
    subject.admit("submit-job", "uid:1000", "{}")

    clock.advance(9)

    with pytest.raises(GuardRefusedError, match="rate-limit-exceeded"):
        subject.admit("submit-job", "uid:1000", "{}")


def test_concurrent_calls_are_bounded_and_released():
    subject, _clock = guard({"submit-job": MethodQuota(max_concurrent=2, max_calls=99)})
    subject.admit("submit-job", "uid:1000", "{}")
    subject.admit("submit-job", "uid:1000", "{}")

    with pytest.raises(GuardRefusedError, match="concurrency-limit-exceeded"):
        subject.admit("submit-job", "uid:1000", "{}")

    subject.release("submit-job", "uid:1000")
    subject.admit("submit-job", "uid:1000", "{}")


def test_releasing_more_than_was_admitted_cannot_go_negative():
    subject, _clock = guard({"submit-job": MethodQuota(max_concurrent=1, max_calls=99)})
    subject.release("submit-job", "uid:1000")
    subject.release("submit-job", "uid:1000")
    subject.admit("submit-job", "uid:1000", "{}")

    with pytest.raises(GuardRefusedError, match="concurrency-limit-exceeded"):
        subject.admit("submit-job", "uid:1000", "{}")


def test_releasing_a_method_never_admitted_is_harmless():
    subject, _clock = guard()
    subject.release("submit-job", "uid:1000")


def test_an_oversized_payload_is_refused_before_it_is_parsed():
    """Parsing to discover it is too large has already paid the cost."""
    subject, _clock = guard({"submit-job": MethodQuota(max_bytes=32)})

    with pytest.raises(GuardRefusedError) as refusal:
        subject.admit("submit-job", "uid:1000", json.dumps({"payload": "x" * 100}))
    assert refusal.value.code == "payload-too-large"


def test_payload_size_is_measured_in_bytes_not_characters():
    subject, _clock = guard({"submit-job": MethodQuota(max_bytes=10)})
    with pytest.raises(GuardRefusedError, match="payload-too-large"):
        subject.admit("submit-job", "uid:1000", "é" * 6)


def test_a_payload_that_is_not_text_is_refused():
    subject, _clock = guard()
    with pytest.raises(GuardRefusedError, match="payload-invalid"):
        subject.admit("submit-job", "uid:1000", {"not": "text"})


@pytest.mark.parametrize(
    "field", ["owner", "ownerToken", "uid", "callerUid", "sender", "uniqueName", "identity"]
)
def test_a_caller_asserted_identity_is_refused_not_ignored(field):
    """The daemon already stamped the sender; naming one is asking to be believed."""
    subject, _clock = guard()

    with pytest.raises(GuardRefusedError) as refusal:
        subject.admit("submit-job", "uid:1000", json.dumps({"version": 1, field: "uid:0"}))
    assert refusal.value.code == "identity-asserted"
    assert field in refusal.value.detail


def test_an_ordinary_document_is_not_mistaken_for_an_assertion():
    subject, _clock = guard()
    subject.admit(
        "submit-job",
        "uid:1000",
        json.dumps({"version": 1, "requestId": "r-1", "workloadId": "visual-library"}),
    )


@pytest.mark.parametrize("text", ["not json", "[]", '"a string"', "", "null"])
def test_a_non_object_payload_is_left_to_the_method_schema(text):
    assert asserted_identity_field(text, 1024) == ""


def test_an_oversized_document_is_not_parsed_to_look_for_identity():
    assert asserted_identity_field(json.dumps({"owner": "uid:0"}), 4) == ""


def test_an_undeclared_method_is_refused_rather_than_unlimited():
    """The safe reading of "no quota was written" is "not exposed"."""
    subject, _clock = guard()

    with pytest.raises(GuardRefusedError) as refusal:
        subject.admit("DeleteEverything", "uid:1000", "{}")
    assert refusal.value.code == "method-unknown"


def test_the_default_methods_are_all_declared():
    subject, _clock = guard()
    for method in ("apply-command", "submit-job", "cancel-job", "describe-plugins"):
        assert subject.quota_for(method).max_calls >= 1


def test_the_caller_table_is_bounded_because_names_are_attacker_influenced():
    subject, _clock = guard(max_tracked_callers=2)

    for index in range(10):
        subject.admit("submit-job", f"name::1.{index}", "{}")

    assert len(subject._windows) == 2


def test_a_caller_cannot_evict_its_own_record_and_reset_its_limit():
    """The victim is always some other, less recently seen caller."""
    subject, _clock = guard(
        {"submit-job": MethodQuota(max_calls=1, max_concurrent=99)}, max_tracked_callers=1
    )
    subject.admit("submit-job", "uid:1000", "{}")

    for _attempt in range(5):
        with pytest.raises(GuardRefusedError, match="rate-limit-exceeded"):
            subject.admit("submit-job", "uid:1000", "{}")
        assert list(subject._windows) == [("submit-job", "uid:1000")]


def test_eviction_forgets_an_idle_caller_which_uid_keys_make_unexploitable():
    """One attacker is one key however many connections it opens."""
    subject, _clock = guard(
        {"submit-job": MethodQuota(max_calls=1, max_concurrent=99)}, max_tracked_callers=1
    )
    subject.admit("submit-job", "uid:1000", "{}")

    subject.admit("submit-job", "uid:1001", "{}")

    assert list(subject._windows) == [("submit-job", "uid:1001")]
    subject.admit("submit-job", "uid:1000", "{}")


def test_a_refusal_is_a_stable_versioned_document():
    refusal = GuardRefusedError("rate-limit-exceeded", "too fast", method="submit-job")

    document = json.loads(refusal.text())

    assert document == {
        "version": GUARD_ERROR_VERSION,
        "status": "rejected",
        "code": "rate-limit-exceeded",
        "message": "too fast",
        "method": "submit-job",
    }


def test_a_refusal_is_validated_at_its_emission_boundary(monkeypatch):
    observed = []

    def validate(schema, document):
        observed.append((schema, document))
        return ["broken"]

    monkeypatch.setattr("omnitensor.guard.validate_document", validate)
    refusal = GuardRefusedError("rate-limit-exceeded", "too fast", method="submit-job")

    with pytest.raises(RuntimeError, match="runtime refusal violates contract"):
        refusal.text()

    assert observed == [("runtime-refusal.schema.json", refusal.document())]


@pytest.mark.parametrize(
    "quota",
    [
        MethodQuota(max_bytes=0),
        MethodQuota(max_calls=0),
        MethodQuota(max_concurrent=True),
        MethodQuota(window_seconds=0),
        MethodQuota(window_seconds=10_000),
        MethodQuota(window_seconds=True),
    ],
)
def test_an_impossible_quota_is_refused(quota):
    with pytest.raises(GuardRefusedError, match="quota-invalid"):
        ControlGuard({"submit-job": quota})


def test_a_quota_that_is_not_a_quota_is_refused():
    with pytest.raises(GuardRefusedError, match="quota-invalid"):
        ControlGuard({"submit-job": {"max_calls": 1}})


@pytest.mark.parametrize("bound", [0, True, 99_999])
def test_the_caller_table_bound_is_validated(bound):
    with pytest.raises(GuardRefusedError, match="quota-invalid"):
        ControlGuard(max_tracked_callers=bound)


def test_the_context_manager_releases_the_slot_even_when_the_call_raises():
    subject, _clock = guard({"submit-job": MethodQuota(max_concurrent=1, max_calls=99)})

    with pytest.raises(RuntimeError), guarded(subject, "submit-job", "uid:1000", "{}"):
        raise RuntimeError("the method failed")

    with guarded(subject, "submit-job", "uid:1000", "{}") as held:
        assert held is not None


def test_every_refusal_validates_against_the_published_contract():
    """The applet parses replies by schema, so a refusal needs one of its own."""
    from omnitensor.registry import validate_document

    subject, _clock = guard({"submit-job": MethodQuota(max_calls=1, max_bytes=64)})
    subject.admit("submit-job", "uid:1000", "{}")

    refusals = []
    for method, payload in (
        ("submit-job", "{}"),
        ("submit-job", json.dumps({"padding": "x" * 200})),
        ("submit-job", json.dumps({"owner": "uid:0"})),
        ("submit-job", 7),
        ("unlisted-method", "{}"),
    ):
        with pytest.raises(GuardRefusedError) as refusal:
            subject.admit(method, "uid:1000", payload)
        refusals.append(refusal.value)

    codes = set()
    for refusal in refusals:
        document = json.loads(refusal.text())
        assert validate_document("runtime-refusal.schema.json", document) == []
        codes.add(document["code"])

    assert codes == {
        "rate-limit-exceeded",
        "payload-too-large",
        "identity-asserted",
        "payload-invalid",
        "method-unknown",
    }


def test_a_refusal_is_not_mistaken_for_a_job_acknowledgement():
    from omnitensor.registry import validate_document

    document = json.loads(GuardRefusedError("rate-limit-exceeded", "slow down").text())

    assert validate_document("runtime-job-acknowledgement.schema.json", document) != []


def test_a_full_reconciliation_burst_is_admitted():
    """A bulk policy change must not be refused partway through.

    One call per profile per setting means a catalogue-wide change is dozens
    of calls in a short window, and a refusal midway leaves policy
    half-applied with no error the caller can act on.
    """
    subject, _clock = guard()

    for index in range(120):
        subject.admit("apply-command", "uid:1000", "{}")
        subject.release("apply-command", "uid:1000")
        assert index >= 0


def test_apply_command_is_still_bounded():
    """Sized for reconciliation, not unlimited."""
    subject, _clock = guard()
    quota = subject.quota_for("apply-command")

    for _ in range(quota.max_calls):
        subject.admit("apply-command", "uid:1000", "{}")
        subject.release("apply-command", "uid:1000")

    with pytest.raises(GuardRefusedError, match="rate-limit-exceeded"):
        subject.admit("apply-command", "uid:1000", "{}")


def test_every_bus_method_has_a_quota():
    """An unlisted method is refused, so a method added without a quota is
    exported and unreachable at the same time."""
    from omnitensor.guard import DEFAULT_QUOTAS
    from omnitensor.service import RUNTIME_METHODS

    assert set(RUNTIME_METHODS) == set(DEFAULT_QUOTAS)


def test_a_guard_constructed_and_never_entered_charges_nothing():
    """OMNI-0418: constructing one used to hold a slot no exit gave back."""
    from omnitensor.guard import ControlGuard, guarded

    subject = ControlGuard()
    guarded(subject, "submit-job", "uid:1000")
    guarded(subject, "submit-job", "uid:1000")

    quota = subject.quota_for("submit-job")
    with guarded(subject, "submit-job", "uid:1000"):
        window = subject._windows[("submit-job", "uid:1000")]  # noqa: SLF001
        assert window.in_flight == 1
    assert window.in_flight == 0
    assert quota.max_concurrent >= 1


def test_an_evicted_window_still_gets_its_slot_back():
    """The decrement follows the window object, not its key."""
    from omnitensor.guard import ControlGuard, guarded

    subject = ControlGuard()
    with guarded(subject, "submit-job", "uid:1000"):
        window = subject._windows[("submit-job", "uid:1000")]  # noqa: SLF001
        # Evicted mid-call, exactly as the LRU does under many callers.
        subject._windows.clear()  # noqa: SLF001
    assert window.in_flight == 0

    # And the caller can still be admitted afterwards, up to the full quota.
    for _index in range(subject.quota_for("submit-job").max_concurrent):
        guard = guarded(subject, "submit-job", "uid:1000")
        guard.__enter__()
