"""Transport-neutral runtime API facade.

A guard refusal is *not* a method result.  The guard runs before the method
does, so no method-specific acknowledgement exists yet: returning the refusal
document from the call put a ``runtime-refusal`` where a client validating
against ``runtime-job-acknowledgement`` or ``plugin-inventory`` expected the
method's own schema, and left no envelope error to branch on.
:class:`omnitensor.guard.GuardRefusedError` therefore propagates out of every
method here, and the transport renders it as an envelope error carrying the
guard's stable code.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable

from .callers import CallerIdentityResolver
from .contract import RUNTIME_METHODS, capabilities_document_text, contract_document_text
from .control import ControlService
from .guard import ControlGuard, guarded
from .inspection import PLUGIN_INVENTORY_VERSION
from .jobs import JobSubmissionService
from .plugins.summaries import SummaryError
from .registry import validate_document


def no_inventory() -> str:
    """Fail closed with the exact empty plugin inventory document."""
    return json.dumps(
        {"version": PLUGIN_INVENTORY_VERSION, "generatedAt": 1, "plugins": []},
        separators=(",", ":"),
    )


class RuntimeAPI:
    """Transport-neutral facade retaining policy control while adding jobs."""

    def __init__(
        self,
        control: ControlService,
        jobs: JobSubmissionService,
        inspector: Callable[[], str] | None = None,
        callers: CallerIdentityResolver | None = None,
        guard: ControlGuard | None = None,
        *,
        resolve_alert: Callable[[str], None] | None = None,
    ) -> None:
        self.begin_invocation()
        self._resolve_alert = resolve_alert
        self._control = control
        self._jobs = jobs
        self._inspector = inspector or no_inventory
        self._callers = callers or CallerIdentityResolver()
        self._guard = guard or ControlGuard()

    def begin_invocation(self) -> None:
        """Assign a fresh identity before opening this invocation's control socket."""
        self.publisher_instance = uuid.uuid4().hex

    async def resolve_alert_text(self, text: str) -> str:
        with guarded(self._guard, "resolve-alert", self._callers.owner_token(), text):
            try:
                request = json.loads(text)
            except (ValueError, RecursionError):
                return json.dumps({"version": 1, "status": "request-invalid"})
            if validate_document("runtime-resolve-alert.schema.json", request):
                return json.dumps({"version": 1, "status": "request-invalid"})
            if self._resolve_alert is None:
                return json.dumps({"version": 1, "status": "unavailable"})
            try:
                self._resolve_alert(request["alertId"])
            except SummaryError as error:
                if error.code != "alert-not-found":
                    raise
                return json.dumps({"version": 1, "status": "not-found"})
            return json.dumps({"version": 1, "status": "resolved", "alertId": request["alertId"]})

    async def apply_command_text(self, text: str) -> str:
        return await self._guarded("apply-command", text, self._control.apply_command_text)

    async def submit_job_text(self, text: str) -> str:
        owner = self._callers.owner_token()
        return await self._guarded(
            "submit-job",
            text,
            lambda request: self._jobs.submit_job_text(request, owner=owner),
            owner=owner,
        )

    async def cancel_job_text(self, text: str) -> str:
        owner = self._callers.owner_token()
        return await self._guarded(
            "cancel-job",
            text,
            lambda request: self._jobs.cancel_job_text(request, owner=owner),
            owner=owner,
        )

    async def job_result_text(self, text: str) -> str:
        owner = self._callers.owner_token()
        return await self._guarded(
            "get-job-result",
            text,
            lambda request: self._jobs.job_result_text(request, owner=owner),
            owner=owner,
        )

    def describe_plugins_text(self) -> str:
        owner = self._callers.owner_token()
        with guarded(self._guard, "describe-plugins", owner):
            return self._inspector()

    def describe_contract_text(self) -> str:
        owner = self._callers.owner_token()
        with guarded(self._guard, "describe-contract", owner):
            return contract_document_text(RUNTIME_METHODS)

    def describe_capabilities_text(self) -> str:
        with guarded(self._guard, "describe-capabilities", self._callers.owner_token()):
            return capabilities_document_text(self.publisher_instance)

    async def _guarded(
        self,
        method: str,
        text: str,
        call,
        *,
        owner: str | None = None,
    ) -> str:
        resolved = owner if owner is not None else self._callers.owner_token()
        with guarded(self._guard, method, resolved, text):
            return await call(text)


__all__ = ["RuntimeAPI", "no_inventory"]
