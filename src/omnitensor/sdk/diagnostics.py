"""Private exception boundary for author-facing SDK tools."""

import secrets
import sys

from .helpers import SDKContractError

_CATEGORIES = (
    (SDKContractError, "sdk-contract"),
    (TimeoutError, "timeout"),
    (OSError, "io"),
    (ValueError, "value"),
    (TypeError, "type"),
    (RuntimeError, "runtime"),
)


def failure_detail(code: str, error: Exception, *, diagnostics: bool, stage: str) -> str:
    """Only callers supply the stable code and stage. Plugin text never enters the log."""
    detail = f"{code} [{secrets.token_hex(8)}]"
    if diagnostics:
        category = next((name for kind, name in _CATEGORIES if isinstance(error, kind)), "other")
        print(f"{detail} stage={stage} category={category}", file=sys.stderr)
    return detail
