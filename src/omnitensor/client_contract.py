"""Desktop reader contract shared with Python and exported for Cinnamon."""

import json
from enum import StrEnum

from .paths import SNAPSHOT_PATH

SNAPSHOT_VERSION = 1
SNAPSHOT_ENVIRONMENT = "OMNITENSOR_STATE_PATH"


class RuntimeMethod(StrEnum):
    RESOLVE_ALERT = "resolve-alert"
    APPLY_COMMAND = "apply-command"
    SUBMIT_JOB = "submit-job"
    CANCEL_JOB = "cancel-job"
    GET_JOB_RESULT = "get-job-result"
    DESCRIBE_PLUGINS = "describe-plugins"
    DESCRIBE_CONTRACT = "describe-contract"
    DESCRIBE_CAPABILITIES = "describe-capabilities"
    START_CALIBRATION = "start-calibration"
    CANCEL_CALIBRATION = "cancel-calibration"


def cinnamon_module():
    """Generate the read-only applet's packaged contract without Python at runtime."""
    fields = {
        "contractVersion": 1,
        "snapshotPath": SNAPSHOT_PATH,
        "snapshotEnvironment": SNAPSHOT_ENVIRONMENT,
        "snapshotVersion": SNAPSHOT_VERSION,
    }
    return (
        '"use strict";\n\nmodule.exports = Object.freeze(' + json.dumps(fields, indent=4) + ");\n"
    )


if __name__ == "__main__":
    print(cinnamon_module(), end="")
