"""Low-light configuration specification."""

from __future__ import annotations

from .plugins.settings import PluginConfigurationSpec
from .registry import load_schema

LOW_LIGHT_WORKLOAD_ID = "low-light-enhancement"
LOW_LIGHT_CONFIGURATION_VERSION = "0.2.0"
MAX_PATH_CHARACTERS = 4096


LOW_LIGHT_CONFIGURATION_SPEC = PluginConfigurationSpec(
    plugin_id=LOW_LIGHT_WORKLOAD_ID,
    plugin_version=LOW_LIGHT_CONFIGURATION_VERSION,
    schema=load_schema("low-light-configuration.schema.json"),
    defaults={"inputFolder": None, "outputFolder": None},
)
