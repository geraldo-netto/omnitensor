"""OMNI-0114. The model suggests one action for a caller-owned pending request."""

import json
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from omnitensor.registry import load_schema, validate_document
from omnitensor.training.desktop import SUGGESTIONS

SCHEMA = "desktop-layout-proposal.schema.json"
TOKEN = "ca" * 16


def test_manifest_and_training_share_the_closed_proposal_vocabulary():
    manifest = json.loads(
        (Path(__file__).parents[1] / "workloads/desktop-context/manifest.json").read_text()
    )
    contract = load_schema(SCHEMA)
    embedded = manifest["plugin"]["schemas"]
    assert embedded["output"] == {k: v for k, v in contract.items() if not k.startswith("$")}
    assert embedded["input"]["properties"]["contextToken"] == contract["properties"]["contextToken"]
    assert contract["properties"]["suggestion"]["enum"] == list(SUGGESTIONS)
    assert manifest["defaults"]["enabled"] is False
    assert manifest["requirements"]["model"] is None


@pytest.mark.parametrize("suggestion", SUGGESTIONS)
def test_five_actions_return_no_window_address_or_command(suggestion):
    output = {"version": 1, "contextToken": TOKEN, "suggestion": suggestion}
    assert validate_document(SCHEMA, output) == []
    for key in ("windowId", "title", "command", "confirmed"):
        assert validate_document(SCHEMA, {**output, key: "untrusted"})


@given(st.one_of(st.none(), st.booleans(), st.text(max_size=35)))
def test_context_token_must_be_exactly_32_lowercase_hex_digits(value):
    output = {"version": 1, "contextToken": value, "suggestion": "keep"}
    valid = isinstance(value, str) and len(value) == 32 and set(value) <= set("0123456789abcdef")
    assert (not validate_document(SCHEMA, output)) == valid
