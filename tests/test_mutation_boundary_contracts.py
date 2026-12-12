"""Wire and file boundary regressions exposed by the OMNI-0343 mutation baseline."""

import json

import pytest

from omnitensor import contract, job_codec, registry, snapshot


@pytest.mark.parametrize("schema", [{}, {"properties": {}}, {"properties": {"version": {}}}])
def test_unversioned_schema_has_no_advertised_version(schema):
    assert contract._declared_version(schema) is None


def test_schema_identity_changes_when_an_equal_size_copy_moves(monkeypatch, tmp_path):
    import os

    packaged, source = tmp_path / "package", tmp_path / "source"
    monkeypatch.setattr(registry, "_PACKAGED_SCHEMAS", packaged)
    monkeypatch.setattr(registry, "_SOURCE_SCHEMAS", source)
    for directory in (packaged, source):
        directory.mkdir()
        (directory / "wire.json").write_bytes(b"{}")
        os.utime(directory / "wire.json", ns=(1000000000, 1000000000))
    assert registry._schema_revision("wire.json") == (str(packaged / "wire.json"), 1000000000, 2)
    (packaged / "wire.json").unlink()
    assert registry._schema_revision("wire.json") == (str(source / "wire.json"), 1000000000, 2)
    (source / "wire.json").unlink()
    with pytest.raises(FileNotFoundError) as missing:
        registry._schema_path("wire.json")
    assert f"searched {packaged}, {source}" in str(missing.value)


def test_overfull_selected_files_document_names_the_affected_access():
    roots = ["/source"] * (snapshot.MAX_PUBLISHED_INPUT_ROOTS + 1)
    with pytest.raises(ValueError) as error:
        snapshot.selected_files_document(roots)
    assert "selected-file roots" in str(error.value)
    assert "one no client can check a source against" in str(error.value)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_non_json_numbers_cannot_supply_request_identity_or_job_results(constant):
    raw = '{"requestId":"preserve-me","value":' + constant + "}"
    assert job_codec._request_id_from_text(raw, 1024) == "invalid"
    with pytest.raises(RuntimeError, match="job result reply is not valid JSON"):
        job_codec._validated_result_reply(raw)


def test_invalid_replies_explain_the_broken_wire_contract():
    with pytest.raises(RuntimeError, match="job acknowledgement violates contract: .*status"):
        job_codec._acknowledgement_reply("request", "job", "invalid-status", "ok", "ready", 1)
    with pytest.raises(RuntimeError, match="job result reply violates contract: .*required"):
        job_codec._validated_result_reply("{}")


def test_acknowledgement_encoder_itself_refuses_nonfinite_numbers(monkeypatch):
    # Exercise the JSON encoder's independent guarantee if a schema admits a number.
    monkeypatch.setattr(job_codec, "validate_document", lambda *_args: ())
    with pytest.raises(ValueError, match="JSON"):
        job_codec._acknowledgement_reply("request", "job", "accepted", "ok", "ready", float("nan"))


@pytest.mark.parametrize("job_id", ["", 31])
def test_result_reply_normalizes_invalid_job_identity(job_id):
    reply = job_codec._result_reply("request", job_id, "missing", "unknown", "missing", 1)
    assert json.loads(reply)["jobId"] == "unknown"
