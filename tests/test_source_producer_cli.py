"""OMNI-0259 production requests pass through the real ONNX adapters."""

import hashlib
import json
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from test_embedding_production import _PayloadTransport, _source_model
from tokenizers import Tokenizer, models

from omnitensor.registry import validate_document
from omnitensor.training import source_cli
from omnitensor.training.recipe_fetch import fetch_model_sources
from omnitensor.training.source_request import SourceRequest


def request(recipe="all-minilm-l6-v2"):
    return {
        "version": 1,
        "recipeId": recipe,
        "licenseId": "CC0-1.0",
        "holdout": {"queries": ["clock"], "documents": [f"record {i}" for i in range(11)]},
    }


def install_tiny_recipe(root, recipe_id):
    model = root / "model.onnx"
    _source_model(model)
    tokenizer = Tokenizer(models.WordLevel({"[PAD]": 0, "[UNK]": 1, "clock": 2}, unk_token="[UNK]"))
    payloads = {"model": model.read_bytes(), "tokenizer": tokenizer.to_str().encode()}
    document = json.loads(Path("model-recipes", recipe_id + ".json").read_bytes())
    document["sources"] = [s for s in document["sources"] if s["role"] in payloads]
    by_uri = {}
    for entry in document["sources"]:
        payload = payloads[entry["role"]]
        entry.update(sha256=hashlib.sha256(payload).hexdigest(), sizeBytes=len(payload))
        by_uri[entry["uri"]] = payload
    document["preprocessing"]["artifacts"] = ["tokenizer"]
    recipe = root / (recipe_id + ".json")
    recipe.write_text(json.dumps(document))
    fetch_model_sources(
        recipe,
        root / "sources",
        accepted_license=document["license"]["spdx"],
        transport=_PayloadTransport(by_uri),
    )


@pytest.mark.parametrize("recipe_id", ["all-minilm-l6-v2", "bge-small-en-v1-5"])
def test_real_source_command_publishes_only_after_parity(tmp_path, monkeypatch, capsys, recipe_id):
    install_tiny_recipe(tmp_path, recipe_id)
    monkeypatch.setattr(source_cli, "bundled_model_recipe_root", lambda: tmp_path)
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request(recipe_id)))
    args = [
        str(path),
        "--source-root",
        str(tmp_path / "sources"),
        "--output",
        str(tmp_path / "output"),
    ]
    assert source_cli.main(args) == 0
    output = json.loads(capsys.readouterr().out)
    report = json.loads(Path(output["report"]).read_bytes())
    assert report["recipeId"] == recipe_id
    assert report["holdout"]["corpusSha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["portableSourceGate"]["accepted"]
    before = Path(output["model"]).read_bytes()
    assert source_cli.main(args) == 1
    assert Path(output["model"]).read_bytes() == before


@given(value=st.one_of(st.none(), st.booleans(), st.integers().filter(lambda v: v != 1), st.text()))
def test_source_request_rejects_an_invalid_version(value):
    assert validate_document("source-producer-request.schema.json", {**request(), "version": value})


@pytest.mark.parametrize("patch", [{"recipeId": "../escape"}, {"holdout": {}}, {"extra": True}])
def test_invalid_request_rejected_without_writing_to_the_output(tmp_path, patch):
    path = tmp_path / "request.json"
    path.write_text(json.dumps({**request(), **patch}))
    with pytest.raises(ValueError, match="invalid version"):
        source_cli.produce(path, tmp_path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    ("recipe", "expected"),
    [
        ("all-minilm-l6-v2", "clock"),
        ("bge-small-en-v1-5", "Represent this sentence for searching relevant passages: clock"),
    ],
)
def test_only_bge_queries_receive_the_search_prefix(monkeypatch, tmp_path, recipe, expected):
    from omnitensor.training import source_embeddings

    def inspect(_recipe, _source, _output, holdout, _original, _portable):
        return holdout

    monkeypatch.setattr(source_embeddings, "produce_sentence_embedding", inspect)
    holdout = source_embeddings.produce_embeddings(
        tmp_path, tmp_path, tmp_path, SourceRequest(request(recipe), tmp_path, "a" * 64)
    )
    assert holdout.queries == (expected,)
    assert holdout.documents == tuple(request(recipe)["holdout"]["documents"])


@pytest.mark.parametrize("required", ["--source-root", "--output"])
def test_source_cli_reports_the_missing_required_path(required, capsys):
    other = "--output" if required == "--source-root" else "--source-root"
    with pytest.raises(SystemExit) as failure:
        source_cli.main(["request.json", other, "directory"])
    assert failure.value.code == 2
    assert f"required: {required}" in capsys.readouterr().err


def test_source_cli_dispatches_paths_and_reports_the_error_to_stderr(monkeypatch, capsys):
    def fail(request, source, output):
        assert (request, source, output) == tuple(map(Path, ("request", "source", "out")))
        raise ValueError("unqualified holdout")

    monkeypatch.setattr(source_cli, "produce", fail)
    assert source_cli.main(["request", "--source-root", "source", "--output", "out"]) == 1
    streams = capsys.readouterr()
    assert streams.err == "source production failed: unqualified holdout\n"
    assert streams.out == ""
