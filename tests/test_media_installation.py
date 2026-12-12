from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pytest

import omnitensor.media_installation as installation
import omnitensor.ocr_installation as ocr_installation
from omnitensor.media_installation import (
    MediaArtifactSources,
    install_media_artifacts,
)
from omnitensor.ocr_installation import OcrArtifactSources
from omnitensor.plugins.artifact_installation import (
    PinnedArtifactInstallationError,
    PinnedSourceErrors,
    installed_artifact_document,
    run_installation_cli,
    verify_pinned_source,
)
from omnitensor.plugins.artifacts import ArtifactReference


def _source(tmp_path: Path, name: str, content: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(content)
    return path.resolve()


def _small_contract(tmp_path: Path, monkeypatch):
    content = {
        "vision": b"vision",
        "projector": b"projector",
        "speech": b"speech",
        "default-vision": b"default-vision",
        "default-projector": b"default-projector",
        "ocr-det": b"7767517-det",
        "ocr-det-bin": b"det-weights",
        "ocr-rec": b"7767517-rec",
        "ocr-rec-bin": b"rec-weights",
        "ocr-keys": b"a\nb\n",
    }
    paths = {name: _source(tmp_path, f"{name}.bin", value) for name, value in content.items()}
    projector_digest = hashlib.sha256(content["projector"]).hexdigest()
    vision = ArtifactReference(
        "vision-test",
        "1.0.0",
        "gguf",
        hashlib.sha256(content["vision"]).hexdigest(),
        (("mmproj.gguf", projector_digest),),
    )
    speech = ArtifactReference(
        "speech-test",
        "1.0.0",
        "ggml-whisper",
        hashlib.sha256(content["speech"]).hexdigest(),
    )
    default_vision = ArtifactReference(
        "default-vision-test",
        "1.0.0",
        "gguf",
        hashlib.sha256(content["default-vision"]).hexdigest(),
        (("mmproj.gguf", hashlib.sha256(content["default-projector"]).hexdigest()),),
    )
    monkeypatch.setattr(installation, "VISION_REFERENCE", vision)
    monkeypatch.setattr(installation, "DEFAULT_VISION_REFERENCE", default_vision)
    monkeypatch.setattr(
        installation, "DEFAULT_VISION_MODEL_SIZE_BYTES", len(content["default-vision"])
    )
    monkeypatch.setattr(
        installation, "DEFAULT_VISION_PROJECTOR_SIZE_BYTES", len(content["default-projector"])
    )
    monkeypatch.setattr(installation, "SPEECH_REFERENCE", speech)
    monkeypatch.setattr(installation, "VISION_MODEL_SIZE_BYTES", len(content["vision"]))
    monkeypatch.setattr(installation, "VISION_PROJECTOR_SIZE_BYTES", len(content["projector"]))
    monkeypatch.setattr(installation, "SPEECH_MODEL_SIZE_BYTES", len(content["speech"]))
    ocr_det = ArtifactReference(
        "ocr-det-test",
        "1.0.0",
        "ncnn",
        hashlib.sha256(content["ocr-det"]).hexdigest(),
        (("model.bin", hashlib.sha256(content["ocr-det-bin"]).hexdigest()),),
    )
    ocr_rec = ArtifactReference(
        "ocr-rec-test",
        "1.0.0",
        "ncnn",
        hashlib.sha256(content["ocr-rec"]).hexdigest(),
        (
            ("labels.txt", hashlib.sha256(content["ocr-keys"]).hexdigest()),
            ("model.bin", hashlib.sha256(content["ocr-rec-bin"]).hexdigest()),
        ),
    )
    monkeypatch.setattr(ocr_installation, "OCR_DET_REFERENCE", ocr_det)
    monkeypatch.setattr(ocr_installation, "OCR_REC_REFERENCE", ocr_rec)
    monkeypatch.setattr(ocr_installation, "OCR_DET_SIZE_BYTES", len(content["ocr-det"]))
    monkeypatch.setattr(ocr_installation, "OCR_DET_BIN_SIZE_BYTES", len(content["ocr-det-bin"]))
    monkeypatch.setattr(ocr_installation, "OCR_REC_SIZE_BYTES", len(content["ocr-rec"]))
    monkeypatch.setattr(ocr_installation, "OCR_REC_BIN_SIZE_BYTES", len(content["ocr-rec-bin"]))
    monkeypatch.setattr(ocr_installation, "OCR_DICTIONARY_SIZE_BYTES", len(content["ocr-keys"]))
    sources = MediaArtifactSources(
        paths["vision"],
        paths["projector"],
        paths["speech"],
        paths["default-vision"],
        paths["default-projector"],
        OcrArtifactSources(
            paths["ocr-det"],
            paths["ocr-det-bin"],
            paths["ocr-rec"],
            paths["ocr-rec-bin"],
            paths["ocr-keys"],
        ),
    )
    return content, paths, sources, vision, speech


def test_installer_verifies_and_installs_pinned_vision_and_speech(tmp_path, monkeypatch):
    _content, _paths, sources, vision, speech = _small_contract(tmp_path, monkeypatch)

    receipt = install_media_artifacts(
        tmp_path / "artifacts",
        sources,
        accepted_model_license="Apache-2.0",
        accepted_whisper_license="MIT",
    )

    assert receipt["licensesAccepted"] == {"qwen": "Apache-2.0", "whisper": "MIT", "ocr": "MIT"}
    assert [item["id"] for item in receipt["artifacts"]] == [
        vision.id,
        "default-vision-test",
        speech.id,
        "ocr-det-test",
        "ocr-rec-test",
    ]
    assert receipt["artifacts"][0]["companions"] == vision.declared_companions
    assert all(Path(item["path"]).is_file() for item in receipt["artifacts"])


@pytest.mark.parametrize(
    ("qwen", "whisper"),
    [("", "MIT"), ("Apache-2.0", ""), ("MIT", "Apache-2.0")],
)
def test_installer_requires_exact_license_acceptance(tmp_path, qwen, whisper):
    sources = MediaArtifactSources(
        *(tmp_path / name for name in ("a", "b", "c", "d", "e")),
        OcrArtifactSources(*(tmp_path / name for name in ("f", "g", "h", "i", "j"))),
    )

    with pytest.raises(PinnedArtifactInstallationError, match="explicitly name Apache-2.0 and MIT"):
        install_media_artifacts(
            tmp_path / "artifacts",
            sources,
            accepted_model_license=qwen,
            accepted_whisper_license=whisper,
        )


def test_all_sources_verify_before_store_creation(tmp_path, monkeypatch):
    _content, paths, sources, _vision, _speech = _small_contract(tmp_path, monkeypatch)
    paths["speech"].write_bytes(b"substituted")

    class UnexpectedInstaller:
        def __init__(self, _root):
            raise AssertionError("store touched before all source verification")

    monkeypatch.setattr(installation, "ArtifactInstaller", UnexpectedInstaller)
    with pytest.raises(PinnedArtifactInstallationError, match="size does not match"):
        install_media_artifacts(
            tmp_path / "artifacts",
            sources,
            accepted_model_license="Apache-2.0",
            accepted_whisper_license="MIT",
        )


def test_source_verifier_refuses_missing_relative_size_and_digest(tmp_path, monkeypatch):
    with pytest.raises(PinnedArtifactInstallationError, match="unavailable"):
        installation._verify_source(tmp_path / "missing", "0" * 64, 1)

    monkeypatch.chdir(tmp_path)
    relative = Path("relative.bin")
    relative.write_bytes(b"model")
    digest = hashlib.sha256(b"model").hexdigest()
    with pytest.raises(PinnedArtifactInstallationError, match="absolute regular"):
        installation._verify_source(relative, digest, 5)
    with pytest.raises(PinnedArtifactInstallationError, match="size does not match"):
        installation._verify_source(relative.resolve(), digest, 6)
    with pytest.raises(PinnedArtifactInstallationError, match="digest does not match"):
        installation._verify_source(relative.resolve(), "0" * 64, 5)


def test_shared_verifier_preserves_alias_monkeypatch_and_symlink_contract(tmp_path, monkeypatch):
    assert str(PinnedArtifactInstallationError("refused")) == "refused"
    content = b"model"
    source = _source(tmp_path, "source.bin", content)
    symlink = tmp_path / "source-link.bin"
    symlink.symlink_to(source)
    digest = hashlib.sha256(content).hexdigest()
    errors = PinnedSourceErrors("missing", "regular", "size", "digest")

    verify_pinned_source(symlink, digest, len(content), errors=errors)

    observed = []
    monkeypatch.setattr(
        installation,
        "file_digest",
        lambda path: observed.append(path) or digest,
    )
    installation._verify_source(source, digest, len(content))
    assert observed == [source]

    class HookError(PinnedArtifactInstallationError):
        pass

    monkeypatch.setattr(installation, "PinnedArtifactInstallationError", HookError)
    monkeypatch.setattr(installation, "file_digest", lambda _path: "0" * 64)
    with pytest.raises(HookError, match="digest does not match"):
        installation._verify_source(source, digest, len(content))

    symlink.unlink()
    symlink.symlink_to(tmp_path / "missing.bin")
    with pytest.raises(PinnedArtifactInstallationError, match="missing"):
        verify_pinned_source(symlink, digest, len(content), errors=errors)


def test_shared_verifier_preserves_optional_size_and_exact_refusal_messages(tmp_path, monkeypatch):
    content = b"model"
    source = _source(tmp_path, "source.bin", content)
    digest = hashlib.sha256(content).hexdigest()
    errors = PinnedSourceErrors("missing", "regular", "size", "digest")

    verify_pinned_source(source, digest, None, errors=errors)
    with pytest.raises(PinnedArtifactInstallationError) as size:
        verify_pinned_source(source, digest, len(content) + 1, errors=errors)
    assert str(size.value) == "size"

    monkeypatch.chdir(tmp_path)
    with pytest.raises(PinnedArtifactInstallationError) as relative:
        verify_pinned_source(Path(source.name), digest, len(content), errors=errors)
    assert str(relative.value) == "regular"


def test_shared_receipt_and_cli_have_direct_stable_contracts(tmp_path, capsys):
    reference = ArtifactReference(
        "model",
        "1.0.0",
        "gguf",
        "a" * 64,
        (("tokenizer.json", "b" * 64),),
    )
    path = tmp_path / "model.gguf"
    with_companions = installed_artifact_document(reference, path, include_companions=True)
    without_companions = installed_artifact_document(reference, path, include_companions=False)
    assert list(with_companions) == [
        "id",
        "version",
        "format",
        "sha256",
        "path",
        "companions",
    ]
    assert with_companions["companions"] == {"tokenizer.json": "b" * 64}
    assert list(without_companions) == ["id", "version", "format", "sha256", "path"]

    parser = argparse.ArgumentParser()
    parser.add_argument("--value", required=True)
    run_installation_cli(
        parser,
        ["--value", "kept"],
        lambda arguments: {"z": arguments.value, "a": "first"},
        errors=(PinnedArtifactInstallationError,),
    )
    assert capsys.readouterr().out == '{"a":"first","z":"kept"}\n'

    def refused(_arguments):
        raise PinnedArtifactInstallationError("refused")

    with pytest.raises(SystemExit) as error:
        run_installation_cli(
            parser,
            ["--value", "kept"],
            refused,
            errors=(PinnedArtifactInstallationError,),
        )
    assert str(error.value) == "refused"
    assert isinstance(error.value.__cause__, PinnedArtifactInstallationError)


def test_parser_exposes_exact_paths_and_licenses():
    actions = {
        action.dest: (tuple(action.option_strings), action.type, action.required)
        for action in installation._parser()._actions
        if action.dest != "help"
    }
    assert actions == {
        "artifact_root": (("--artifact-root",), Path, True),
        "vision_model": (("--vision-model",), Path, True),
        "vision_projector": (("--vision-projector",), Path, True),
        "default_vision_model": (("--default-vision-model",), Path, True),
        "default_vision_projector": (("--default-vision-projector",), Path, True),
        "speech_model": (("--speech-model",), Path, True),
        "ocr_det_param": (("--ocr-det-param",), Path, True),
        "ocr_det_bin": (("--ocr-det-bin",), Path, True),
        "ocr_rec_param": (("--ocr-rec-param",), Path, True),
        "ocr_rec_bin": (("--ocr-rec-bin",), Path, True),
        "ocr_dictionary": (("--ocr-dictionary",), Path, True),
        "accept_model_license": (("--accept-model-license",), None, True),
        "accept_whisper_license": (("--accept-whisper-license",), None, True),
    }


def test_cli_passes_sources_and_prints_receipt(tmp_path, monkeypatch, capsys):
    observed = {}

    def fake_install(root, sources, **licenses):
        observed.update(root=root, sources=sources, licenses=licenses)
        return {"version": 1, "artifacts": []}

    monkeypatch.setattr(installation, "install_media_artifacts", fake_install)
    values = [
        (tmp_path / name).resolve()
        for name in (
            "vision",
            "projector",
            "speech",
            "default-vision",
            "default-projector",
            "ocr-det",
            "ocr-det-bin",
            "ocr-rec",
            "ocr-rec-bin",
            "ocr-keys",
        )
    ]
    installation.main(
        [
            "--artifact-root",
            str(tmp_path / "artifacts"),
            "--vision-model",
            str(values[0]),
            "--vision-projector",
            str(values[1]),
            "--speech-model",
            str(values[2]),
            "--default-vision-model",
            str(values[3]),
            "--default-vision-projector",
            str(values[4]),
            "--ocr-det-param",
            str(values[5]),
            "--ocr-det-bin",
            str(values[6]),
            "--ocr-rec-param",
            str(values[7]),
            "--ocr-rec-bin",
            str(values[8]),
            "--ocr-dictionary",
            str(values[9]),
            "--accept-model-license",
            "Apache-2.0",
            "--accept-whisper-license",
            "MIT",
        ]
    )
    assert observed["sources"] == MediaArtifactSources(*values[:5], OcrArtifactSources(*values[5:]))
    assert observed["licenses"] == {
        "accepted_model_license": "Apache-2.0",
        "accepted_whisper_license": "MIT",
    }
    assert json.loads(capsys.readouterr().out) == {"version": 1, "artifacts": []}


def test_cli_surfaces_stable_refusal(tmp_path, monkeypatch):
    def refused(*_args, **_kwargs):
        raise PinnedArtifactInstallationError("refused")

    monkeypatch.setattr(installation, "install_media_artifacts", refused)
    argv = ["--artifact-root", str(tmp_path)]
    for option in (
        "--vision-model",
        "--vision-projector",
        "--speech-model",
        "--default-vision-model",
        "--default-vision-projector",
        "--ocr-det-param",
        "--ocr-det-bin",
        "--ocr-rec-param",
        "--ocr-rec-bin",
        "--ocr-dictionary",
    ):
        argv.extend((option, str(tmp_path / option[2:])))
    argv.extend(("--accept-model-license", "Apache-2.0"))
    argv.extend(("--accept-whisper-license", "MIT"))
    with pytest.raises(SystemExit, match="refused"):
        installation.main(argv)


def test_pinned_references_match_catalogs():
    root = Path(__file__).parents[1]
    qwen = json.loads((root / "generation-models/qwen2-5-vl-7b.json").read_text())
    whisper = json.loads((root / "generation-models/whisper-small.json").read_text())
    sources = {item["role"]: item for item in qwen["sources"]}

    assert installation.VISION_REFERENCE.sha256 == sources["model"]["sha256"]
    assert sources["model"]["sizeBytes"] == installation.VISION_MODEL_SIZE_BYTES
    assert (
        installation.VISION_REFERENCE.declared_companions["mmproj.gguf"]
        == (sources["projector"]["sha256"])
    )
    assert sources["projector"]["sizeBytes"] == installation.VISION_PROJECTOR_SIZE_BYTES
    assert installation.SPEECH_REFERENCE.sha256 == whisper["source"]["sha256"]
    assert whisper["source"]["sizeBytes"] == installation.SPEECH_MODEL_SIZE_BYTES
