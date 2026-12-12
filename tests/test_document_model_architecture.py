from __future__ import annotations

import importlib.util
import pickle
import subprocess
import sys
from pathlib import Path

import pytest
from importrules import forbidden_imports

# The tokenizer, the Vulkan runner and their types serve questions rather than
# produce models, so they live in the service package; only the producers that
# use them stayed behind in `training`.
from omnitensor import document_model_runners as runners
from omnitensor import document_model_types as types
from omnitensor.training import document_model_cpu_reference as cpu_reference

ROOT = Path(__file__).parents[1]


def test_document_model_types_pickle_by_their_own_module(tmp_path):
    owners = {
        "DocumentModelError": types.DocumentModelError,
        "TokenizedText": types.TokenizedText,
        "DocumentModelEvidence": types.DocumentModelEvidence,
        "InstalledDocumentModel": types.InstalledDocumentModel,
        "BgeTokenizer": runners.BgeTokenizer,
        "PortableBgeRunner": cpu_reference.PortableBgeRunner,
        "ProducerCpuBgeReferenceRunner": cpu_reference.ProducerCpuBgeReferenceRunner,
        "VulkanBgeRunner": runners.VulkanBgeRunner,
    }
    # Each says where it is defined. They used to claim
    # `omnitensor.training.document_model`, which stopped being true when the
    # trainers became their own distribution: a service-only machine has no
    # such module, so a pickle written by the serving path could not be read
    # back and a traceback named a file that was not installed.
    homes = {
        "DocumentModelError": "omnitensor.document_model_types",
        "TokenizedText": "omnitensor.document_model_types",
        "DocumentModelEvidence": "omnitensor.document_model_types",
        "InstalledDocumentModel": "omnitensor.document_model_types",
        "BgeTokenizer": "omnitensor.document_model_runners",
        "VulkanBgeRunner": "omnitensor.document_model_runners",
        "PortableBgeRunner": "omnitensor.training.document_model_cpu_reference",
        "ProducerCpuBgeReferenceRunner": "omnitensor.training.document_model_cpu_reference",
    }
    for name, owner in owners.items():
        assert owner.__module__ == homes[name]
        assert pickle.loads(pickle.dumps(owner)) is owner
    assert "omnitensor.training" not in pickle.dumps(types.TokenizedText((1,), (1,), (0,))).decode(
        "latin-1"
    )
    assert cpu_reference.PortableBgeRunner.__name__ == "PortableBgeRunner"
    assert cpu_reference.PortableBgeRunner is cpu_reference.ProducerCpuBgeReferenceRunner

    tokens = types.TokenizedText((1,), (1.0,), (0,))
    evidence = types.DocumentModelEvidence(0, "GPU", 2, 1.0, 1.0, 0.0, 1)
    installed = types.InstalledDocumentModel(
        tmp_path / "model", tmp_path / "binding", tmp_path / "report", evidence
    )
    for value in (tokens, evidence, installed):
        assert pickle.loads(pickle.dumps(value)) == value

    with pytest.raises(TypeError, match="missing 1 required positional argument"):
        pickle.loads(pickle.dumps(types.DocumentModelError("code", "detail")))


def test_document_model_leaves_import_independently_and_no_facade_remains():
    served = ("document_model_types", "document_model_runners")
    modules = (
        "document_model_contracts",
        "document_model_cpu_reference",
        "document_model_export",
        "document_model_gate",
        "document_model_installation",
        "document_model_cli",
    )
    script = "\n".join(
        [
            "import importlib, sys",
            *(f"importlib.import_module('omnitensor.{name}')" for name in served),
            *(f"importlib.import_module('omnitensor.training.{name}')" for name in modules),
        ]
    )
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={"PYTHONPATH": str(ROOT / "src")},
        check=True,
    )

    assert importlib.util.find_spec("omnitensor.training.document_model") is None


def test_cpu_reference_owner_is_absent_from_runtime_and_native_modules():
    allowed = {"document_model_installation.py", "source_embeddings.py"}
    owners = {
        Path(violation.rsplit(":", 1)[0]).name
        for violation in forbidden_imports(
            (ROOT / "src/omnitensor/training").glob("*.py"),
            ["omnitensor.training.document_model_cpu_reference"],
            source_root=ROOT / "src",
        )
    }
    assert owners <= allowed

    # The embedder is its own distribution since OMNI-0517: BGE on ncnn shares
    # no code path with llama.cpp, so it left the generation wheel.
    provider = (ROOT / "providers/ncnn-embeddings/src/omnitensor_ncnn_embeddings/bge.py").read_text(
        encoding="utf-8"
    )
    # The provider reaches the runner and its prefix in the service package, not
    # through the trainers: it is part of the serving path and must import on a
    # machine that never installed `omnitensor-training`.
    assert "from omnitensor.document_model_runners import BgeTokenizer, VulkanBgeRunner" in provider
    assert "from omnitensor.document_model_types import QUERY_PREFIX" in provider
    assert "omnitensor.training" not in provider.replace("`omnitensor.training`", "")
    assert "document_model_cpu_reference" not in provider


def test_document_model_cli_entrypoint_names_the_cli_module():
    project = (ROOT / "packaging" / "omnitensor-training" / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert (
        'omnitensor-install-document-model = "omnitensor.training.document_model_cli:main"'
        in project
    )


def test_every_installation_dependency_says_what_it_must_accept():
    """OMNI-0471: seventeen fields annotated `object` documented nothing."""
    import typing

    from omnitensor.training.document_model_installation import (
        DocumentModelInstallationDependencies,
    )

    hints = typing.get_type_hints(DocumentModelInstallationDependencies)
    assert hints, "the dataclass must carry resolvable annotations"
    assert object not in hints.values()
    for name, hint in hints.items():
        assert "Callable" in str(hint), f"{name} is not described as a call"
