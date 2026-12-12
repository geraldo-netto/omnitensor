"""Build, qualify, install, and bind the pinned document model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from omnitensor.preparation import file_digest, install_prepared, prepare_artifact

from ..atomicio import write_json_atomic
from ..document_model_runners import BgeTokenizer, VulkanBgeRunner
from ..document_model_types import (
    MAX_NATIVE_ABSOLUTE_ERROR,
    MIN_NATIVE_COSINE,
    MIN_RETRIEVAL_OVERLAP,
    PROFILE_ID,
    RECIPE_ID,
    DocumentModelError,
    DocumentModelEvidence,
    InstalledDocumentModel,
    native_tensor_contract,
)
from ..executors.vulkan import VulkanDeviceRequest
from ..registry import (
    bundled_workloads_path,
    load_workloads,
    validate_workload_document,
)
from .binding import binding_manifest, model_fragment, native_evidence, publish_binding
from .document_model_contracts import load_bge_holdout, source_path
from .document_model_cpu_reference import _producer_cpu_reference_runner
from .document_model_export import export_bge_ncnn
from .document_model_gate import (
    expected_retrieval_hits,
    maximum_embedding_error,
    report_document,
    write_document_model_report,
)
from .embedding_production import SentenceEmbeddingOnnxExporter, evaluate_embedding_gate
from .production_pipeline import run_production_pipeline


@dataclass(frozen=True, slots=True)
class DocumentModelInstallationDependencies:
    """Everything the document-model build calls out to, named and typed.

    Every field was annotated ``object``, which says nothing: a caller
    substituting one had to read the call site to learn what it must accept,
    and a wrong shape failed somewhere inside the build. The annotations below
    are the contract each collaborator is actually held to.
    """

    #: ``(tokenizer_path) -> BgeTokenizer``
    tokenizer_factory: Callable[[Path], object] = BgeTokenizer
    #: ``(source, name) -> Path`` for one file inside the fetched source
    source_resolver: Callable[[object, str], Path] = source_path
    #: ``(corpus_path) -> (holdout, expected)``
    holdout_loader: Callable[[Path | str], tuple[object, object]] = load_bge_holdout
    #: Constructed with no arguments; the instance exposes ``export(source, path)``
    portable_exporter_type: Callable[[], object] = SentenceEmbeddingOnnxExporter
    #: ``(source, output_dir, sample) -> Path`` of the native graph
    native_exporter: Callable[..., Path] = export_bge_ncnn
    #: ``(model_path, tokenizer) -> runner`` exposing ``embed(text)``
    portable_runner_factory: Callable[[Path, object], object] = _producer_cpu_reference_runner
    #: ``(model_path, tokenizer, *, device) -> runner``
    native_runner_factory: Callable[..., object] = VulkanBgeRunner
    #: ``(holdout, portable_runner, native_runner) -> EmbeddingGateEvidence``
    gate_evaluator: Callable[[object, object, object], object] = evaluate_embedding_gate
    #: ``(holdout, portable_runner, native_runner) -> float``
    maximum_error: Callable[[object, object, object], float] = maximum_embedding_error
    #: ``(holdout, expected, native_runner) -> int``
    expected_hits: Callable[[object, object, object], int] = expected_retrieval_hits
    #: ``(path, *, artifact_id, version, model_format) -> PreparedArtifact``
    preparer: Callable[..., object] = prepare_artifact
    #: ``(path) -> sha256 hex``
    digest: Callable[[Path], str] = file_digest
    #: ``(source, portable_sha, native_sha, holdout, evidence) -> dict``
    report_builder: Callable[..., dict] = report_document
    #: ``(path, document) -> None``
    report_writer: Callable[[Path, dict], None] = write_document_model_report
    #: ``(prepared, artifact_root) -> Path`` where it landed
    installer: Callable[[object, Path | str], Path] = install_prepared
    #: ``(source, artifact, portable_sha, report_sha, evidence, bundled_root) -> dict``;
    #: ``None`` uses this module's own :func:`binding_document`.
    binding_builder: Callable[..., dict] | None = None
    #: ``(path, document, *, prefix) -> None``
    atomic_writer: Callable[..., None] = write_json_atomic


def install_document_model(
    source,
    *,
    corpus_path: Path | str,
    build_root: Path | str,
    artifact_root: Path | str,
    bindings_root: Path | str,
    device: VulkanDeviceRequest,
    bundled_root: Path | None = None,
    dependencies: DocumentModelInstallationDependencies | None = None,
) -> InstalledDocumentModel:
    """Build, gate, digest-install, and bind one GPU BGE-small variant."""
    deps = dependencies or DocumentModelInstallationDependencies()
    if source.recipe.id != RECIPE_ID or source.recipe.profile_ids != (PROFILE_ID,):
        raise DocumentModelError("recipe-incompatible", "recipe is not the BGE document model")
    output = Path(build_root)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = deps.tokenizer_factory(deps.source_resolver(source, "tokenizer"))
    holdout, expected = deps.holdout_loader(corpus_path)
    sample = tokenizer.encode(holdout.queries[0])
    portable = output / "model.reference.onnx"
    report_path = output / "document-model-report.json"
    built = _build_and_gate(
        source,
        deps,
        output=output,
        portable=portable,
        report_path=report_path,
        tokenizer=tokenizer,
        sample=sample,
        holdout=holdout,
        expected=expected,
        device=device,
    )
    prepared, evidence, portable_sha = built.prepared, built.evidence, built.portable_sha
    report_sha = deps.digest(report_path)
    installed = deps.installer(prepared, artifact_root)
    builder = deps.binding_builder or binding_document
    binding = builder(
        source,
        prepared.manifest_fragment(),
        portable_sha,
        report_sha,
        evidence,
        bundled_root,
    )
    binding_path = Path(bindings_root) / PROFILE_ID / "manifest.json"
    publish_binding(
        binding_path,
        binding,
        prefix=".document-model-binding-",
        writer=deps.atomic_writer,
    )
    return InstalledDocumentModel(installed, binding_path, report_path, evidence)


@dataclass(frozen=True, slots=True)
class _BuiltDocumentModel:
    """What the gated build produced, before it is installed and bound."""

    prepared: object
    evidence: DocumentModelEvidence
    portable_sha: str


def _build_and_gate(
    source,
    deps: DocumentModelInstallationDependencies,
    *,
    output: Path,
    portable: Path,
    report_path: Path,
    tokenizer,
    sample,
    holdout,
    expected,
    device: VulkanDeviceRequest,
) -> _BuiltDocumentModel:
    """Export, gate, prepare, and report — leaving nothing behind on a refusal.

    Every output of this sequence is named to the shared production runner, so
    a failed parity gate removes the portable reference and the ncnn pair it
    wrote instead of leaving an operator with a `producer-conflict` they were
    never told about.
    """
    native_outputs = (output / "model.pt", output / "model.ncnn.param", output / "model.ncnn.bin")
    built: dict[str, object] = {}

    def export() -> None:
        deps.portable_exporter_type().export(source, portable)
        built["native"] = deps.native_exporter(source, output, sample)

    def evaluate() -> _BuiltDocumentModel:
        native = built["native"]
        portable_runner = deps.portable_runner_factory(portable, tokenizer)
        native_runner = deps.native_runner_factory(native, tokenizer, device=device)
        gate = deps.gate_evaluator(holdout, portable_runner, native_runner)
        maximum_error = deps.maximum_error(holdout, portable_runner, native_runner)
        expected_hits = deps.expected_hits(holdout, expected, native_runner)
        built["gate"] = gate
        built["maximum_error"] = maximum_error
        built["expected_hits"] = expected_hits
        if not _gate_passed(gate, maximum_error, expected_hits, expected):
            return None  # type: ignore[return-value]
        prepared = deps.preparer(
            native,
            artifact_id=f"{RECIPE_ID}-gpu",
            version=source.recipe.version,
            model_format="ncnn",
        )
        return _BuiltDocumentModel(
            prepared,
            DocumentModelEvidence(
                native_runner.device_index,
                native_runner.device_name,
                gate.vector_count,
                gate.minimum_cosine_similarity,
                gate.minimum_top10_overlap,
                maximum_error,
                expected_hits,
            ),
            deps.digest(portable),
        )

    return run_production_pipeline(
        portable,
        report_path,
        conflict_detail="portable reference output already exists",
        export=export,
        evaluate=evaluate,
        accepted=lambda built_model: built_model is not None,
        rejection_code="native-parity-failed",
        rejection_detail="BGE native retrieval gate did not pass",
        report=lambda built_model: deps.report_builder(
            source,
            built_model.portable_sha,
            built_model.prepared.reference.sha256,
            holdout,
            built_model.evidence,
        ),
        report_prefix=".document-model-report-",
        result=lambda _model, _report, built_model: built_model,
        writer=lambda path, payload, *, prefix: deps.report_writer(path, payload),
        extra_outputs=native_outputs,
        error_factory=DocumentModelError,
    )


def _gate_passed(gate, maximum_error, expected_hits, expected) -> bool:
    return (
        gate.accepted
        and gate.minimum_cosine_similarity >= MIN_NATIVE_COSINE
        and gate.minimum_top10_overlap >= MIN_RETRIEVAL_OVERLAP
        and maximum_error <= MAX_NATIVE_ABSOLUTE_ERROR
        and expected_hits == len(expected)
    )


def binding_document(
    source,
    artifact,
    portable_sha,
    report_sha,
    evidence,
    bundled_root,
    *,
    root_provider=bundled_workloads_path,
    workload_loader=load_workloads,
    workload_validator=validate_workload_document,
) -> dict:
    def variants() -> dict:
        model = model_fragment(
            artifact,
            fully_quantized=False,
            minimum_compiler_version="20260526",
            minimum_runtime_version="1.0.20260526",
            tensor_contract=native_tensor_contract(source.recipe),
            output_contract={"kind": "embedding"},
            training_contract={
                "version": 1,
                "profileId": PROFILE_ID,
                "recipe": RECIPE_ID,
                "reportSha256": report_sha,
                "taskSemanticsSha256": source.recipe.document_sha256,
            },
            evidence=native_evidence(
                portable_sha256=portable_sha,
                native_sha256=artifact["sha256"],
                report_sha256=report_sha,
                samples=evidence.samples,
                maximum_absolute_error=evidence.maximum_absolute_error,
                tolerance=MAX_NATIVE_ABSOLUTE_ERROR,
                compiler_report_sha256=None,
                named_device_accepted=False,
            ),
        )
        return {"gpu": model}

    return binding_manifest(
        PROFILE_ID,
        variants,
        lane_order=("gpu",),
        plural=False,
        root=bundled_root or root_provider(),
        load=workload_loader,
        validate=workload_validator,
        error_type=DocumentModelError,
    )
