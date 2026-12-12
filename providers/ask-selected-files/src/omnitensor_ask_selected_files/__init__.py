"""The one workload that embeds as well as generates.

Every other workload wheel is a re-export of a factory in the shared Vulkan
runtime. This one is not, because it needs two distributions: the llama.cpp
generation runtime and the ncnn embedder. Assembling it here is what keeps
ncnn out of the wheel that only generates — the factory used to live beside
the runtime, so the `[documents]` extra put an embedding engine into every
installation that wanted answers.
"""

from omnitensor_ncnn_embeddings import BgeVulkanEmbedder
from omnitensor_vulkan_runtime import QualifiedWorkload, generation_context, hebrew_route

from omnitensor.plugins.document_qa import DocumentQuestionPlugin
from omnitensor.plugins.ocr_extraction import pinned_ocr_adapters

BGE_ARTIFACT_ID = "bge-small-en-v1-5-ask-gpu"


def create() -> QualifiedWorkload:
    bootstrap, store, runtime, model, qualification, router = generation_context(
        "ask-selected-files"
    )
    # The measured Hebrew translation route, exactly as the inline workload
    # wires it: the file side grew the shared operation enum (OMNI-0617
    # stage 2), and an explicit Hebrew translate target rides DictaLM.
    hebrew_router, hebrew_runtime, hebrew_model, hebrew_qualification = hebrew_route(
        bootstrap, store
    )
    bge = bootstrap.require_artifact(BGE_ARTIFACT_ID)
    companions = dict(bge.companions)
    if set(companions) != {"model.bin", "tokenizer.json"}:
        raise RuntimeError("BGE companions are incomplete")
    embedder = BgeVulkanEmbedder(
        bge.path,
        bge.path.parent / "tokenizer.json",
        bge.sha256,
        bootstrap.accelerator_lease_path,
    )
    # Selected images and scanned pages become citable fragments through the
    # VulkanOCR engine (OMNI-0615) — verbatim source text, never a vision
    # model's claim about it. Found rather than required: without the pinned
    # pair the text-layer adapters stand, and a selected image is refused
    # rather than the worker failing to start.
    adapters = pinned_ocr_adapters(bootstrap)
    return QualifiedWorkload(
        DocumentQuestionPlugin(
            embedder,
            router,
            store,
            translation_routes={"Hebrew": hebrew_router},
            adapters=adapters,
        ),
        runtime,
        model.path,
        qualification,
        embedder,
        additional_runtimes=((hebrew_runtime, hebrew_model.path, hebrew_qualification),),
    )


__all__ = ["create"]
