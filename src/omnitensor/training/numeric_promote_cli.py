"""Promote a trained numeric ONNX report after a signed, measured Vulkan comparison."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from ..gpu_choice import GpuChoiceError, chosen_gpu, describe, vulkan_request
from ..publisher_identity import load_or_create_publisher_identity
from .compilers import NcnnTargetCompiler, resolve_compiler_tool
from .numeric_parity import NumericVulkanParity
from .numeric_promotion import MAX_NUMERIC_REPORT_BYTES, promote_numeric_training


def _promote(args, workspace: Path):
    # All later reads, compilation and signing use the same private snapshot.
    with args.report.open("rb") as source:
        report_bytes = source.read(MAX_NUMERIC_REPORT_BYTES + 1)
    if len(report_bytes) > MAX_NUMERIC_REPORT_BYTES:
        raise ValueError("numeric report exceeds the size limit")
    report = workspace / "report.json"
    report.write_bytes(report_bytes)
    shutil.copyfile(args.report.parent / "model.onnx", workspace / "model.onnx")
    card = chosen_gpu(args.gpu_device)
    print(f"comparing on {describe(card)}", file=sys.stderr)
    parity = NumericVulkanParity(args.fixture, vulkan_request(card))
    identity = load_or_create_publisher_identity(key_root=args.key_root, trust_root=args.trust_root)
    installed = promote_numeric_training(
        report,
        artifact_id=args.artifact_id,
        variant_versions={"gpu": args.version},
        targets=("gpu",),
        artifact_root=args.artifact_root,
        bindings_root=args.bindings_root,
        compilers=(NcnnTargetCompiler(resolve_compiler_tool("pnnx")),),
        parity_verifier=parity,
        signer=lambda ref, sha: identity.sign(ref, "report:sha256:" + sha),
        trust_verifier=identity.verifier(),
    )
    return {**installed.document(), "device": parity.device_name}


def promote_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--artifact-id", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--bindings-root", type=Path, required=True)
    parser.add_argument(
        "--gpu-device",
        default=None,
        help="card by runtime id (gpu-renderD128); default: the stored default GPU, "
        "else a GPU that drives no display",
    )
    parser.add_argument("--key-root", type=Path)
    parser.add_argument("--trust-root", type=Path)
    args = parser.parse_args(argv)
    try:
        with tempfile.TemporaryDirectory(prefix="omnitensor-numeric-") as directory:
            result = _promote(args, Path(directory))
    except (OSError, ValueError, RuntimeError, ImportError, GpuChoiceError) as error:
        print(f"numeric promotion failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(promote_main())
