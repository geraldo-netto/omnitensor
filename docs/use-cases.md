# Cinnamon workload use cases

OmniTensor ships the same nine version 1 workload manifests as the
`cinnamon-xpuwlm` applet. This gives the runtime and panel one stable profile
catalog: policy commands recognize every built-in ID, defaults match, routing
uses the same accelerator preferences, and snapshots publish the same profiles.

Profile presence is not a claim that an end-to-end ML application ships.
Manifests describe workload identity, policy, routing requirements, and
acceptance gates. Model weights, input collectors, preprocessing,
post-processing, deterministic actions, and result consumers remain separate
trusted integrations unless explicitly listed below.

## Delivered runtime behavior

| Layer | Delivered behavior |
| --- | --- |
| Catalog | Nine schema-valid manifests bundled in source distributions and wheels |
| Policy | Enable/disable, weights 1–5, global pause, durable revision, and optimistic concurrency |
| Routing | Ordered `gpu`, `npu`, `tpu` selection constrained by model format; never CPU fallback |
| Scheduling | Serialized dispatch per backend with weighted soft shares |
| Observation | Contract-valid devices, queue depth, profile state, and routing detail in snapshots |
| Inference pipeline | Version 1 bounded `submit-job`/`cancel-job` control-socket methods and backend scheduler exist; verified artifact dispatch and host use-case pipelines remain readiness-gated |

`idle` with `Ready, but no model is installed` means the catalog profile has no concrete model
selection. `watching` means a manifest names a model format and a compatible
backend route is available. It does not prove model weights are installed,
acceptance measurements passed, or the surrounding host pipeline exists.
`running` means the scheduler is invoking a submitted job, not that a complete
application action succeeded.

## Built-in profiles

Seven of the nine built-in manifests list GPU, NPU and TPU in preference order.
Visual library and low-light enhancement request GPU only. TPU execution is
disabled. Each route requires a selected device and an executor that supports
the model format.

| Profile | Default | Runtime use case | Model and host boundary |
| --- | --- | --- | --- |
| `hardware-health` | enabled, weight 2 | Anomaly scoring over power, UPS, memory, thermal, or service-health features | An opt-in model trained on labelled sensor windows detected 56 of 673 labeled critical intervals on 17 unseen nodes. Independent desktop faults and sufficient recall remain prerequisites for publication. Firmware, shutdown and repair stay under deterministic control. [Sensor trial](../benchmarks/results/hardware-health/marconi100.json) The 256-tree trial detected 119/673 critical windows, with 7,063/53,026 healthy windows flagged. The linear baseline detected 56 with 676 false alerts. Both miss qualification. [Larger-model trial](../benchmarks/results/hardware-health/larger-model.json) |
| `storage-intelligence` | enabled, weight 3 | Storage-pattern classification and anomaly scoring for SMART, I/O, cache, or tiering advice | No bundled model. An opt-in Backblaze Drive Stats producer emits an identity-free portable risk source, but native binding, host validation, pipeline, and device acceptance remain. Destructive storage policy never comes from model output. |
| `resource-scheduler` | enabled, weight 3 | Queue forecasting and advice for placement or background-job timing | An opt-in local recipe fits aggregate history and installs a restricted binding. Chronos and Granite were measured on 32 held-out EC2 samples. The scheduler observer collects queue and kernel aggregates for 30 days. Placement needs labeled alternative decisions and fairness evidence. [Forecast trial](../benchmarks/results/source-production/nab-forecasts.json) |
| `build-advisor` | enabled, weight 2 | Build classification and regression-risk ranking | The approved-metadata producer fitted a four-package Titan model, evaluated on 29 held-out builds and run on Radeon 610M. Matching target-project check labels and independent validation remain prerequisites for binding. Mandatory checks always run. [Build trial](../benchmarks/results/build-advisor/rtptorrent.json) |
| `visual-library` | enabled, weight 2 | Image classification or embedding extraction for tagging and semantic search | Ships a pinned ncnn classifier. A separate CLIP export and persistent index retrieved the correct class for 32 of 34 held-out queries. CLIP assigned known labels to 26 of 36 unfamiliar objects, so automatic tagging remains unqualified. Signed installation, desktop-library and OCR acceptance remain open. [Retrieval](../benchmarks/results/visual-library/met-object-holdout.json) · [Unfamiliar classes](../benchmarks/results/visual-library/met-open-set-tags.json) |
| `low-light-enhancement` | disabled, weight 2 | Bounded enhanced-RGB generation for dark images | The GPU profile requires Retinexformer with float32 tensors of shape `[1,3,256,256]`. A source export matched the portable reference but scored 0.77768 against a paired-target SSIM minimum of 0.8. The artifact was withheld. Licensed representative pairs and named-GPU acceptance remain open. [Export trial](../benchmarks/results/source-production/met-images.json) |
| `network-peripherals` | disabled, weight 2 | Aggregated network or peripheral anomaly scoring | In one public mesh outage the normal-only aggregate producer flagged all 95 observed outage intervals and 13 of 308 observed intervals outside the outage. Another 96 outage slots lacked measurements. Independent outages, per-interface counters and hotplug transitions remain qualification requirements. Responses require an explicit grant. [Mesh trial](../benchmarks/results/network-peripherals/mesh-gateway.json) |
| `desktop-context` | disabled, weight 1 | Context prediction and window-layout suggestions | No bundled model. An opt-in content-free producer scores allowlisted suggestions from explicit confirmations, while native binding and acceptance remain open. The client and Cinnamon validate a request token, retain the target window locally, and expose each proposed action for explicit confirmation. |
| `document-intelligence` | disabled, weight 2 | Private semantic retrieval and grounded answers over explicitly selected documents | No large weights are bundled. MiniLM and BGE remain reviewed portable embedding sources; BGE has an explicit one-shot producer that builds and gates a digest-locked ncnn artifact on a named Vulkan GPU. The external `ask-selected-files` workload builds an ephemeral page/span index and requires exact citations from qualified BGE and Qwen providers. Its frozen public holdout and safety gate passed with BGE-small plus pinned Qwen3-8B-Q4_K_M on the named RX 6600 XT; arbitrary-corpus quality and NPU/TPU lanes are not claimed. Exact duplicates use hashing. |

Visual-library clients can open a request-scoped text index alongside stored
embeddings. Pass immutable bytes from an explicit image selection and
`VulkanOcrExtractionAdapter.image_page` to `VisualLibraryResults.ocr_index`.
Within its async context, `find(phrase)` returns content IDs and matching
lines with pixel rectangles. Matching is case-sensitive. Both
`read:visual-library-index` and `read:visual-library-ocr` are required.
Closing the context releases its lines. The durable embedding index stores
neither OCR text nor coordinates. On 14 public images, 17 distinct queries
retrieved 5 of 20 expected image-line pairs and produced zero wrong-image
hits. The installed profile still needs a qualified encoder and source of
authorized image selections. [Native OCR and search trial](../benchmarks/results/visual-library/ocr-selected-images.json)

Related external workflows remain manual and disabled until their complete
providers advertise readiness. `selected-text-tools` processes only the text
captured by an explicit action; it never monitors clipboard changes or stores
selection history. Its six operations share the generation-provider contract
and return reviewable output plus a digest/span evidence record. Its installed
1.1.0 Vulkan worker passed the frozen five-transformation, 16-case gate on the
RX 6600 XT with Qwen3-8B. Version 1.2 adds questions and records both Qwen/task
pairs as unmeasured until an ask-inclusive run exists. The workload's
configured Qwen model (default `qwen3-5-9b-iq4-xs`)
is primary for English and all routes except explicit Hebrew translation,
which alone uses pinned DictaLM2. Language is never inferred from source text
or fixed globally. Arbitrary-selection quality and NPU/TPU lanes are not
claimed.
`file-organizer` likewise reads only files selected for one manual request and
returns an evidence-bound metadata plan; it cannot move, rename, overwrite,
delete, or invoke commands.

## Low-light acceptance gates

The named low-light model stays disabled by default. Enabling it for production
requires reproducible evidence for every manifest criterion:

- zero CPU fallback during the named hardware Vulkan run;
- portable/native SSIM of at least 0.999 on the frozen holdout;
- paired-target SSIM of at least 0.8;
- zero non-finite or out-of-range native output components;
- median CIEDE2000 color error no greater than 3;
- warm p95 device latency no greater than 50 ms for 256×256 inputs on the
  named RX 6600 XT; and
- end-to-end speedup of at least 1.2 over the documented CPU enhancement
  baseline, including host work.

Record model, compiler, runtime, driver, and host versions; input shape; warm-up;
sample count; preprocessing; post-processing; accuracy dataset; and baseline.
Five additional profiles now have opt-in portable-source producers, while the
document, visual-embedding, resource-foundation-model, and low-light catalogs
contain reviewed pinned candidates. None of those source-only paths is a
qualified installed application: their profile-specific TODO rows retain the
binding, consumer, signing, dataset, and named-device acceptance blockers.
`resource-scheduler` alone has an end-to-end opt-in local forecast path, while
`visual-library` ships a runnable classifier. Neither path satisfies or
weakens these low-light gates.

### Configure the low-light folders safely

Folder configuration is available independently of the still-blocked model and
image pipeline. Create two separate folders, then persist their canonical paths:

```bash
mkdir -p "$HOME/Pictures/Low Light Input" "$HOME/Pictures/Low Light Output"
omnitensor-configure-low-light \
  --input-folder "$HOME/Pictures/Low Light Input" \
  --output-folder "$HOME/Pictures/Low Light Output"
```

Both folders must already exist. The input must be readable, the output must be
writable, and the two roots must be disjoint: they cannot be equal or nested in
either direction. This stronger rule prevents a future watcher from ingesting
its own results. The versioned configuration is stored under
`~/.config/omnitensor/workload-settings/` by default; `--settings-root` selects
another user-owned store. Loading profile 0.2.0 migrates the unchanged 0.1.0
folder document atomically, preserving its paths and incrementing its revision.

The delivery boundary creates a new, fully written output atomically in the
output folder. It refuses an existing filename, including a symlink, and never
renames, overwrites, or deletes the source image. Only its own unpublished
temporary file is cleaned after a failure. The base OmniTensor installation is
sufficient for configuration; image/model dependencies remain subject to the
acceptance gates above. This command configures the workspace—it does not claim
that the currently missing low-light model and pipeline can process images.

## Catalog locations and extension

Built-ins live under `workloads/<id>/manifest.json` in a source checkout and
`omnitensor/workloads/<id>/manifest.json` in an installed wheel. The runtime
also reads user manifests from `OMNITENSOR_WORKLOADS`, defaulting to
`~/.local/share/omnitensor/workloads`. Bundled identities win collisions, so a
user directory cannot replace a built-in profile.

The applet keeps its own declarative catalog. A third-party profile must be
installed in both its applet workload directory and OmniTensor's user workload
directory until a shared installation mechanism is versioned. Keep the same
manifest bytes in both locations. Directory name and manifest `id` must match.
The combined runtime catalog holds however many profiles are installed.

Before adding inference:

1. Select and validate an accelerator-compatible model; never add a CPU path.
2. Build a trusted host adapter that bounds and validates inputs before tensor
   conversion.
3. Submit only allowlisted model paths and validated tensors through an
   in-process application integration; version the control-socket contract
   before exposing job submission to external clients.
4. Keep post-processing, actions, safety limits, authorization, and persistence
   outside model output.
5. Add unit, integration, regression, property, coverage, and changed-function
   mutation gates plus reproducible hardware acceptance measurements.

The canonical manifest and runtime schemas remain under `schemas/`. Coordinate
any incompatible catalog or contract change with `cinnamon-xpuwlm` before
release.

Locally trained model digests cannot be known when a built-in manifest is
packaged. [Local model training](local-training.md) therefore installs a
separate restricted binding: it may replace only model and routing fields for
an existing built-in identity. Profile defaults, permissions, UI, capabilities,
and host responsibilities remain immutable. One portable ONNX fit can produce
matching ncnn GPU and OpenVINO NPU variants; no executable model file itself is
hardware-agnostic, and Edge TPU production still needs a separate fully-int8
TFLite and compiler path.

Detailed bounded collector contracts for the `network-peripherals` profile are
documented in [Network and peripheral collection](network-peripherals.md).

## Accelerator lanes available for qualification

The `gpu > npu > tpu` preference is a routing order, not an availability
claim. What a given host can actually qualify against decides which acceptance
gates can run there.

The GPU lane needs no vendor SDK: `VulkanGpuExecutor` runs `ncnn` models
(`.param` plus sibling `.bin`) through Vulkan compute, so any Mesa RADV/ANV or
NVIDIA driver serves it. Device selection prefers a discrete GPU over an
integrated one and refuses software Vulkan devices such as `llvmpipe` outright
— reporting the backend unavailable rather than silently running inference on
the host CPU, which the no-CPU rule forbids.

`tests/test_vulkan_hardware.py` is the check: it skips when no usable device is
present and otherwise proves the real Vulkan compute path end to end. Run it to
establish whether a host can serve the GPU lane before treating a GPU
acceptance gate as runnable there.

TPU and NPU lanes need their own hardware — a Coral Edge TPU with
`libedgetpu`, or an NPU that OpenVINO reports — and profiles compiled for
those targets cannot be qualified on a GPU without retargeting the model,
which changes the artifact and its tensor contract.
