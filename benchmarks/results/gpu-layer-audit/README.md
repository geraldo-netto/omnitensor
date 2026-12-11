# GPU layer comparison — 2026-10-21

Keep the all-layer default. The owner requested retaining test improvements
and reverting runtime changes without both quality and performance gains.
The temporary 20-layer service setting was removed from the checkout and
installed unit. A fresh xpuwlm request succeeded after rollback; the
[installed worker receipt](service-worker-load-all.json) reports 33/33 layers
for both Qwen and DictaLM, with `cpuFallback: false`. The service retains its
existing selected-input root setting.

## Measurements

AMD Ryzen 9 7945HX, RX 6600 XT / RADV NAVI23, 8 GB VRAM, Linux x86_64.
Text uses Qwen3.5-9B IQ4_XS; vision uses Qwen3.5-9B Q4_K_M and its F16
projector. Both use the installed, Vulkan-enabled llama-cpp-python 0.3.34
native libraries: development and service `libllama.so` and
`libggml-vulkan.so` SHA-256 values matched. Model identities are in
[model hashes](model-hashes.txt) and the worker receipts.

| Workload | All layers | 20 layers | Quality on these cases |
| --- | --- | --- | --- |
| Selected text, 10 cases | 16.22 s/case | 24.03 s/case | 9/10 for both; every returned document identical |
| Selected-file questions, 10 cases | 17.66 s/case | 24.45 s/case | 10/10 for both; 8/10 returned documents identical |
| Vision, 3 images | 4.13 s/image | 9.01 s/image | Exact text 3/3 for both; scene descriptions differ |

Across the 20 equally weighted text cases, 20-layer placement took about 43%
longer. Vision took about 2.18 times as long. No measured quality gain offsets
these regressions. Initial native text load was 2.09 s at all layers and
1.66 s at 20; these short, warm-cache loads do not offset request latency.
See the original [20-layer text export](../gpu-layers-20/benchmark.json),
[all-layer text export](../gpu-layers-all/benchmark.json),
[corrected text scoring](text-rescored.json), and [vision outcomes](vision.json).

Observed system-wide RX 6600 XT VRAM maxima were 5.40 GiB for text at all
layers and 3.84 GiB at 20, about 29% less. Sampling used the same 50 ms
interval, started after the initial load, and retained maxima only;
[20-layer samples](text-20-memory.json) and [all-layer samples](text-all-memory.json)
record the actual observation windows. These are sampled system-wide maxima,
not complete per-process allocation peaks. Vision's post-frame observations
were about 6.68 GiB at all layers and 5.00 GiB at 20, about 25% less.
Lower VRAM consumption alone did not satisfy the owner's acceptance rule.

The remaining direct-Qwen text failure translates a requested Hebrew passage
into Portuguese at both settings. This benchmark deliberately tests the chosen
Qwen model directly; it does not exercise the product's dedicated DictaLM
Hebrew route. Exact visible text is the vision oracle, with whitespace
normalized. Scene descriptions were retained, not scored: both settings
invent borders or lines on white fixtures. [Scene-fact
oracles](../vision-scene/README.md) (OMNI-0660) now score that: 1/3 at both
settings, with exact text still 3/3. These 20 text cases and three synthetic
images do not establish general model equivalence, multilingual quality, or
long-context performance.

## VulkanOCR and related software

VulkanOCR uses ncnn, which does not read `OMNITENSOR_GPU_LAYERS`. Both settings
produced identical text, confidence, and coordinates for all 42 lines in
`vulkanocr/samples/sample-applet.png`. The CLI confirmed attributable
`drm-engine-compute` activity on the RX 6600 XT in both runs. Five warm reads
had medians of 698 ms and 769 ms respectively; the policy was identical, so
this small, ordered sample does not establish a causal layer-setting effect.
Raw [all-layer-environment output](ocr-all.txt) and
[20-layer-environment output](ocr-20.txt) preserve that evidence.

[Installed-runtime native checks](related-native.json) also produced identical,
finite, 384-value BGE embeddings under both settings. Installed Whisper passed
its native Vulkan load gate. The development venv's different CPU-only
Whisper build correctly refused the same preflight; no CPU fallback was
admitted. Neither BGE nor Whisper uses the llama.cpp layer knob. Speech
accuracy was not compared. xpuwlm and the Cinnamon panel submit/display work
through OmniTensor; they do not own model-layer placement.

The temporary installed [20-layer worker receipt](service-worker-load-20.json)
proves forwarding into real sandboxed Qwen and DictaLM loads. The final
[all-layer receipt](service-worker-load-all.json) proves rollback. Both
requests summarized the same synthetic three-book inventory successfully.

## Measurement corrections and reproduction

Two benchmark defects were reproduced before their fixes and covered by
permanent tests:

- OMNI-0655: generated source references began `case:` although canonical
  answer schemas require `private:`. Correct fixture identities now permit
  exact citations; the strict citation oracle was retained. Early pilots with
  incompatible references were excluded and both text settings rerun.
- OMNI-0657: citation hashes, page numbers, and spans were scored as answer
  prose. Valid absence answers failed invention checks, while metadata could
  mask missing facts. Citation metadata now stays outside content scoring;
  real invented-number and unknown-citation controls still fail.

The text exports preserve the original answers, timings, and pre-OMNI-0657
scores. `text-rescored.json` applies the corrected pure oracle to those same
saved answers and original cases. No generation or timing was replaced during
rescoring. The correction occurs after generation and cannot affect its inputs.
OMNI-0658 later limited nested event/organizer scoring to the fields that state
something; neither workload here returns events or suggestions, so these scores
are unchanged by it.

Run these commands from the OmniTensor checkout, sequentially on an otherwise
quiet selected GPU, with the existing local artifacts and provider imports:

```sh
env OMNITENSOR_GPU_LAYERS=20 .venv/bin/python -u -m omnitensor.benchmark.bench_cli \
  --models qwen3-5-9b-iq4-xs --workloads selected-text-tools,ask-selected-files \
  --device 'RX 6600' --results /tmp/layers-20
env OMNITENSOR_GPU_LAYERS=-1 .venv/bin/python -u -m omnitensor.benchmark.bench_cli \
  --models qwen3-5-9b-iq4-xs --workloads selected-text-tools,ask-selected-files \
  --device 'RX 6600' --results /tmp/layers-all
.venv/bin/python benchmarks/results/gpu-layer-audit/vision-probe.py
```

Vision's fixed fixtures, independent text expectations, settings, and cleanup
are in [vision-probe.py](vision-probe.py). It runs all layers then 20; the text
comparison ran 20 then all. An exploratory vision pass gave similar means
(4.43 s and 10.02 s). Production context windows, temperature 0, seed 0, and
model stop conditions were retained; no output-token ceiling was introduced.
Text uses the production task/adapter path and 32,768-token q8_0 caches;
vision uses its production 8,192-token context. Text request times include
normal model release/reload behavior; initial load is reported separately.
Native runs were on an active desktop with occasional local verification
activity, not a randomized or statistically isolated performance trial.

## Verification and lifetime scope

Final scoped OmniTensor checks passed 328 tests, including native Vulkan
executor tests; provider checks passed 166 text-runtime, 43 media/OCR, and
12 BGE tests. VulkanOCR passed all 270 tests, including live GPU tests.
xpuwlm passed all 908 tests in its installed GTK environment; its existing
deprecated-font warning is tracked as G15. Client/service/panel contract
verification passed before and after rollback. Ruff check/format and systemd
unit validation passed.

Coverage.py 7.15.4 measured `harness.fragments` and `scoring._text_of` at 100%
executable-line coverage; their modules reached 94% and 92%. Permanent bounded
Hypothesis checks cover reference/schema identity and varying citation metadata.
Mutmut 3.7.0 caught all 18 scoped `fragments` mutants and all 11 `_text_of`
mutants, in an isolated local copy using the installed project interpreter.
Vision experiment coverage was 90% for fixture construction and 100% for
memory, load, measure, and main functions. Pytest was 9.1.1; Ruff was 0.16.3.

Changed production helpers are stateless: the caller owns generated fragments
and flattened text for the call/result lifetime; no native resource, callback,
queue, or persistent state was added. Fragment tests preserve cardinality,
unique identities, text and digests, and verify store cleanup on success and
invalid/native-error replies. The vision experiment owns its temporary files
and lease, releases each native adapter synchronously after decoding settles,
and resets the global native logger before its borrowed callback can be freed.
No concurrent decode/release is introduced. Native observations and these
bounded controls are not an unrestricted native memory-safety proof.

The [per-function local estimates](complexity-estimates.json) are at most 6
for every newly added/changed function, including nested test methods. These
are estimates, not SonarQube
measurements. No scanner/analyzer is available locally; OMNI-0653 retains the
missing evidence without downloading tooling. Separate findings remain in
TODO.md for archived report applicability, nested scoring, native diagnostic
backpressure, OCR benchmark cleanup, and scene-description fidelity.
