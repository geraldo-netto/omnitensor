# Choosing the model a workload runs

Every text workload — `ask-selected-files`, `selected-text-tools`,
`file-organizer`, `event-extraction` — runs whichever model you point it at.
The default is what you get if you never say; it is not a limit.

The shipped text-generation provider uses Vulkan on GPU. The router can accept a separately qualified NPU provider. New NPU work is paused. TPU generation is disabled by the 2026-12-12 backend decision.

## Which models each workload offers

Every generation model in the local library is declared selectable on all four
text workloads (owner decision 2026-12-13), whether or not it was measured
there and whatever it scored: Qwen3.5-4B and 9B, Qwen3-8B, Qwen3-30B-A3B,
Qwen3-Coder-30B-A3B, Qwen3.6-27B, GLM-4.7-Flash, Gemma-4-31B, Qwen3-Next-80B-A3B
and Qwen3-Coder-Next. A model with no measurement is shown as "not measured".
A workload runs a model from the artifact store when the store holds it, and
otherwise straight from the model library directories (see "Models already on
disk"), without copying it.

The larger models do not fit the 8 GiB RX 6600 XT whole. A workload that runs
one needs its GPU-layer budget set in xpuwlm, for example the splits in the
tables below: 16 of 49 layers for the 30B-A3B models, 20 of 65 for the 27B, 14
of 48 for GLM-4.7-Flash and 6 of 49 for Qwen3-Next-80B-A3B. With no budget the
load asks for every layer and fails. Gemma-4-31B hung the card's compute ring
on every workload it was tried on (OMNI-0719).

## Measured choices per workload

These recommendations use one pass on the RX 6600 XT with 32,768 context
tokens and q8_0 KV cache. The three Qwen3.5 candidates loaded all 33 layers.
Each profile accepts its own override in xpuwlm. Reported times are mean
generation times across the listed cases and exclude loading.

| Workload | Recommended model | Correct / cases | Mean seconds per case | Basis |
| --- | --- | --- | --- | --- |
| File questions | Qwen3.5-4B Q4_K_M | 10/10 | 15.91 | The 9B IQ4_XS also scored 10/10, averaging 18.56 s. |
| Selected text | Qwen3.5-4B Q4_K_M | 10/10 | 15.80 | The 9B IQ4_XS also scored 10/10, averaging 18.87 s. |
| Event extraction | Qwen3.5-9B IQ4_XS | 8/16 | 17.33 | The 9B Q4_K_M scored 10/16 but one case ended without an answer, so it is not fit under the ranking rule below and is not recommended on this table. |
| File organizer | Qwen3.5-9B Q4_K_M | 10/10 | 45.04 | The incumbent also scored 10/10, averaging 47.60 s. The 4B scored 9/10. |

The Qwen3-4B Q4_K_M, re-measured on 2026-12-12 under the current answer contract, scored 7/10 on the organizer: three cases ran for about thirty minutes each without producing JSON ([results](../benchmarks/results/qwen3-4b-organizer/benchmark.json)), so it is not declared for `file-organizer`.

Organizer trials used the production file identifiers, evidence spans and
compiled grammar. Earlier trials that omitted these inputs are flagged in
the [local-library comparison](../benchmarks/results/model-library/workload-comparison.json).
## Ranking by workload

Rule, applied mechanically (the same text is `rankingRule` in the comparison file): rank only fit models, meaning the newest usable run answered every case. Order by correct cases over total cases as an exact fraction, higher first; then rules score, higher first (no run records one, so it ties); then mean seconds per case, lower first; then model id alphabetically. Accuracy is never weighed against speed. A model that failed to answer, looped, failed to load or was stopped is left out of the ranking and listed under "not fit" with the reason; its evidence files stay. A model with no measurement on a workload is listed after every measured one, marked "not measured" and ordered by model id; its place says nothing about its accuracy.

### File questions

| Rank | Model | Correct / cases | Mean seconds per case | Layers on GPU |
| --- | --- | --- | --- | --- |
| 1 | `qwen3-5-4b-q4-k-m` | 10/10 | 15.91 | 33/all |
| 2 | `qwen3-5-9b-q4-k-m` | 10/10 | 17.02 | 33/all |
| 3 | `qwen3-5-9b-iq4-xs` | 10/10 | 18.56 | 33/all |
| 4 | `qwen3-coder-30b-a3b-instruct-q4-k-m` | 10/10 | 24.37 | 16/49 |
| 5 | `qwen3-30b-a3b-instruct-2507-q4-k-m` | 10/10 | 27.9 | 16/49 |
| 6 | `qwen3-next-80b-a3b-instruct-q4-k-m` | 10/10 | 59.77 | 6/49 |
| 7 | `qwen3-6-27b-q4-k-m` | 10/10 | 101.04 | 20/65 |
| 8 | `glm-4-7-flash-q4-k-m` | 9/10 | 21.75 | 14/48 |
| 9 | `qwen3-coder-next-q4-k-m` | not measured | — | — |

Not fit:
- `gemma-4-31b-it-qat-q4-0`: device lost: the run hung the RX 6600 XT compute ring (kernel ring timeout and reset, 2026-12-12 22:47 to 22:53) and died with vk::DeviceLostError before answering; see OMNI-0719

### Selected text

| Rank | Model | Correct / cases | Mean seconds per case | Layers on GPU |
| --- | --- | --- | --- | --- |
| 1 | `qwen3-5-4b-q4-k-m` | 10/10 | 15.8 | 33/all |
| 2 | `qwen3-5-9b-q4-k-m` | 10/10 | 17.88 | 33/all |
| 3 | `qwen3-5-9b-iq4-xs` | 10/10 | 18.87 | 33/all |
| 4 | `qwen3-30b-a3b-instruct-2507-q4-k-m` | 10/10 | 23.9 | 16/49 |
| 5 | `glm-4-7-flash-q4-k-m` | 10/10 | 26.24 | 14/48 |
| 6 | `qwen3-6-27b-q4-k-m` | 9/10 | 96.62 | 20/65 |
| 7 | `qwen3-coder-30b-a3b-instruct-q4-k-m` | 7/10 | 25.39 | 16/49 |
| 8 | `qwen3-next-80b-a3b-instruct-q4-k-m` | 7/10 | 43.71 | 6/49 |
| 9 | `qwen3-coder-next-q4-k-m` | not measured | — | — |

Not fit:
- `gemma-4-31b-it-qat-q4-0`: device lost: the run hung the RX 6600 XT compute ring (kernel ring timeout and reset, 2026-12-12 22:47 to 22:53) and died with vk::DeviceLostError before answering; see OMNI-0719

### Event extraction

| Rank | Model | Correct / cases | Mean seconds per case | Layers on GPU |
| --- | --- | --- | --- | --- |
| 1 | `qwen3-5-9b-iq4-xs` | 8/16 | 17.33 | 33/all |
| 2 | `qwen3-coder-30b-a3b-instruct-q4-k-m` | 8/16 | 29.41 | 16/49 |
| 3 | `qwen3-30b-a3b-instruct-2507-q4-k-m` | 5/16 | 21.98 | 16/49 |
| 4 | `qwen3-5-4b-q4-k-m` | 2/16 | 14.72 | 33/all |
| 5 | `qwen3-coder-next-q4-k-m` | not measured | — | — |
| 6 | `qwen3-next-80b-a3b-instruct-q4-k-m` | not measured | — | — |

Not fit:
- `gemma-4-31b-it-qat-q4-0`: device lost: the run hung the RX 6600 XT compute ring (kernel ring timeout and reset, 2026-12-12 22:47 to 22:53) and died with vk::DeviceLostError before answering; see OMNI-0719
- `glm-4-7-flash-q4-k-m`: 14 of 16 cases measured, 2 correct (the two refusal cases; all 12 positive cases failed). event-banner-no-year generated 71 to 74 minutes (857 decode observations) and event-with-registration 25 minutes (295) without an answer and were stopped by this lane; results are read from the run logs, which write no benchmark.json when a run is stopped.
- `qwen3-5-9b-q4-k-m`: 1 of 16 cases ended without an answer
- `qwen3-6-27b-q4-k-m`: disqualified on event-extraction: generation did not end. Case event-time-without-date ran 1220 s (234 decode observations) without an answer, over stopped after more than max(600, 6 x slowest finished case) seconds; the run was stopped by this lane and the model's remaining cases were not run. The 8 finished cases are counted.

### Organizer

| Rank | Model | Correct / cases | Mean seconds per case | Layers on GPU |
| --- | --- | --- | --- | --- |
| 1 | `qwen3-5-9b-q4-k-m` | 10/10 | 45.04 | 33/all |
| 2 | `qwen3-5-9b-iq4-xs` | 10/10 | 47.6 | 33/all |
| 3 | `qwen3-6-27b-q4-k-m` | 10/10 | 279.27 | 20/65 |
| 4 | `qwen3-5-4b-q4-k-m` | 9/10 | 36.18 | 33/all |
| 5 | `qwen3-coder-30b-a3b-instruct-q4-k-m` | 9/10 | 57.04 | 16/49 |
| 6 | `qwen3-30b-a3b-instruct-2507-q4-k-m` | 9/10 | 59.5 | 16/49 |
| 7 | `qwen3-coder-next-q4-k-m` | not measured | — | — |
| 8 | `qwen3-next-80b-a3b-instruct-q4-k-m` | not measured | — | — |

Not fit:
- `gemma-4-31b-it-qat-q4-0`: device lost: the run hung the RX 6600 XT compute ring (kernel ring timeout and reset, 2026-12-12 22:47 to 22:53) and died with vk::DeviceLostError before answering; see OMNI-0719
- `glm-4-7-flash-q4-k-m`: generation did not end: 9 of 10 cases: organize-keeps-names generated for 74 minutes (877 decode observations, no answer) until the owner stopped it; the other nine were rerun with that case excluded through a case directory (the first run's cases 1 to 7 passed 25 to 60 s each too). Per-case seconds exclude loading.

The "not measured" rows come from the owner stopping the measurement on 2026-12-12 to deploy: `qwen3-next-80b-a3b-instruct-q4-k-m` on organizer and event extraction, and `qwen3-coder-next-q4-k-m` on every workload. Measuring them is blocked (OMNI-0672).

## The default, and why

**`qwen3-5-9b-iq4-xs`** since 2026-08-17. The choice was made from this
2026-08-17 comparison on this machine's RX 6600 XT, forty labelled cases, ten
per workload, alongside the models that were default before it:

| workload | Qwen3.5-9B IQ4_XS | Qwen3-8B Q4_K_M | Qwen3-4B Q4_K_M |
| --- | --- | --- | --- |
| ask-selected-files | 9/10 · 18.5s | 9/10 · 68.1s | 9/10 · 37.1s |
| selected-text-tools | **10/10** · 19.4s | 9/10 · 81.4s | 9/10 · 46.3s |
| file-organizer | 8/10 · 39.5s | 8/10 · 168.6s | **10/10** · 80.7s |
| event-extraction | 3/10 | 3/10 | 3/10 |

**That table is not evidence of answer quality** (OMNI-0656). Every answer it
scored broke the answer contract it was generated under: the benchmark fixtures
cited `case:` references where every answer schema required `private:` (fixed
by OMNI-0655), and the organizer answers named files where the contract wanted
`selected-file-N`. The harness never checked, so the counts include answers a
workload would have refused. The event row also measured the version 1 event
contract, which version 2 has since replaced. The table stays as the record of
why the default was chosen; it does not show that one model answers better
than another, and no model is recommended over another for `file-organizer`
on its strength.

[`benchmarks/results/applicability.json`](../benchmarks/results/applicability.json)
labels every archived run: `current` (answers satisfy the contract of their
day and today's), `superseded-contract`, `contract-invalid` or `no-documents`.
Only `current` runs may support a quality claim. The following earlier results used Qwen3.5-9B IQ4_XS on the RX 6600 XT:

| workload | result | run |
| --- | --- | --- |
| selected-text-tools | 9/10 | [all-layer comparison, 2026-10-21](../benchmarks/results/gpu-layer-audit/README.md) |
| ask-selected-files | 10/10 with the OMNI-0657 rescoring, 9/10 as first scored | same |
| event-extraction (version 2) | 8/16 | `event-v2-dated`, `event-v2-confirm` |

The earlier archive contains no current organizer run. The December comparison above
contains contract-valid organizer results for three Qwen3.5 variants.

Seconds are indicative rather than exact: the machine was busy during much of
the measuring, and the same model on the same card has varied by a factor of six
between runs.

## Choosing another one

Per workload, through the control socket's `apply-command` method with the
`set-profile-model` operation — the same surface the desktop client uses.
`expectedRevision` is the policy revision the caller last read from the
published snapshot:

```sh
python3 - <<'PY'
import asyncio, json, time
from omnitensor.socket_transport import call_control

reply = asyncio.run(call_control("apply-command", {
    "version": 2,
    "id": "choose-model",
    "issuedAt": int(time.time() * 1000),
    "operation": "set-profile-model",
    "profileId": "ask-selected-files",
    "value": "qwen3-8b-q4-k-m",
    "expectedRevision": 0,
}))
print(json.dumps(reply, indent=2))
PY
```

The choice is published in the runtime snapshot as the profile's `modelId`, so
the client shows what is actually running rather than what was asked for. The
worker restarts on the change; jobs already running finish on the model they
started with.

To go back to the default, send `null` as the value: the stored choice is
cleared and the workload follows whatever the qualification receipt defaults
to, which is a different fact from having chosen that model.

### Sharing one GPU across workloads

Each generation worker retains its own selected model path. It closes the native model and releases the card lease when a request finishes, including cancellation and failure. The next request pays the load cost again. This lets a worker with a different model use the card while the first worker stays alive.

On 2026-12-12, two live worker processes alternated on one RX 6600 XT with llama-cpp-python 0.3.34. The 4B worker answered an invoice question, the 9B worker summarized selected text, and the original 4B worker answered again. All three answers passed their case rules with 33/33 layers on Vulkan. A separate file handle acquired the same lease immediately after each answer while both workers remained available. The measured loads took 1.57 s, 17.85 s and 1.25 s respectively. These three requests verify handoff and illustrate reload cost, without estimating a typical latency.

## What is installed here

```sh
ls ~/.local/share/omnitensor/artifacts
```

Anything in that store the workload's manifest declares as selectable can be
chosen. Adding one means installing the weights with their pinned digest and
declaring the artifact in the workload's manifest — see
`docs/qwen-workload-installation.md`.

Not every pinned artifact is one of these. A manifest pins everything the
workload *uses*, and most workloads use a model nobody picks: the BGE embedder
behind a document question, DictaLM behind a Hebrew target, Whisper behind a
recording. Every artifact states `"selectable"` explicitly — the manifest
schema refuses one that does not — and those declare `"selectable": false`;
`describe-plugins` publishes that beside each artifact, and
`set-profile-model` refuses them — choosing one would have ended at a worker
that cannot do the work.

Candidates that were measured but not installed live in
`~/.local/share/omnitensor/benchmark-candidates`, and
`benchmarks/results/` holds what each of them scored; `applicability.json`
there says which of those runs may support a quality claim.

## Models already on disk: the model library

A machine often already holds model files somebody downloaded for another
reason. Name those directories once, as machine configuration, separated by
`:` like `PATH` — no path is shipped in the source:

```sh
# ~/.profile, or ~/.config/environment.d/omnitensor.conf without `export`
export OMNITENSOR_MODEL_LIBRARY=/path/to/models:/other/disk/models
```

The service reads the variable at start, so restart it after changing it. A
directory that is not mounted is passed over.

The library is read, never written. Its files keep the names and the
subdirectories they were downloaded into; a file is a catalogued model only
when its published filename, size and SHA-256 are the ones a catalogue in
[`generation-models/`](../generation-models) pins. A file with the right name
and other bytes is reported, not used.

```sh
omnitensor-model-library            # every catalogued file: present, absent, or wrong size
omnitensor-model-library --verify   # read every byte and compare the pinned SHA-256
python -m omnitensor.probe_cli      # sizes the library's catalogued models beside the store
python -m omnitensor.benchmark.bench_cli --list-devices    # render nodes, and which drive a display
python -m omnitensor.benchmark.bench_cli --models qwen3-5-4b-q4-k-m
```

The bench and the prompt trial measure on the default GPU stored in policy,
else on a GPU that drives no display; `--device gpu-renderD128` names another
render node. A Vulkan index or a product name is refused, because neither says
which physical card it is, and the card that drives the monitors is not a place
for a measurement: a hung compute ring resets it and the desktop with it.

The live OCR read is a harness command too, not a test:
`python -m omnitensor.benchmark.ocr_check --models DIR` reads one printed line
through the extraction and media OCR lanes on the same policy card, holding the
bench's per-card lease and confirming the card the engine loaded on before it
reads. It refuses a card that drives a display. `pytest` never loads the OCR
models.

`--library DIR`, repeated for more directories, overrides the setting on each of these. The listing also names
library files no catalogue pins, so nobody mistakes them for usable models.
The bench and the prompt trial run a model from the store when it is
installed there and otherwise from the library, after verifying every byte,
so a result names exactly what it measured.

The running service reads a model a manifest declares from the library in
place when the artifact store does not hold it: the file must have the
catalogue's published filename and size, and its bytes must hash to the pin.
That hash reads the whole file once; the digest is then kept in
`~/.local/state/omnitensor/library-digests.json` by path, size, modification
time and inode, so a restart does not read it again and a replaced file is read
anew. A model that declares companions (a vision projector) still has to be
installed into the store, because the worker finds them beside the model under
the manifest's names (OMNI-0724). To copy a library file into the store
instead, pass its path to the installer (see
`docs/qwen-workload-installation.md`); it streams the complete file and checks
its SHA-256.

| catalogue id | file | weights | fits the 8 GiB RX 6600 XT whole? |
| --- | --- | --- | --- |
| `qwen3-5-4b-q4-k-m` | `Qwen3.5-4B-Q4_K_M.gguf` + `mmproj-F16.gguf` | 2.6 GiB | yes |
| `qwen3-5-9b-q4-k-m` (already catalogued for vision) | `Qwen3.5-9B-Q4_K_M.gguf` + `mmproj-F16.gguf` | 5.3 GiB | yes, 33/33 layers with 32,768 context and q8_0 KV |
| `gemma-4-31b-it-qat-q4-0` | `gemma-4-31B_q4_0-it.gguf` | 16.4 GiB | no |
| `glm-4-7-flash-q4-k-m` | `GLM-4.7-Flash-Q4_K_M.gguf` | 17.1 GiB | no |
| `qwen3-30b-a3b-instruct-2507-q4-k-m` | `Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf` | 17.3 GiB | no |
| `qwen3-coder-30b-a3b-instruct-q4-k-m` | `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf` | 17.3 GiB | no |
| `qwen3-next-80b-a3b-instruct-q4-k-m` | `Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf` | 45.2 GiB | no |
| `qwen3-coder-next-q4-k-m` | `Qwen3-Coder-Next-Q4_K_M.gguf` | 45.2 GiB | no |

"No" is not a refusal. There is no CPU backend, but a declared partial
offload is work (OMNI-0586): those models run on the discrete card with the
layers that do not fit resident in RAM, slower, with the real split reported.
The integrated 610M maps system memory instead; whether a 17–45 GiB model
loads there is unmeasured (OMNI-0672).

## Your machine, your choice

A model you select is your decision, and the runtime will run it. Two things
are still not preferences:

- **A model that does not fit.** Weights plus the KV cache at 32,768 tokens must
  hold on the card. Check before choosing:
  `python -m omnitensor.probe_cli --artifacts ~/.local/share/omnitensor/artifacts`
  A model that overflows does not refuse — it spills into host memory and
  crawls, and the load log claims full offload throughout. On the integrated
  610M the practical ceiling is about 12.5 GiB per process, well under the 45
  GiB of mapped memory it advertises.
- **What the receipt covers.** The prompt, schema and limits a workload runs
  are digest-bound into the qualification receipt, per workload and per model.
  A pair the receipt did not measure — or a task digest that has moved since —
  is reported as uncovered rather than refused, so you can see that your
  choice runs outside the measured evidence while still making it.

Speed follows the card as much as the model. The same 9B answers in about 19
seconds on the discrete RX 6600 XT and roughly twice that on the integrated
610M — so the device choice and the model choice are two independent knobs on
the same trade. (The accuracy of those runs is labelled `contract-invalid`, so
it says nothing about whether the two cards answer equally well.)
