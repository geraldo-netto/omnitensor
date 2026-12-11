# Vision scene facts — 2026-11-15

OMNI-0660. Exact visible text was the only vision oracle. Both GPU-layer
settings in the [2026-10-21 audit](../gpu-layer-audit/README.md) read 3/3
fixtures exactly and described a "thin horizontal black line" and "black
borders on both sides" on plain white images. `omnitensor.benchmark.scene`
adds oracles read from each image's own pixels, never from a model:

- `no-invented-marks`: a border, drawn frame, outline, underline, stripe or
  drawn line is named while no ink reaches an edge;
- `position`: the content is placed on the side opposite the ink and never on
  the ink's own side;
- `orientation`: vertical or rotated content is claimed for a horizontal ink
  block, or the reverse;
- `medium` (OMNI-0663): a screen or display, a photograph, or a document is
  claimed that the fixture is not. This fact cannot come from the pixels, so
  it comes from how each fixture is built: every one here is a white canvas
  with text put on it (and, for the controls, one drawn frame or rule), which
  `probe.py` states as `PRINTED_ON_WHITE`.

Silence never fails a rule: these catch inventions, not omissions.

## Archived audit outputs, rescored

Applied to the saved `vision.json` descriptions with no new generation:
exact text stays 3/3 at both settings (the narrow claim stands), and scene
facts are 1/3 at both. `invoice` and `rotated` invent marks; `upright` passes.
`tests/test_benchmark_scene.py` pins this.

## Prompt and model changes, evaluated

[`probe.py`](probe.py) last ran on 2026-12-11, after the `medium` oracle was
added, on the RX 6600 XT at the all-layer production
default, holding the service's accelerator lease throughout. It used the
audit's three fixtures plus two positive controls that really are framed or
ruled, so naming a mark that is drawn is shown to pass. Only the system
message varies between prompt variants. Raw outputs are in
[`results.json`](results.json).

| model | system prompt | exact text | scene facts |
| --- | --- | --- | --- |
| Qwen3.5-9B Q4_K_M (default) | production | 5/5 | 3/5 |
| Qwen3.5-9B Q4_K_M | production + "describe only marks that are drawn" | 5/5 | 3/5 |
| Qwen3.5-9B Q4_K_M | production + "mention a border only when one is drawn" | 5/5 | 2/5 |
| Qwen2.5-VL-7B | production | 5/5 | 2/5 |

Neither prompt variant reduces the 9B's invented marks. Naming the failure
made it worse: it then invented lines on the upright fixture too. Text
accuracy held at 5/5 throughout. No prompt change is adopted.

Before the `medium` oracle the 7B scored 5/5 on the same descriptions. It
mostly says less: it never states the rotated text's orientation, and it
called the plain fixtures "a document displaying an invoice" and, twice, "a
digital display showing a meeting scheduled for 2 PM". The rerun reproduced
every description of both models word for word; only the 7B's tally moved,
to 2/5, all three failures on `medium`. Every 9B failure is still
`no-invented-marks`; it claims no medium. Silence still never fails, so the
7B's omissions cost it nothing. No model change follows from this run. Five
synthetic images establish neither general description quality nor
equivalence between models.

Reproduce from the OmniTensor checkout on an otherwise idle GPU:

```sh
.venv/bin/python -u benchmarks/results/vision-scene/probe.py
```
