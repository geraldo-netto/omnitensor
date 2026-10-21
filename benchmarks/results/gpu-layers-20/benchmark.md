> Raw export before the OMNI-0657 citation-metadata scoring fix. Use [rescored results](../gpu-layer-audit/text-rescored.json) and [comparison notes](../gpu-layer-audit/README.md) for quality totals. Recorded outputs and timings are preserved.

# Benchmark results

Accuracy is whole answers that passed every rule their case asked for —
deliberately strict, because a summary with an invented citation is worse
than no summary. The rules column is the partial-credit view; when the two
disagree, read the failures column, which says what actually broke.

Speed is measured on the same generations, at the task's own context and
token budget. Nothing was capped or shortened to make a number look better.

| workload | model | device | correct | accuracy | rules | s/case | chars/s | what failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ask-selected-files | qwen3-5-9b-iq4-xs | AMD Radeon RX 6600 XT (RADV NAVI23) | 9/10 | 90% | 97% | 24.4 | 18 | no_invented_numbers (1) |
| selected-text-tools | qwen3-5-9b-iq4-xs | AMD Radeon RX 6600 XT (RADV NAVI23) | 9/10 | 90% | 94% | 24.0 | 20 | contains (1), hebrew (1) |
