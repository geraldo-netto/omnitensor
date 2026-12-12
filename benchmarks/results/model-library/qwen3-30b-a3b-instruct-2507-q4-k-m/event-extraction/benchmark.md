# Benchmark results

Accuracy is whole answers that passed every rule their case asked for —
deliberately strict, because a summary with an invented citation is worse
than no summary. The rules column is the partial-credit view; when the two
disagree, read the failures column, which says what actually broke.

Speed is measured on the same generations, at the task's own context and
token budget. Nothing was capped or shortened to make a number look better.

| workload | model | device | correct | accuracy | rules | s/case | chars/s | what failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| event-extraction | qwen3-30b-a3b-instruct-2507-q4-k-m | AMD Radeon RX 6600 XT (RADV NAVI23) | 5/16 | 31% | 28% | 22.0 | 20 | answers-rather-than-refusing (10), at_least (10), event_starts (8), contains (7), event_needs (4) |
