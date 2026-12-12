# Benchmark results

Accuracy is whole answers that passed every rule their case asked for —
deliberately strict, because a summary with an invented citation is worse
than no summary. The rules column is the partial-credit view; when the two
disagree, read the failures column, which says what actually broke.

Speed is measured on the same generations, at the task's own context and
token budget. Nothing was capped or shortened to make a number look better.

| workload | model | device | correct | accuracy | rules | s/case | chars/s | what failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| event-extraction | qwen3-coder-30b-a3b-instruct-q4-k-m | AMD Radeon RX 6600 XT (RADV NAVI23) | 8/16 | 50% | 78% | 29.4 | 24 | contains (5), event_needs (4), answers-rather-than-refusing (1), at_least (1), event_starts (1) |
