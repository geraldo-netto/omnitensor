# Benchmark results

Accuracy is whole answers that passed every rule their case asked for —
deliberately strict, because a summary with an invented citation is worse
than no summary. The rules column is the partial-credit view; when the two
disagree, read the failures column, which says what actually broke.

Speed is measured on the same generations, at the task's own context and
token budget. Nothing was capped or shortened to make a number look better.

| workload | model | device | correct | accuracy | rules | s/case | chars/s | what failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ask-selected-files | dictalm2-hebrew-q4-k-m | AMD Radeon RX 6600 XT (RADV NAVI23) | 3/3 | 100% | 100% | 2.3 | 195 | — |
| selected-text-tools | dictalm2-hebrew-q4-k-m | AMD Radeon RX 6600 XT (RADV NAVI23) | 3/3 | 100% | 100% | 1.9 | 226 | — |
