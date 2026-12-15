| Rerank depth | Recall@1 | Recall@5 | MRR@10 | Rerank time / query |
|---:|---:|---:|---:|---:|
| 5 | 0.72 | 0.93 | 0.813 | 481 ms |
| 10 | 0.72 | 0.93 | 0.805 | 1245 ms |
| 20 | 0.75 | 0.95 | 0.830 | 2825 ms |
| 30 | 0.75 | 0.95 | 0.828 | 4307 ms |

Questions whose gold passage is not in the top 5 (depth 20):

- D14 "What kind of work do engineers do to help units survive enemy fires?" gold FM 3-34, para 1-43; rank >10; top hit FM 3-90, para 8-75
- D19 "Why is it a bad idea for a brigade to use its scouts to hold ground like any other battalion?" gold FM 3-98, para 6-18; rank >10; top hit FM 3-98, para 1-100

Refusing when the top reranker score is below a threshold (depth 20):

| Threshold | Unanswerable refused | Answerable wrongly refused |
|---:|---:|---:|
| -6 | 6/8 | 0/40 |
| -4 | 7/8 | 1/40 |
| -3 | 7/8 | 1/40 |
| -2 | 8/8 | 2/40 |
| 0 | 8/8 | 2/40 |
