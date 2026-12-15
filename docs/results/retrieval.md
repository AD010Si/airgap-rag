Questions: 40 answerable (drafted: 40), 8 unanswerable. Corpus: 11,817 chunks. CPU: Intel i3-6006U (2 cores, 2016).

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 | R@5 drafted | Latency / query |
|---|---:|---:|---:|---:|---:|---:|
| BM25, text only | 0.40 | 0.72 | 0.78 | 0.526 | 0.72 | 27 ms |
| BM25 + headings | 0.42 | 0.82 | 0.85 | 0.579 | 0.82 | 28 ms |
| Dense (bge-small), text only | 0.53 | 0.82 | 0.90 | 0.639 | 0.82 | 76 ms |
| Dense (bge-small) + headings | 0.65 | 0.93 | 0.97 | 0.768 | 0.93 | 76 ms |
| Hybrid RRF + headings | 0.62 | 0.93 | 0.93 | 0.738 | 0.93 | 153 ms |
| Hybrid + rerank top 30 (MiniLM-L6) | 0.75 | 0.95 | 0.95 | 0.828 | 0.95 | 4120 ms |

Index build: BM25 (both) 2 s; dense embeddings (with headings) 10 s; dense embeddings (without headings) 2 s.

Reranker top score: answerable median 6.41 (min -4.18); unanswerable median -8.19 (max -2.97).
