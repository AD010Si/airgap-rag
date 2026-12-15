"""Reranker depth vs recall and latency, failures of the best system, and refusal thresholds on the
reranker's top score. Uses the cached embeddings from eval_retrieval.py.

    python scripts/rerank_depth.py      # -> docs/results/rerank_depth.md
"""
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from airgap.retrieve import BM25, Dense, Reranker, load_chunks, rrf  # noqa: E402
from check_questions import load_questions  # noqa: E402


def main():
    chunks = load_chunks()
    qs = load_questions()
    bm = BM25(chunks)
    de = Dense(chunks, header=True, cache="outputs/emb_bge-small_hdr.npy")
    rr = Reranker()
    rr.rerank("warm up", chunks, [(0, 0)], k=1)
    cand = {q["id"]: rrf(bm.search(q["question"], 50), de.search(q["question"], 50)) for q in qs}
    md = ["| Rerank depth | Recall@1 | Recall@5 | MRR@10 | Rerank time / query |", "|---:|---:|---:|---:|---:|"]
    best = {}
    for depth in (5, 10, 20, 30):
        hits, lat = [], []
        for q in qs:
            t = time.perf_counter(); res = rr.rerank(q["question"], chunks, cand[q["id"]][:depth], k=10); lat.append(time.perf_counter() - t)
            if depth == 20:
                best[q["id"]] = res
            if q["type"] == "answerable":
                r = next((i + 1 for i, (c, _) in enumerate(res) if chunks[c]["cite"] in q["gold_list"]), None)
                hits.append(r)
        n = len(hits)
        md.append(f"| {depth} | {sum(1 for h in hits if h == 1) / n:.2f} | {sum(1 for h in hits if h and h <= 5) / n:.2f} | "
                  f"{sum(1 / h for h in hits if h) / n:.3f} | {statistics.median(lat) * 1000:.0f} ms |")
        print(md[-1], flush=True)
    md += ["", "Questions whose gold passage is not in the top 5 (depth 20):", ""]
    for q in qs:
        if q["type"] != "answerable":
            continue
        res = best[q["id"]]
        r = next((i + 1 for i, (c, _) in enumerate(res) if chunks[c]["cite"] in q["gold_list"]), None)
        if not r or r > 5:
            md.append(f"- {q['id']} \"{q['question']}\" gold {q['gold']}; rank {r or '>10'}; top hit {chunks[res[0][0]]['cite']}")
    sa = sorted(best[q["id"]][0][1] for q in qs if q["type"] == "answerable")
    su = sorted(best[q["id"]][0][1] for q in qs if q["type"] == "unanswerable")
    md += ["", "Refusing when the top reranker score is below a threshold (depth 20):", "",
           "| Threshold | Unanswerable refused | Answerable wrongly refused |", "|---:|---:|---:|"]
    for th in (-6, -4, -3, -2, 0):
        md.append(f"| {th} | {sum(s < th for s in su)}/{len(su)} | {sum(s < th for s in sa)}/{len(sa)} |")
    open("docs/results/rerank_depth.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
