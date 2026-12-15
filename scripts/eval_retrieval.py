"""Compare retrievers on the evaluation questions: Recall@k, MRR@10 and CPU latency.

    python scripts/eval_retrieval.py            # -> docs/results/retrieval.md, outputs/retrieval_ranks.json

A hit = a retrieved chunk whose citation is one of the question's gold citations.
Unanswerable questions have no hits; for them we record the reranker's top score, which M3 uses
to decide when to refuse.
"""
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from airgap.retrieve import BM25, Dense, Reranker, load_chunks, rrf  # noqa: E402
from check_questions import load_questions  # noqa: E402

KS = (1, 5, 10)
DENSE = "BAAI/bge-small-en-v1.5"
RERANK_DEPTH = 30


def first_hit(ranking, chunks, gold):
    for r, (i, _) in enumerate(ranking[:10]):
        if chunks[i]["cite"] in gold:
            return r + 1
    return None


def main():
    chunks = load_chunks()
    qs = load_questions()
    ans = [q for q in qs if q["type"] == "answerable"]
    os.makedirs("outputs", exist_ok=True)
    built = {}
    t = time.time(); bm = {h: BM25(chunks, header=h) for h in (True, False)}; built["BM25 (both)"] = time.time() - t
    dense = {}
    for h in (True, False):
        t = time.time()
        dense[h] = Dense(chunks, DENSE, header=h, cache=f"outputs/emb_bge-small_{'hdr' if h else 'nohdr'}.npy")
        built[f"dense embeddings ({'with' if h else 'without'} headings)"] = time.time() - t
        print(f"dense index {h}: {built[list(built)[-1]]:.0f}s", flush=True)
    rr = Reranker()

    def hybrid(q, h=True):
        return rrf(bm[h].search(q, 50), dense[h].search(q, 50))

    def reranked(q, h=True):
        return rr.rerank(q, chunks, hybrid(q, h)[:RERANK_DEPTH], k=10, header=h)

    systems = {
        "BM25, text only": lambda q: bm[False].search(q, 10),
        "BM25 + headings": lambda q: bm[True].search(q, 10),
        "Dense (bge-small), text only": lambda q: dense[False].search(q, 10),
        "Dense (bge-small) + headings": lambda q: dense[True].search(q, 10),
        "Hybrid RRF + headings": lambda q: hybrid(q)[:10],
        f"Hybrid + rerank top {RERANK_DEPTH} (MiniLM-L6)": lambda q: reranked(q),
    }
    for f in systems.values():          # warm-up so the first timed query doesn't pay model loading
        f("warm up")
    rows, ranks = [], {}
    for name, f in systems.items():
        hits, lat = [], []
        for q in qs:
            t = time.perf_counter(); res = f(q["question"]); lat.append(time.perf_counter() - t)
            if q["type"] == "answerable":
                hits.append(first_hit(res, chunks, set(q["gold_list"])))
                ranks.setdefault(q["id"], {})[name] = hits[-1]
            else:
                ranks.setdefault(q["id"], {})[name] = None
                if "rerank" in name:
                    ranks[q["id"]]["top_score"] = res[0][1]
            if q["type"] == "answerable" and "rerank" in name:
                ranks[q["id"]]["top_score"] = res[0][1]
        n = len(hits)
        rec = {k: sum(1 for h in hits if h and h <= k) / n for k in KS}
        by_author = {}
        for a in sorted({q["author"] for q in ans}):
            hs = [h for q, h in zip(ans, hits) if q["author"] == a]
            by_author[a] = (sum(1 for h in hs if h and h <= 5) / len(hs), len(hs))
        mrr = sum(1 / h for h in hits if h) / n
        rows.append((name, rec, mrr, statistics.median(lat) * 1000, by_author))
        print(f"{name:45s} R@1 {rec[1]:.2f} R@5 {rec[5]:.2f} R@10 {rec[10]:.2f} MRR {mrr:.3f}  {statistics.median(lat)*1000:6.0f} ms "
              + "  ".join(f"{a} R@5 {v[0]:.2f} (n={v[1]})" for a, v in by_author.items()), flush=True)
    json.dump(ranks, open("outputs/retrieval_ranks.json", "w"), indent=1)

    auth = sorted({q["author"] for q in ans})
    md = [f"Questions: {len(ans)} answerable ({', '.join(f'{a}: {sum(q['author'] == a for q in ans)}' for a in auth)}), "
          f"{len(qs) - len(ans)} unanswerable. Corpus: {len(chunks):,} chunks. CPU: Intel i3-6006U (2 cores, 2016).", "",
          "| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 | " + " | ".join(f"R@5 {a}" for a in auth) + " | Latency / query |",
          "|---|---:|---:|---:|---:|" + "---:|" * len(auth) + "---:|"]
    for name, rec, mrr, ms, ba in rows:
        md.append(f"| {name} | {rec[1]:.2f} | {rec[5]:.2f} | {rec[10]:.2f} | {mrr:.3f} | "
                  + " | ".join(f"{ba[a][0]:.2f}" for a in auth) + f" | {ms:.0f} ms |")
    md += ["", "Index build: " + "; ".join(f"{k} {v:.0f} s" for k, v in built.items()) + "."]
    sc_a = [v["top_score"] for k, v in ranks.items() if "top_score" in v and any(q["id"] == k and q["type"] == "answerable" for q in qs)]
    sc_u = [v["top_score"] for k, v in ranks.items() if "top_score" in v and any(q["id"] == k and q["type"] == "unanswerable" for q in qs)]
    if sc_u:
        md += ["", f"Reranker top score: answerable median {statistics.median(sc_a):.2f} (min {min(sc_a):.2f}); "
                   f"unanswerable median {statistics.median(sc_u):.2f} (max {max(sc_u):.2f})."]
    os.makedirs("docs/results", exist_ok=True)
    open("docs/results/retrieval.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md[-3:]))


if __name__ == "__main__":
    main()
