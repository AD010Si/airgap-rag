"""Retrieval over the chunk store: BM25, dense embeddings, hybrid (RRF), cross-encoder reranking.

Every chunk is indexed with a short context header (manual, chapter, section, glossary term)
in front of its text, because a numbered paragraph often only makes sense under its heading
("Planning considerations" of *which* operation?). `header=False` indexes the bare text, for
the ablation.
"""
import json
import re

import numpy as np

STOP = set("a an and are as at be by for from has have how in is it of on or that the this to was were what when "
           "where which who why will with does do can should i my we our you your".split())
TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text):
    """Lowercase word tokens; keeps hyphenated codes ("3-08", "9-line") whole and also their parts."""
    out = []
    for t in TOKEN_RE.findall(text.lower()):
        if t in STOP:
            continue
        out.append(t)
        if "-" in t:
            out += [p for p in t.split("-") if p and p not in STOP]
    return out


def load_chunks(path="data/chunks.jsonl"):
    return [json.loads(line) for line in open(path)]


def index_text(c, header=True):
    if not header:
        return c["text"]
    parts = [c["doc"], c["chapter"], c["section"], c.get("term") or ""]
    return " | ".join(p for p in parts if p) + "\n" + c["text"]


class BM25:
    def __init__(self, chunks, header=True):
        from rank_bm25 import BM25Okapi

        self.bm25 = BM25Okapi([tokenize(index_text(c, header)) for c in chunks])

    def search(self, query, k=50):
        s = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top]


class Dense:
    """Sentence-embedding search (cosine). Embeddings are cached to disk per model/header choice."""

    QUERY_PREFIX = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
                    "intfloat/e5-small-v2": "query: "}
    DOC_PREFIX = {"intfloat/e5-small-v2": "passage: "}

    def __init__(self, chunks, model="BAAI/bge-small-en-v1.5", header=True, cache=None, batch=64):
        from sentence_transformers import SentenceTransformer

        self.name = model
        self.model = SentenceTransformer(model, device="cpu")
        if cache and __import__("os").path.exists(cache):
            self.emb = np.load(cache)
        else:
            texts = [self.DOC_PREFIX.get(model, "") + index_text(c, header) for c in chunks]
            self.emb = self.model.encode(texts, batch_size=batch, normalize_embeddings=True,
                                         show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
            if cache:
                np.save(cache, self.emb)

    def search(self, query, k=50):
        q = self.model.encode([self.QUERY_PREFIX.get(self.name, "") + query], normalize_embeddings=True)[0]
        s = self.emb @ q
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top]


def rrf(*rankings, k=60, top=50):
    """Reciprocal rank fusion: score = sum over rankings of 1 / (k + rank)."""
    score = {}
    for ranking in rankings:
        for r, (i, _) in enumerate(ranking):
            score[i] = score.get(i, 0.0) + 1.0 / (k + r + 1)
    best = sorted(score.items(), key=lambda x: -x[1])[:top]
    return [(i, s) for i, s in best]


class Reranker:
    def __init__(self, model="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model, device="cpu")

    def rerank(self, query, chunks, candidates, k=10, header=True):
        pairs = [(query, index_text(chunks[i], header)) for i, _ in candidates]
        s = self.model.predict(pairs, batch_size=32, show_progress_bar=False)
        order = np.argsort(-s)[:k]
        return [(candidates[j][0], float(s[j])) for j in order]


class Retriever:
    """The M2 winner: BM25 + dense fused with RRF, then cross-encoder reranking."""

    def __init__(self, chunks, emb_cache="outputs/emb_bge-small_hdr.npy", depth=10):
        self.chunks = chunks
        self.bm25 = BM25(chunks)
        self.dense = Dense(chunks, header=True, cache=emb_cache)
        self.reranker = Reranker()
        self.depth = depth

    def search(self, query, k=5):
        cand = rrf(self.bm25.search(query, 50), self.dense.search(query, 50))[: self.depth]
        return self.reranker.rerank(query, self.chunks, cand, k=k)
