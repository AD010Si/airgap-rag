"""Parse every verified manual into citable chunks: data/chunks.jsonl + corpus statistics.

    python scripts/ingest.py
"""
import json
import os
import sys
from collections import Counter
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from airgap.parse import parse_pdf, split_long  # noqa: E402

RAW = "data/raw"
GLOSSARIES = {"FM 1-02.1"}          # manuals that are a glossary: one chunk per "term – definition" entry


def main():
    manifest = json.load(open(os.path.join(RAW, "manifest.json")))
    chunks, lines = [], []
    for num, m in sorted(manifest.items()):
        raw = parse_pdf(os.path.join(RAW, m["file"]), num, glossary=num in GLOSSARIES)
        parts = split_long(raw)
        chunks += parts
        numbered = sum(c.para is not None for c in raw)
        no_label = sum(not c.page_label for c in raw)
        lines.append(f"{num:10s} {m['pages']:4d} pages  {len(raw):5d} units ({numbered / max(len(raw), 1):4.0%} numbered paragraphs)"
                     f"  {len(parts):5d} chunks  {sum(c.words for c in raw):7d} words  no page label: {no_label}")
    for i, c in enumerate(chunks):
        c.id = i
    os.makedirs("data", exist_ok=True)
    with open("data/chunks.jsonl", "w") as f:
        for i, c in enumerate(chunks):
            f.write(json.dumps(dict(id=i, cite=c.cite(), **asdict(c))) + "\n")
    w = sorted(c.words for c in chunks)
    lines.append(f"total: {len(manifest)} manuals, {sum(m['pages'] for m in manifest.values())} pages, {len(chunks)} chunks, "
                 f"{sum(w)} words; chunk words median {w[len(w) // 2]}, p90 {w[int(len(w) * 0.9)]}, max {w[-1]}")
    dup = Counter(c.cite() for c in chunks)
    lines.append(f"citations shared by several chunks (split long paragraphs, repeated labels): {sum(v > 1 for v in dup.values())}")
    print("\n".join(lines))
    os.makedirs("docs/results", exist_ok=True)
    open("docs/results/corpus_stats.txt", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
