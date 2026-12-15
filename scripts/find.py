"""Search the manuals and print citations, to find the gold citation for a question.

    python scripts/find.py "what goes on line 3 of a medevac request"
    python scripts/find.py "casualty evacuation" --doc "FM 1-02.1" -n 5
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from airgap.retrieve import BM25, load_chunks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("-n", type=int, default=8)
    ap.add_argument("--doc", help='only this manual, e.g. "FM 3-08"')
    ap.add_argument("--full", action="store_true", help="print whole chunks")
    a = ap.parse_args()
    chunks = load_chunks()
    hits = BM25(chunks).search(a.query, 500)
    shown = 0
    for i, s in hits:
        c = chunks[i]
        if a.doc and c["doc"] != a.doc:
            continue
        text = c["text"] if a.full else c["text"][:300] + ("…" if len(c["text"]) > 300 else "")
        print(f"\n[{c['cite']}]  score {s:.1f}  ({c['section'][:60]})\n{text}")
        shown += 1
        if shown == a.n:
            break


if __name__ == "__main__":
    main()
