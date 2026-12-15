"""Ask the offline assistant questions from the command line.

    python scripts/ask.py "How many steps does the MDMP have?"
    python scripts/ask.py            # interactive; empty line to quit
"""
import argparse
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from airgap.answer import Assistant  # noqa: E402
from airgap.llm import LlamaServer  # noqa: E402
from airgap.retrieve import Retriever, load_chunks  # noqa: E402


def show(r):
    print("\n" + r["answer"])
    if r["refused"]:
        why = "retrieval score below threshold" if r["gate"] else "model found no answer in the passages"
        print(f"  (refused: {why})")
    for c in r["citations"]:
        print(f"  source: {c}")
    print(f"  retrieval {r['retrieval_s']:.1f} s, generation {r['llm_s']:.1f} s\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--model", default="models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
    args = ap.parse_args()
    ret = Retriever(load_chunks())
    with LlamaServer(args.model) as llm:
        a = Assistant(ret, llm)
        if args.question:
            show(a.ask(" ".join(args.question)))
            return
        while (q := input("question> ").strip()):
            show(a.ask(q))


if __name__ == "__main__":
    main()
