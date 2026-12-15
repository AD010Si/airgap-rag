"""Ask the offline assistant questions from the command line.

    python scripts/ask.py "How many steps does the MDMP have?"
    python scripts/ask.py            # interactive; empty line to quit
    python scripts/ask.py --agent "How many URGENT casualties were evacuated late?"   # manuals + mission logs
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


def show_agent(r):
    print("\n" + r["answer"])
    for st in r["steps"]:
        print(f"  tool {st['tool']}: {st['query']}" + (f"  -> ERROR {st['error']}" if "error" in st else ""))
    for c in r["manual_citations"]:
        print(f"  source: {c}")
    print(f"  {r['seconds']:.0f} s\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--model", default="models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
    ap.add_argument("--agent", action="store_true", help="tool-using agent over manuals + mission-log database")
    args = ap.parse_args()
    ret = Retriever(load_chunks())
    with LlamaServer(args.model, ctx=8192 if args.agent else 4096, jinja=args.agent) as llm:
        if args.agent:
            from airgap.agent import Agent
            from airgap.sqltool import ReadOnlySQL
            a, fmt = Agent(ret, ReadOnlySQL("data/mission_logs.db"), llm), show_agent
        else:
            a, fmt = Assistant(ret, llm), show
        if args.question:
            fmt(a.ask(" ".join(args.question)))
            return
        while (q := input("question> ").strip()):
            fmt(a.ask(q))


if __name__ == "__main__":
    main()
