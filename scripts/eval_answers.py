"""Run the grounded assistant on every evaluation question with one model and score what can be
scored automatically. Answer quality is graded separately into eval/grades_<tag>.csv.

    python scripts/eval_answers.py models/qwen2.5-1.5b-instruct-q4_k_m.gguf qwen2.5-1.5b
    python scripts/eval_answers.py MODEL qwen3-4b_nogate --no-gate --unanswerable   # can the model refuse by itself?
    python scripts/eval_answers.py --score qwen2.5-1.5b qwen3-4b      # summary table from saved runs

Outputs: outputs/answers_<tag>.jsonl, eval/grading_sheet_<tag>.md (for grading), docs/results/answers.md
"""
import csv
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from check_questions import load_questions  # noqa: E402


def run(model_path, tag, no_gate=False, only=None):
    from airgap.answer import Assistant
    from airgap.llm import LlamaServer
    from airgap.retrieve import Retriever, load_chunks

    chunks = load_chunks()
    by_cite = {}
    for c in chunks:
        by_cite.setdefault(c["cite"], []).append(c["text"])
    ret = Retriever(chunks)
    out = open(f"outputs/answers_{tag}.jsonl", "w")
    sheet = [f"# Grading sheet: {tag}", "",
             "For each answer: correct = 1 / 0.5 / 0 against the reference; supported = 1 if every claim is in the passages it cites, else 0.", ""]
    with LlamaServer(model_path) as llm:
        a = Assistant(ret, llm, refuse_below=float("-inf") if no_gate else -4.0)
        a.ask("warm up")
        for q in load_questions():
            if only and q["type"] != only:
                continue
            r = a.ask(q["question"])
            r.update(id=q["id"], author=q["author"], type=q["type"], gold=q["gold_list"], reference=q["answer"])
            out.write(json.dumps(r) + "\n"); out.flush()
            print(f"{q['id']:5s} {r['llm_s'] + r['retrieval_s']:5.0f}s refused={r['refused']!s:5} cites={r['citations']}", flush=True)
            sheet += [f"## {q['id']} ({q['type']})", f"**Q:** {q['question']}", f"**Reference:** {q['answer'] or '(unanswerable)'} — gold {q['gold'] or '-'}",
                      f"**Answer:** {r['answer']}", f"**Cited:** {r['citations']}  **Given:** {r['passages']}", ""]
            for c in r["citations"]:            # the exact chunk(s) the model saw under that citation
                texts = [chunks[i]["text"] for i in r.get("passage_ids", []) if chunks[i]["cite"] == c] or by_cite[c]
                sheet += [f"> [{c}] " + " … ".join(dict.fromkeys(texts)), ""]
    open(f"eval/grading_sheet_{tag}.md", "w").write("\n".join(sheet) + "\n")


def score(tags):
    md = ["| Model | Correct (graded) | Answers fully supported by their citations (graded) | Cites a gold passage | "
          "Unanswerable refused | Answerable wrongly refused | Median time / question | Prompt / generation speed |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tag in tags:
        rs = [json.loads(line) for line in open(f"outputs/answers_{tag}.jsonl")]
        ans = [r for r in rs if r["type"] == "answerable"]
        un = [r for r in rs if r["type"] == "unanswerable"]
        given = [r for r in ans if not r["refused"]]
        hit = sum(any(c in r["gold"] for c in r["citations"]) for r in given)
        llm = [r for r in rs if not r["gate"]]
        pps = statistics.median(r["timings"]["prompt_per_second"] for r in llm)
        gps = statistics.median(r["timings"]["predicted_per_second"] for r in llm)
        t = statistics.median(r["retrieval_s"] + r["llm_s"] for r in rs)
        corr = supp = "–"
        gpath = f"eval/grades_{tag}.csv"
        if os.path.exists(gpath):
            g = {row["id"]: row for row in csv.DictReader(open(gpath))}
            corr = f"{sum(float(g[r['id']]['correct']) for r in ans) / len(ans):.2f}"
            gs = [r for r in given if r["id"] in g and g[r["id"]]["supported"] != ""]
            supp = f"{sum(int(g[r['id']]['supported']) for r in gs)}/{len(gs)}"
        md.append(f"| {tag} | {corr} | {supp} | {hit}/{len(given)} | {sum(r['refused'] for r in un)}/{len(un)} | "
                  f"{len(ans) - len(given)}/{len(ans)} | {t:.0f} s | {pps:.0f} / {gps:.1f} tok/s |")
    os.makedirs("docs/results", exist_ok=True)
    open("docs/results/answers.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "--score":
        score(sys.argv[2:])
    else:
        run(sys.argv[1], sys.argv[2], no_gate="--no-gate" in sys.argv,
            only="unanswerable" if "--unanswerable" in sys.argv else None)
