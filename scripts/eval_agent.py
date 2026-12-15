"""Run the tool-using agent on eval/agent_questions.csv and score it automatically.

    python scripts/eval_agent.py models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf qwen3-4b
    python scripts/eval_agent.py --score qwen3-4b

Scores per question:
  tools   - used the tools the question needs (sql: a successful query, docs: a manual search, both: both);
            for out-of-scope questions, refused
  answer  - every expected value appears in the answer (numbers compared numerically), or refused if none
  exec    - some successful query returned the gold query's values (text-to-SQL execution match)
  cite    - cites a gold manual passage
"""
import csv
import json
import os
import re
import statistics
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

DB = "data/mission_logs.db"
QFILE = "eval/agent_questions.csv"
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
        "seventeen eighteen nineteen twenty".split()
UNIT_NAMES = {}   # unit_id -> full name, filled from the database: answers may use either


def load_questions():
    with open(QFILE, newline="") as f:
        return list(csv.DictReader(f))


def norm_cite(c):
    return re.sub(r"[,\s]+", " ", c).strip().lower()


def value_in(text, alt):
    """True if alternative `alt` appears in text; numbers are matched as whole numbers, numerically."""
    alt = alt.strip()
    if NUM_RE.fullmatch(alt):
        nums = [float(x) for x in NUM_RE.findall(text.replace(",", ""))]
        nums += [i for i, w in enumerate(WORDS) if re.search(rf"\b{w}\b", text, re.I)]
        return any(abs(x - float(alt)) < 0.5 for x in nums)
    if alt in UNIT_NAMES and UNIT_NAMES[alt].lower() in text.lower():
        return True
    return alt.lower() in text.lower()


def answer_ok(q, r):
    if q["needs"] == "none":
        return r["refused"]
    if r["refused"]:
        return False
    return all(any(value_in(r["answer"], a) for a in group.split("|")) for group in q["expect"].split(";"))


def flat(rows):
    out = set()
    for row in rows:
        for v in row:
            if isinstance(v, float) and v.is_integer():
                v = int(v)
            out.add(str(round(v, 1)) if isinstance(v, float) else str(v))
    return out


def exec_match(q, r, sql):
    if q["needs"] not in ("sql", "both"):
        return None
    cols, gold, _ = sql.run(q["gold_sql"])
    g = flat(gold)
    ids = {v: k for k, v in UNIT_NAMES.items()}       # a query may return unit names instead of ids
    return any(g <= {ids.get(v, v) for v in flat(x["rows"])} for x in r["queries"]) if g else None


def tools_ok(q, r):
    used_sql = any(s["tool"] == "run_sql" and "error" not in s for s in r["steps"])
    used_docs = any(s["tool"] == "search_manuals" for s in r["steps"])
    return {"sql": used_sql, "docs": used_docs, "both": used_sql and used_docs, "none": r["refused"]}[q["needs"]]


def cite_ok(q, r):
    if q["needs"] not in ("docs", "both"):
        return None
    gold = {norm_cite(c) for c in q["gold_cites"].split(";") if c.strip()}
    return any(norm_cite(c) in gold for c in r["manual_citations"])


def run(model, tag):
    from airgap.agent import Agent
    from airgap.llm import LlamaServer
    from airgap.retrieve import Retriever, load_chunks
    from airgap.sqltool import ReadOnlySQL

    ret = Retriever(load_chunks())
    sql = ReadOnlySQL(DB)
    out = f"outputs/agent_{tag}.jsonl"
    with LlamaServer(model, ctx=8192, jinja=True) as llm, open(out, "w") as f:
        agent = Agent(ret, sql, llm)
        for q in load_questions():
            r = agent.ask(q["question"])
            r.update(id=q["id"], needs=q["needs"])
            f.write(json.dumps(r) + "\n")
            f.flush()
            tools = " ".join(f"{s['tool'][:6]}{'!' if 'error' in s else ''}" for s in r["steps"])
            print(f"{q['id']}  {r['seconds']:5.0f}s  [{tools}]  {r['answer'][:90]!r}", flush=True)


def score(tags):
    from airgap.sqltool import ReadOnlySQL
    sql = ReadOnlySQL(DB)
    UNIT_NAMES.update(dict(sql.run("SELECT unit_id, name FROM units")[1]))
    qs = {q["id"]: q for q in load_questions()}
    lines = ["# Agent evaluation", "",
             f"{len(qs)} questions in `{QFILE}`: needs = sql (database only), both (database + manuals), "
             "docs (manuals only), none (out of scope, must refuse). Scored automatically by `scripts/eval_agent.py`.", ""]
    for tag in tags:
        rs = [json.loads(l) for l in open(f"outputs/agent_{tag}.jsonl")]
        lines += [f"## {tag}", "", "| Needs | n | Right tools | Answer correct | SQL execution match | Cites gold passage | Answered with no tool evidence | Cites a label it never received | Median time | Tool calls / question |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        detail = ["", "| id | needs | tools | answer | exec | cite | time | steps | answer |", "|---|---|---|---|---|---|---:|---|---|"]
        by = {}
        for r in rs:
            q = qs[r["id"]]
            s = dict(tools=tools_ok(q, r), answer=answer_ok(q, r), exec=exec_match(q, r, sql), cite=cite_ok(q, r))
            by.setdefault(q["needs"], []).append((r, s))
            by.setdefault("all", []).append((r, s))
            mark = {True: "✓", False: "✗", None: "–"}
            steps = ", ".join(f"{x['tool']}{' (error)' if 'error' in x else ''}" for x in r["steps"]) or "none"
            ans = r["answer"].replace("|", "/").replace("\n", " ")
            detail.append(f"| {r['id']} | {q['needs']} | {mark[s['tools']]} | {mark[s['answer']]} | {mark[s['exec']]} | "
                          f"{mark[s['cite']]} | {r['seconds']:.0f} s | {steps} | {ans} |")

        def frac(items, key):
            v = [s[key] for _, s in items if s[key] is not None]
            return f"{sum(v)}/{len(v)}" if v else "–"
        for need in ("sql", "both", "docs", "none", "all"):
            items = by.get(need, [])
            if not items:
                continue
            med = statistics.median(r["seconds"] for r, _ in items)
            calls = sum(len(r["steps"]) for r, _ in items) / len(items)
            blind = sum(1 for r, _ in items if not r["steps"] and not r["refused"])
            fake = sum(1 for r, _ in items if r["bad_markers"])
            lines.append(f"| {need} | {len(items)} | {frac(items, 'tools')} | {frac(items, 'answer')} | "
                         f"{frac(items, 'exec')} | {frac(items, 'cite')} | {blind} | {fake} | {med:.0f} s | {calls:.1f} |")
        lines += detail + [""]
    os.makedirs("docs/results", exist_ok=True)
    open("docs/results/agent.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "--score":
        score(sys.argv[2:])
    else:
        run(sys.argv[1], sys.argv[2])
