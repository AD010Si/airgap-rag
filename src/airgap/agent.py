"""Tool-using agent: the local model decides when to search the manuals and when to query the
(synthetic) mission-log database, then answers citing [M1] manual passages and [Q1] query results.

Uses llama.cpp's native OpenAI-style tool calling (llama-server --jinja)."""
import json
import re
import time

from .answer import REFUSAL
from .sqltool import SQLToolError, format_result

TOOLS = [
    {"type": "function", "function": {
        "name": "search_manuals",
        "description": "Search the US Army field manuals. Use for doctrine, definitions, procedures, "
                       "report formats and time standards. Returns numbered passages [M1], [M2], ...",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "what to look for, in plain words"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "run_sql",
        "description": "Run ONE read-only SQLite SELECT on the brigade mission-log database. Use for facts "
                       "about our units, missions, reports, casualties and equipment. Returns rows labelled [Q1], ...",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "a single SQLite SELECT statement"}},
            "required": ["query"]}}},
]

SYSTEM = """You are an offline assistant for a brigade staff. You have two tools:
- search_manuals: US Army field manuals (doctrine, definitions, procedures, report formats, time standards).
- run_sql: the brigade's mission-log database (units, missions, reports, casualties, equipment).
Some questions need both: look up the rule in the manuals and the facts in the database.

Database schema (SQLite):
{schema}
Values: unit_id like 'A/1-99IN' (A Company, 1-99IN); report_type is one of SPOTREP, SITREP, MEDEVAC, CBRN 1, \
PATROLREP, SCATMINREC; precedence is URGENT, URGENT-SURG, PRIORITY, ROUTINE or CONVENIENCE.
Times are ISO text like '2030-04-29T10:00'. Minutes between two times: (julianday(b) - julianday(a)) * 1440.
If a query fails, read the error and fix the query.

Final answer rules:
- Use only facts from the tool results; never guess a number.
- Cite manual passages like [M2] and query results like [Q1].
- Be brief: at most 4 sentences.
- If the tools cannot answer the question, reply exactly: {refusal}"""


class Agent:
    def __init__(self, retriever, sql, llm, k=3, refuse_below=-4.0, max_steps=5, max_passage_chars=1500):
        self.retriever, self.sql, self.llm = retriever, sql, llm
        self.k, self.refuse_below, self.max_steps, self.max_chars = k, refuse_below, max_steps, max_passage_chars
        self.system = SYSTEM.format(schema=sql.schema(), refusal=REFUSAL)

    # tools -------------------------------------------------------------------------------------
    def _search(self, query, state):
        hits = self.retriever.search(query, k=self.k)
        if not hits or hits[0][1] < self.refuse_below:
            return "No relevant passages found in the manuals.", {"top_score": hits[0][1] if hits else None}
        blocks = []
        for i, _ in hits:
            c = self.retriever.chunks[i]
            state["M"].append(c["cite"])
            n = len(state["M"])
            head = " | ".join(x for x in (c["cite"], c["chapter"], c["section"]) if x)
            blocks.append(f"[M{n}] ({head})\n{c['text'][: self.max_chars]}")
        return "\n\n".join(blocks), {"top_score": hits[0][1], "cites": [self.retriever.chunks[i]["cite"] for i, _ in hits]}

    def _run_sql(self, query, state):
        try:
            cols, rows, trunc = self.sql.run(query)
        except SQLToolError as e:
            return f"ERROR: {e}. Fix the query and try again.", {"error": str(e)}
        state["Q"].append({"sql": query, "columns": cols, "rows": [list(r) for r in rows]})
        return f"[Q{len(state['Q'])}]\n" + format_result(cols, rows, trunc), {"rows": len(rows)}

    # loop --------------------------------------------------------------------------------------
    def ask(self, question):
        t0 = time.perf_counter()
        state = {"M": [], "Q": []}
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": question}]
        steps, timings, answer, nudged = [], [], None, False
        for step in range(self.max_steps + 1):
            tools = TOOLS if step < self.max_steps else None
            if tools is None:
                msgs.append({"role": "user", "content": "Stop using tools. Answer now from the results above, "
                                                         f"with citations, or reply {REFUSAL}."})
            msg, tim = self.llm.complete(msgs, tools=tools, max_tokens=300)
            timings.append(tim)
            calls = msg.get("tool_calls") or []
            if not calls:
                # Evidence guard: an answer given before any tool ran is not trusted. Without this the model
                # sometimes answers from memory (citing passages it never retrieved) or refuses without
                # looking. It gets one reminder; if it still has no tool results, the agent refuses.
                # (llama.cpp's tool_choice="required" was tried instead and made the model degenerate.)
                if not steps and not nudged and tools is not None:
                    nudged = True
                    msgs.append({"role": "assistant", "content": msg.get("content") or ""})
                    msgs.append({"role": "user", "content": "You have not used a tool yet. Call search_manuals "
                                 "and/or run_sql first; answer only from their results."})
                    continue
                answer = (msg.get("content") or "").strip() if steps else REFUSAL
                break
            msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                q = str(args.get("query", "")).strip()
                t1 = time.perf_counter()
                if name == "search_manuals" and q:
                    result, info = self._search(q, state)
                elif name == "run_sql" and q:
                    result, info = self._run_sql(q, state)
                else:
                    result, info = f"ERROR: unknown tool {name!r} or missing 'query' argument.", {"error": "bad call"}
                steps.append(dict(tool=name, query=q, seconds=round(time.perf_counter() - t1, 2), **info))
                msgs.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
        answer = answer or REFUSAL
        refused = REFUSAL.lower() in answer.lower() and len(answer) < 3 * len(REFUSAL)
        m_refs, q_refs, bad = parse_refs(answer, len(state["M"]), len(state["Q"]))
        return dict(question=question, answer=answer, refused=refused, steps=steps,
                    manual_citations=list(dict.fromkeys(state["M"][n - 1] for n in m_refs)),
                    query_citations=[state["Q"][n - 1]["sql"] for n in dict.fromkeys(q_refs)],
                    queries=state["Q"], bad_markers=bad, llm_calls=len(timings),
                    prompt_tokens=sum(t.get("prompt_n", 0) for t in timings),
                    gen_tokens=sum(t.get("predicted_n", 0) for t in timings),
                    nudged=nudged, seconds=round(time.perf_counter() - t0, 1))


REF_RE = re.compile(r"\[\s*([MQ]\d+(?:\s*[,;]\s*[MQ]?\d+)*)\s*\]")


def parse_refs(text, n_m, n_q):
    """'[M1]', '[Q2]', '[M1, M3]', '[M1, 2]' -> lists of valid M and Q numbers, plus invalid labels."""
    m, q, bad = [], [], []
    for group in REF_RE.findall(text):
        kind = None
        for tok in re.split(r"\s*[,;]\s*", group):
            if tok[0] in "MQ":
                kind, tok = tok[0], tok[1:]
            n = int(tok)
            limit = n_m if kind == "M" else n_q
            if 1 <= n <= limit:
                (m if kind == "M" else q).append(n)
            else:
                bad.append(f"{kind}{n}")
    return m, q, bad
