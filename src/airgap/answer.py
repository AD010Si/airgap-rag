"""Grounded answering: retrieve passages, refuse if nothing relevant, otherwise ask the local model
to answer only from the numbered passages and cite them as [1], [2] …"""
import re
import time

REFUSAL = "NOT IN DOCUMENTS"
PROMPT_VERSION = 2   # 1: "1 to 3 short sentences" (padded answers); 2: as few as needed, no additions
SYSTEM = (
    "You answer questions for soldiers using only the numbered passages from US Army field manuals.\n"
    "Rules:\n"
    "- Answer in as few sentences as the question needs (at most 3). Stop once the question is answered.\n"
    "- Every sentence must state only what its cited passage says. Do not add explanations, "
    "interpretations or outside knowledge.\n"
    "- End each sentence with the number of the passage it comes from in square brackets, like [2].\n"
    f"- If the passages do not answer the question, reply exactly: {REFUSAL}\n\n"
    "Example of the format:\n"
    "Question: How are casualties moved in the jungle?\n"
    "Answer: Mostly on foot, using litter teams and improvised carrying devices [2]. "
    "Rivers and helicopters are used when available [2]."
)
CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")       # [2], [1][3], [1, 2]


def build_prompt(question, passages):
    blocks = []
    for n, c in enumerate(passages, 1):
        head = " | ".join(x for x in (c["cite"], c["chapter"], c["section"]) if x)
        blocks.append(f"[{n}] ({head})\n{c['text']}")
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\n\n"
             "Answer briefly, ending each sentence with its passage number in square brackets, "
             f"or reply {REFUSAL}.\nAnswer:"}]


def parse_answer(text, passages):
    """Map [n] markers to citations. Returns (refused, citations, invalid_markers)."""
    refused = REFUSAL.lower() in text.lower() and len(text) < 3 * len(REFUSAL)
    nums = [int(n) for g in CITE_RE.findall(text) for n in g.split(",")]
    cites, bad = [], []
    for n in nums:
        if 1 <= n <= len(passages):
            if passages[n - 1]["cite"] not in cites:
                cites.append(passages[n - 1]["cite"])
        else:
            bad.append(n)
    return refused, cites, bad


class Assistant:
    def __init__(self, retriever, llm, k=3, refuse_below=-4.0):
        self.retriever, self.llm, self.k, self.refuse_below = retriever, llm, k, refuse_below

    def ask(self, question):
        t0 = time.perf_counter()
        hits = self.retriever.search(question, k=self.k)
        t_ret = time.perf_counter() - t0
        passages = [self.retriever.chunks[i] for i, _ in hits]
        out = dict(question=question, passages=[p["cite"] for p in passages], passage_ids=[i for i, _ in hits],
                   top_score=hits[0][1],
                   retrieval_s=t_ret)
        if hits[0][1] < self.refuse_below:
            return dict(out, answer=REFUSAL, refused=True, gate=True, citations=[], bad_markers=[], llm_s=0.0, timings={})
        t1 = time.perf_counter()
        text, timings = self.llm.chat(build_prompt(question, passages))
        refused, cites, bad = parse_answer(text, passages)
        return dict(out, answer=text.strip(), refused=refused, gate=False, citations=cites, bad_markers=bad,
                    llm_s=time.perf_counter() - t1, timings=timings)
