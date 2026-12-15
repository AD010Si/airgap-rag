"""Validate eval/questions_*.csv: columns, unique ids, types, and that every gold citation exists.
Also flags questions that copy the gold passage's wording (high word overlap).

    python scripts/check_questions.py
"""
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from airgap.retrieve import load_chunks, tokenize  # noqa: E402

COLS = ["id", "question", "answer", "gold", "type", "notes"]


def load_questions(pattern="eval/questions_*.csv", include_examples=False):
    qs = []
    for path in sorted(glob.glob(pattern)):
        for row in csv.DictReader(open(path, newline="", encoding="utf-8")):
            row = {k: (v or "").strip() for k, v in row.items()}
            row["author"] = os.path.basename(path)[len("questions_"):-4]
            row["gold_list"] = [g.strip() for g in row["gold"].split("|") if g.strip()]
            if row["type"] == "example" and not include_examples:
                continue
            qs.append(row)
    return qs


def main():
    chunks = load_chunks()
    by_cite = {}
    for c in chunks:
        by_cite.setdefault(c["cite"], []).append(c)
    errors, warnings = [], []
    for path in sorted(glob.glob("eval/questions_*.csv")):
        header = next(csv.reader(open(path, newline="", encoding="utf-8")))
        if header != COLS:
            errors.append(f"{path}: columns must be {COLS}, got {header}")
    qs = load_questions(include_examples=True)
    seen = set()
    for q in qs:
        where = f"{q['author']} {q['id']}"
        if q["id"] in seen:
            errors.append(f"{where}: duplicate id")
        seen.add(q["id"])
        if q["type"] not in ("answerable", "unanswerable", "example"):
            errors.append(f"{where}: type must be answerable / unanswerable, got {q['type']!r}")
        if not q["question"]:
            errors.append(f"{where}: empty question")
        if q["type"] == "unanswerable" and q["gold_list"]:
            errors.append(f"{where}: unanswerable questions must have empty gold")
        if q["type"] == "answerable" and not q["gold_list"]:
            errors.append(f"{where}: answerable question without gold citation")
        for g in q["gold_list"]:
            if g not in by_cite:
                errors.append(f"{where}: gold citation not found: {g!r} (copy it exactly as find.py prints it)")
        if q["type"] == "answerable" and all(g in by_cite for g in q["gold_list"]):
            qt = set(tokenize(q["question"]))
            gold_t = set(t for g in q["gold_list"] for c in by_cite[g] for t in tokenize(c["text"]))
            overlap = len(qt & gold_t) / max(len(qt), 1)
            q["overlap"] = overlap
            if overlap > 0.8 and len(qt) > 4:
                warnings.append(f"{where}: {overlap:.0%} of the question's words appear in the gold passage; rephrase in your own words?")
    n = {t: sum(q["type"] == t for q in qs) for t in ("answerable", "unanswerable", "example")}
    print(f"{len(qs)} rows: {n['answerable']} answerable, {n['unanswerable']} unanswerable, {n['example']} example")
    for w in warnings:
        print("warning:", w)
    for e in errors:
        print("ERROR:", e)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
