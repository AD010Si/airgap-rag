"""Field-manual PDF -> citable chunks.

Army field manuals number their paragraphs ("1-12.", "A-3."), and doctrine is cited by
those numbers, so a paragraph is the natural unit of retrieval and citation. The parser
uses font metadata, not guesswork:
  - running header/footer: the top and bottom 7% of the page (9 pt); the footer's page
    label ("1-2", "A-10", "xii") is kept for citations;
  - chapter / appendix titles: bold, >= 12 pt, starting "Chapter" / "Appendix" / "Glossary" ...;
  - section headings: other bold lines >= 12 pt;
  - paragraphs: a body line starting "<chapter>-<n>." opens a new numbered paragraph;
    unnumbered text (report templates, tables) is grouped under its heading.
Table-of-contents lines (dot leaders) and the index are skipped.
"""
import re
from dataclasses import asdict, dataclass, field

PARA_RE = re.compile(r"^((?:[A-Z]|\d{1,2})-\d{1,3})\.\s+")
LABEL_RE = re.compile(r"^(?:[A-Z]{1,2}-\d{1,3}|\d{1,2}-\d{1,3}|\d{1,3}|[ivxlc]{1,6}|Glossary-\d+|References-\d+|Index-\d+)$")
TOP_LEVEL_RE = re.compile(r"^(Chapter\s+\d+|Appendix\s+[A-Z]|Glossary|References|Index|Preface|Introduction|Source Notes)\b", re.I)
BULLET_FONTS = ("Wingdings", "Symbol", "ZapfDingbats")


@dataclass
class Chunk:
    doc: str
    para: str | None          # "1-12" for numbered paragraphs, None otherwise
    term: str | None          # glossary term, for glossary entries
    chapter: str
    section: str
    page_label: str           # printed page number, e.g. "1-2"
    pdf_page: int             # 1-based page in the PDF
    text: str
    words: int = field(default=0)

    def cite(self):
        """Citation string: the paragraph if numbered, else the printed page."""
        if self.para:
            return f"{self.doc}, para {self.para}"
        if self.term:
            return f"{self.doc}, glossary: {self.term}"
        return f"{self.doc}, p. {self.page_label}" if self.page_label else f"{self.doc}, PDF page {self.pdf_page}"


def _lines(page):
    """(y0, y1, size, bold, text, lead) for each text line, bullets normalised to '•'.
    lead = the line's first span if it is bold and the rest of the line starts with a dash
    (a glossary entry: "term – definition"), else None."""
    out = []
    for b in page.get_text("dict", sort=True)["blocks"]:
        for ln in b.get("lines", []):
            parts, size, bold = [], 0.0, True
            for sp in ln["spans"]:
                t = sp["text"]
                if any(f in sp["font"] for f in BULLET_FONTS) and t.strip():
                    t = "• "
                parts.append(t)
                if t.strip():
                    size = max(size, sp["size"])
                    bold &= bool(sp["flags"] & 16) or "Bold" in sp["font"]
            text = re.sub(r"\s+", " ", "".join(parts)).strip()
            lead = None
            sp = [x for x in ln["spans"] if x["text"].strip()]
            if len(sp) >= 2 and (sp[0]["flags"] & 16 or "Bold" in sp[0]["font"]) and not (sp[1]["flags"] & 16 or "Bold" in sp[1]["font"]) \
                    and sp[1]["text"].lstrip().startswith(("–", "—", "-")):
                lead = sp[0]["text"].strip()
            if text:
                out.append((ln["bbox"][1], ln["bbox"][3], size, bold, text, lead))
    return out


def _clean(text):
    text = re.sub(r"(?:_+\s*){2,}|_{3,}", "___ ", text)   # form blanks
    text = re.sub(r"(\w)- (\w)", r"\1\2", text)           # words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


def parse_pdf(path, doc_name, glossary=False):
    import pymupdf

    pdf = pymupdf.open(path)
    chunks, cur = [], None
    chapter, section, pending_top, last_was_heading = "", "", False, False

    def flush():
        nonlocal cur
        if cur and cur["text"].strip() and cur["chapter"]:    # skip cover / contents before chapter 1
            t = _clean(cur["text"])
            if len(t.split()) >= 5:
                chunks.append(Chunk(doc_name, cur["para"], cur.get("term"), cur["chapter"], cur["section"],
                                    cur["label"], cur["pno"], t, len(t.split())))
        cur = None

    for pno, page in enumerate(pdf, start=1):
        H = page.rect.height
        lines = _lines(page)
        label = ""
        for y0, y1, size, bold, text, _ in lines:
            if y1 < 0.07 * H or y0 > 0.93 * H:
                if LABEL_RE.match(text):
                    label = text
        if chapter.lower().startswith("index"):
            break
        for y0, y1, size, bold, text, lead in lines:
            if y1 < 0.07 * H or y0 > 0.93 * H:
                continue
            if re.search(r"\.{5,}", text):                # table of contents
                continue
            if bold and size >= 11.5:
                if TOP_LEVEL_RE.match(text):
                    flush()
                    chapter, section, pending_top = text, "", True
                    if text.lower().startswith("index"):
                        break
                elif pending_top and size >= 14 and not section:
                    chapter = f"{chapter}: {text}"         # "Chapter 1" + "Instructions"
                    pending_top = False
                elif last_was_heading and section:
                    section = f"{section} {text}"           # heading wrapped onto two lines
                else:
                    flush()
                    section, pending_top = text, False
                last_was_heading = True
                continue
            pending_top, last_was_heading = False, False
            m = PARA_RE.match(text)
            if glossary and lead and size < 11.5:         # glossary entry "term – definition"
                flush()
                cur = dict(para=None, term=lead, chapter=chapter, section=section, label=label, pno=pno, text=text)
            elif m:
                flush()
                cur = dict(para=m.group(1), chapter=chapter, section=section, label=label, pno=pno,
                           text=text[m.end():])
            elif cur is None:
                cur = dict(para=None, chapter=chapter, section=section, label=label, pno=pno, text=text)
            else:
                cur["text"] += " " + text
        # unnumbered text does not continue across pages (templates, tables); numbered paragraphs do
        if cur and cur["para"] is None and not cur.get("term"):
            flush()
    flush()
    return chunks


def split_long(chunks, max_words=300, overlap=40):
    """Split chunks longer than max_words into overlapping parts (same citation)."""
    out = []
    for c in chunks:
        w = c.text.split()
        if len(w) <= max_words:
            out.append(c)
            continue
        step = max_words - overlap
        for s in range(0, len(w), step):
            part = w[s:s + max_words]
            d = asdict(c)
            d.update(text=" ".join(part), words=len(part))
            out.append(Chunk(**d))
            if s + max_words >= len(w):
                break
    return out
