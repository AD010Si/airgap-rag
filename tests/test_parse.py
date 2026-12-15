import pymupdf
import pytest

from airgap.parse import parse_pdf, split_long


@pytest.fixture
def manual(tmp_path):
    """A 2-page manual: running footer, chapter title, section heading, numbered paragraphs,
    a paragraph that continues onto the next page, and a table-of-contents line."""
    doc = pymupdf.open()
    p = doc.new_page(width=612, height=792)
    p.insert_text((72, 60), "Contents ........ 1-1", fontname="tiro", fontsize=10)
    p.insert_text((72, 110), "Chapter 1", fontname="tibo", fontsize=12)
    p.insert_text((72, 130), "Instructions", fontname="tibo", fontsize=16)
    p.insert_text((72, 170), "MESSAGE ORGANIZATION", fontname="tibo", fontsize=14)
    p.insert_text((72, 200), "1-1. All reports have three parts: heading,", fontname="tiro", fontsize=10)
    p.insert_text((72, 212), "body, and conclusion.", fontname="tiro", fontsize=10)
    p.insert_text((72, 240), "1-2. The heading identifies the message source", fontname="tiro", fontsize=10)
    p.insert_text((72, 252), "and type and continues", fontname="tiro", fontsize=10)
    p.insert_text((72, 750), "1-1", fontname="hebo", fontsize=9)
    p.insert_text((300, 750), "FM 9-99", fontname="hebo", fontsize=9)
    p2 = doc.new_page(width=612, height=792)
    p2.insert_text((72, 100), "on the next page of the manual.", fontname="tiro", fontsize=10)
    p2.insert_text((72, 750), "1-2", fontname="hebo", fontsize=9)
    path = tmp_path / "fm.pdf"
    doc.save(path)
    return str(path)


def test_paragraphs_headings_and_citations(manual):
    ch = parse_pdf(manual, "FM 9-99")
    assert [c.para for c in ch] == ["1-1", "1-2"]
    assert ch[0].chapter == "Chapter 1: Instructions" and ch[0].section == "MESSAGE ORGANIZATION"
    assert ch[0].text == "All reports have three parts: heading, body, and conclusion."
    assert ch[1].text.endswith("continues on the next page of the manual.")   # crosses the page
    assert ch[0].page_label == "1-1" and ch[0].cite() == "FM 9-99, para 1-1"
    assert all("Contents" not in c.text for c in ch)                          # TOC skipped


def test_split_long_keeps_citation():
    from airgap.parse import Chunk
    c = Chunk("FM 1", "2-3", None, "Chapter 2", "S", "2-1", 10, " ".join(f"w{i}" for i in range(700)), 700)
    parts = split_long([c], 300, 40)
    assert len(parts) == 3 and all(p.para == "2-3" for p in parts)
    assert parts[1].text.split()[0] == "w260"                                 # 40-word overlap


def test_glossary_entries(tmp_path):
    """In a glossary manual each bold term followed by a dash and its definition is its own chunk, cited by term
    (a hyphen here: the built-in PDF fonts cannot draw an en dash);
    elsewhere a bold run-in heading with a dash is ordinary text."""
    doc = pymupdf.open()
    p = doc.new_page(width=612, height=792)
    p.insert_text((72, 110), "Chapter 1", fontname="tibo", fontsize=12)
    for y, term, rest in ((200, "casualty evacuation", "- The unregulated movement of casualties."),
                          (230, "engage hold", "- A fire control order.")):
        p.insert_text((72, y), term, fontname="tibo", fontsize=10)
        x = 72 + pymupdf.get_text_length(term + " ", fontname="tibo", fontsize=10)
        p.insert_text((x, y), rest, fontname="tiro", fontsize=10)
    path = str(tmp_path / "gl.pdf")
    doc.save(path)
    ch = parse_pdf(path, "FM 9-02", glossary=True)
    assert [c.term for c in ch] == ["casualty evacuation", "engage hold"]
    assert ch[0].cite() == "FM 9-02, glossary: casualty evacuation"
    assert ch[1].text == "engage hold - A fire control order."
    assert not any(c.term for c in parse_pdf(path, "FM 9-02"))
