# Airgap RAG: an offline assistant for military field manuals

![tests](https://github.com/AD010Si/airgap-rag/actions/workflows/ci.yml/badge.svg)

Armed forces and police often cannot send their documents to a cloud LLM. This project builds an assistant that runs entirely on a 2016 laptop with no network: it answers questions from official field manuals, **cites the exact paragraph** it used, says so when the answer is not in the documents, and can query a mission-log database as a tool. Work in progress; see [ROADMAP.md](ROADMAP.md).

| Milestone | Status |
|---|---|
| M1 Corpus + citation-aware PDF ingestion | ✅ done |
| M2 Retrieval (BM25, dense, hybrid, reranking) + evaluation set | ⏳ next |
| M3 Local LLM answers with citations (llama.cpp, quantised) | planned |
| M4 Agent: manual search + read-only SQL over mission logs | planned |
| M5 Offline FastAPI service in Docker (`--network none`) | planned |

## M1: corpus and ingestion

### Corpus

13 current US Army field manuals from the Army Publishing Directorate ([`corpus.csv`](corpus.csv)), chosen to cover different kinds of question: report formats (exact line-by-line templates), a 1,700-term glossary of operational terms, casualty evacuation and health support, CBRN, air defence, cyberspace and electromagnetic warfare, space, engineering, tactics, reconnaissance, sustainment and planning.

[`fetch_corpus.py`](scripts/fetch_corpus.py) reads each manual's publication page, downloads the PDF with resume until it matches the server's size (the server dropped the first download halfway), and **keeps a manual only if its title pages say "Approved for public release; distribution is unlimited"**. URL, size, page count and SHA-256 go into a manifest. The PDFs are not redistributed in this repository.

### Citable chunks

Doctrine is cited by numbered paragraph ("FM 3-08, para 4-108"), so that is the unit of retrieval and of citation. [`parse.py`](src/airgap/parse.py) cuts the PDFs using font metadata rather than guessing from capital letters:

- running header and footer (9 pt, top and bottom 7% of the page) are removed, but the printed page number in the footer is kept for citations;
- chapter titles (bold, 12–16 pt) and section headings (bold, 14 pt) become metadata on every chunk below them;
- a body line starting `1-12.` opens a new numbered paragraph, which may continue across pages;
- a **glossary entry** is a bold term followed by "–" in body-size text; each becomes its own chunk, cited by term;
- unnumbered text (report templates, orders) is grouped under its heading and cited by printed page; contents pages and the index are skipped;
- paragraphs over 300 words are split with a 40-word overlap and keep their citation.

| Manual | Pages | Chunks | Numbered paragraphs |
|---|---:|---:|---:|
| FM 1-02.1 Operational terms | 150 | 1,717 | glossary (1,686 terms) |
| FM 3-01.44 Short-range air defense | 104 | 291 | 47% |
| FM 3-08 Casualty evacuation | 158 | 857 | 95% |
| FM 3-11 CBRN operations | 128 | 472 | 91% |
| FM 3-12 Cyberspace & electromagnetic warfare | 238 | 1,147 | 91% |
| FM 3-14 Space operations | 96 | 375 | 91% |
| FM 3-34 Engineer operations | 160 | 621 | 95% |
| FM 3-90 Tactics | 480 | 2,075 | 96% |
| FM 3-98 Reconnaissance & security | 204 | 765 | 91% |
| FM 4-0 Sustainment | 256 | 1,143 | 95% |
| FM 4-02 Army health system | 234 | 801 | 85% |
| FM 5-0 Planning & orders | 412 | 1,307 | 94% |
| FM 6-99 Report & message formats | 236 | 314 | templates (8%) |
| **Total** | **2,856** | **11,885** | 1.14 M words |

Checks: unit tests on a PDF generated in the test (headings, numbered paragraphs across a page break, footer labels, contents skipped); 92–100% of each manual's words (by `pdftotext`) end up in chunks, the rest being headers, footers, contents, index and headings; at most 8 chunks per manual lack a printed page number and are cited by PDF page instead ([stats](docs/results/corpus_stats.txt)).

## Usage

```bash
pip install -r requirements.txt          # plus poppler-utils for pdfinfo / pdftotext
python scripts/fetch_corpus.py           # download + verify the 13 manuals (~110 MB)
python scripts/ingest.py                 # -> data/chunks.jsonl
pytest -q
```

## License

Code: MIT. The field manuals are US Government works approved for public release; they are downloaded from armypubs.army.mil, not redistributed here.
