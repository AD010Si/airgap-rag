# Airgap RAG: an offline assistant for military field manuals

![tests](https://github.com/AD010Si/airgap-rag/actions/workflows/ci.yml/badge.svg)

Armed forces and police often cannot send their documents to a cloud LLM. This project is an assistant that runs entirely on a 2016 laptop (Intel i3-6006U, 2 cores, no GPU) with **no network**. It:

- answers questions from 13 official US Army field manuals and **cites the exact paragraph** it used;
- says `NOT IN DOCUMENTS` when the manuals do not hold the answer;
- as an agent, combines the manuals with a read-only SQL tool over a (synthetic) mission-log database.

A Docker self-test runs with `--network none` and passes.

![Agent answer: four URGENT casualties exceeded the one-hour limit, with the manual paragraph and the SQL query shown](docs/img/agent.png)

| Measured on the laptop | Result |
|---|---|
| Retrieval: correct passage in top 5 (40 questions) | **0.93**, hybrid BM25 + dense + cross-encoder rerank |
| Answer correct (graded) | **0.93**, Qwen3-4B Q4_K_M via llama.cpp |
| Answers fully supported by their citations (graded) | **35/38** |
| Unanswerable questions refused | **8/8** |
| Agent questions answered correctly (auto-scored) | **17/24**, with **0** answers given without tool evidence |
| Time per answer | ~1 min manuals, ~1–3 min agent (CPU only) |

| Milestone | Status |
|---|---|
| M1 Corpus + citation-aware PDF ingestion | ✅ |
| M2 Retrieval (BM25, dense, hybrid, reranking) + evaluation set | ✅ |
| M3 Local LLM answers with citations (llama.cpp, quantised) | ✅ |
| M4 Agent: manual search + read-only SQL over mission logs | ✅ |
| M5 Offline FastAPI service + web UI in Docker (`--network none`) | ✅ |

**Run it** (Linux, Docker, ~4 GB of downloads once):

```bash
pip install -r requirements.txt
python scripts/fetch_corpus.py && python scripts/ingest.py     # manuals -> data/chunks.jsonl
python scripts/fetch_models.py                                 # llama.cpp + GGUF, SHA-256 checked
python scripts/eval_retrieval.py                               # embedding index + HF models (~25 min)
python scripts/make_mission_db.py                              # synthetic mission logs
docker build -t airgap-rag .
docker/run.sh selftest      # --network none: proves it works offline
docker/run.sh serve         # web UI on http://127.0.0.1:8000
```

## M1: corpus and ingestion

### Corpus

13 current US Army field manuals from the Army Publishing Directorate ([`corpus.csv`](corpus.csv)), chosen to cover different kinds of question: report formats (exact line-by-line templates), a 1,700-term glossary of operational terms, casualty evacuation and health support, CBRN, air defence, cyberspace and electromagnetic warfare, space, engineering, tactics, reconnaissance, sustainment and planning.

[`fetch_corpus.py`](scripts/fetch_corpus.py) reads each manual's publication page, downloads the PDF with resume until it matches the server's size (the server dropped the first download halfway), and **keeps a manual only if its title pages say "Approved for public release; distribution is unlimited"**. URL, size, page count and SHA-256 go into a manifest. The PDFs are not redistributed in this repository.

### Citable chunks

Doctrine is cited by numbered paragraph ("FM 3-08, para 4-108"), so that is the unit of retrieval and of citation. [`parse.py`](src/airgap/parse.py) cuts the PDFs using font metadata rather than guessing from capital letters:

- running header and footer (9 pt, top and bottom 7% of the page) are removed, but the printed page number in the footer is kept for citations;
- chapter titles (bold, 12–16 pt) and section headings (bold, 14 pt) become metadata on every chunk below them;
- a body line starting `1-12.` opens a new numbered paragraph, which may continue across pages;
- in the glossary manual (FM 1-02.1), a **glossary entry** is a bold term followed by "–" in body-size text; each becomes its own chunk, cited by term;
- unnumbered text (report templates, orders) is grouped under its heading and cited by printed page; contents pages and the index are skipped;
- paragraphs over 300 words are split with a 40-word overlap and keep their citation.

| Manual | Pages | Chunks | Numbered paragraphs |
|---|---:|---:|---:|
| FM 1-02.1 Operational terms | 150 | 1,717 | glossary (1,686 terms) |
| FM 3-01.44 Short-range air defense | 104 | 291 | 47% |
| FM 3-08 Casualty evacuation | 158 | 857 | 95% |
| FM 3-11 CBRN operations | 128 | 471 | 92% |
| FM 3-12 Cyberspace & electromagnetic warfare | 238 | 1,094 | 96% |
| FM 3-14 Space operations | 96 | 375 | 91% |
| FM 3-34 Engineer operations | 160 | 621 | 95% |
| FM 3-90 Tactics | 480 | 2,075 | 96% |
| FM 3-98 Reconnaissance & security | 204 | 765 | 91% |
| FM 4-0 Sustainment | 256 | 1,143 | 95% |
| FM 4-02 Army health system | 234 | 801 | 85% |
| FM 5-0 Planning & orders | 412 | 1,293 | 96% |
| FM 6-99 Report & message formats | 236 | 314 | templates (8%) |
| **Total** | **2,856** | **11,817** | 1.14 M words |

Checks: unit tests on a PDF generated in the test (headings, numbered paragraphs across a page break, footer labels, contents skipped); 92–100% of each manual's words (by `pdftotext`) end up in chunks, the rest being headers, footers, contents, index and headings; at most 8 chunks per manual lack a printed page number and are cited by PDF page instead ([stats](docs/results/corpus_stats.txt)).

## M2: retrieval

### Evaluation questions

[`eval/questions_drafted.csv`](eval/questions_drafted.csv): 40 answerable questions, each with the citation(s) of the paragraph that answers it, and 8 unanswerable ones that sound plausible but are not covered by the 13 manuals (checked by searching). **They were drafted by an LLM (Claude)**, mostly from randomly sampled passages (5 per manual) and a few from common questions (9-line MEDEVAC, MDMP steps), then reviewed. To keep them from simply repeating the manual's words, which would favour keyword search, [`check_questions.py`](scripts/check_questions.py) flags any question with over 80% of its words in the gold passage; 6 were reworded. One gold list was widened after the first run, when the top hit for "What is casualty evacuation?" turned out to be a second definition (FM 4-02, para 1-16). A file for human-written questions ([`questions_you.csv`](eval/questions_you.csv)) uses the same format; the results are reported per author.

With 40 questions, one question is 2.5 points of recall, so differences of a question or two are noise.

### Results

A hit means a retrieved chunk carries one of the gold citations. CPU: Intel i3-6006U (2 cores, 2016), no GPU.

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Latency / query |
|---|---:|---:|---:|---:|---:|
| BM25, chunk text only | 0.40 | 0.72 | 0.78 | 0.53 | 27 ms |
| BM25 + headings | 0.42 | 0.82 | 0.85 | 0.58 | 28 ms |
| Dense (bge-small), chunk text only | 0.53 | 0.82 | 0.90 | 0.64 | 76 ms |
| Dense (bge-small) + headings | 0.65 | 0.93 | **0.97** | 0.77 | 76 ms |
| Hybrid (BM25 + dense, RRF) + headings | 0.62 | 0.93 | 0.93 | 0.74 | 153 ms |
| Hybrid + cross-encoder rerank of top 30 | **0.75** | **0.95** | 0.95 | **0.83** | 4.1 s |

- **Indexing each chunk with its manual, chapter and section heading is the biggest single gain** (Recall@5 +10 points for both BM25 and dense). A numbered paragraph often doesn't name its topic: "Planning considerations" for *what* is in the heading.
- Dense retrieval beats BM25 on paraphrased questions; fusing the two did not add recall on this set.
- The cross-encoder (ms-marco-MiniLM-L6) mainly moves the right paragraph to **first place** (Recall@1 0.65 → 0.75), which matters when the LLM reads only a few passages. On this CPU it costs ~0.1 s per candidate: reranking 5 candidates takes 0.5 s and 20 take 2.8 s with the same Recall@5 as 30 ([depth sweep](docs/results/rerank_depth.md)).
- Embedding the 11,817 chunks with bge-small takes 23 minutes on this CPU (once, cached); BM25 builds in 3 s.

The two questions still missed use different words from the manual ("help units survive enemy fires" vs *survivability*, "scouts" vs *Cavalry squadron*).

**Knowing when to refuse.** For unanswerable questions the reranker's best score is low: refusing below −4 rejects 7 of 8 unanswerable questions and wrongly refuses 1 of 40 answerable ones. M3 uses this as a first filter before the LLM.

## M3: local LLM answers with citations

**Setup.** The M2 retriever (hybrid RRF, cross-encoder reranking of the top 10) passes the top 3 passages to a quantised model served by [llama.cpp](https://github.com/ggml-org/llama.cpp) (CPU build b13304, OpenAI-style endpoint on 127.0.0.1, no network). The passages are numbered `[1] (FM 5-0, para 5-12 | chapter | section)`. The model must end each sentence with the number of the passage it used, or reply `NOT IN DOCUMENTS`. Those numbers are mapped back to manual citations. Retrieving 3 passages instead of 5 cuts prompt time; recall@3 is 0.90 against 0.93 at 5.

Two Apache-2.0 models, both GGUF Q4_K_M, pinned and checked by SHA-256 in `scripts/fetch_models.py`:

- Qwen2.5-1.5B-Instruct (1.1 GB)
- Qwen3-4B-Instruct-2507 (2.5 GB)

Qwen2.5-3B was skipped because its license is research-only.

**Refusing twice.** The answer is refused before the LLM runs if the reranker's best score is below −4 (from M2). With that threshold switched off, Qwen3-4B still answered `NOT IN DOCUMENTS` to all 8 unanswerable questions, so the model is a second line of defence, not the only one.

**Grading.** Each of the 40 answerable answers was graded against the reference answer and against the passages it cites:

- **correct**: 1, 0.5 or 0.
- **supported**: every claim is stated in the passage it cites. An answer with no citation, or citing the wrong passage, counts as unsupported even if it is true.

The grading was done by Claude (an LLM) reading each answer next to the cited text, not by a human; the notes for every answer are in `eval/grades_*.csv`.

Results on an i3-6006U (2 cores, 2016), 40 answerable + 8 unanswerable questions:

| Model | Prompt | Correct | Fully supported | Cites a gold passage | Unanswerable refused | Answerable wrongly refused | Median time / question |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | v1 | 0.74 | 24/37 | 23/37 | 8/8 | 3/40 | 31 s |
| Qwen3-4B | v1 | 0.94 | 30/39 | 34/39 | 8/8 | 1/40 | 65 s |
| Qwen2.5-1.5B | v2 | 0.71 | 19/36 | 17/36 | 8/8 | 4/40 | 19 s |
| **Qwen3-4B** | **v2** | **0.93** | **35/38** | 33/38 | 8/8 | 2/40 | 58 s |

"Fully supported" counts only answered questions. Wrongly refused includes the one question the retrieval gate blocks (D19, whose gold passage retrieval misses).

**What the numbers show.**

- **The 4B model is the default.** It is about 20 points more accurate, and the 1.5B model often cites the wrong passage number even when its answer is right.
- **Prompt v1 → v2.** v1 asked for "1 to 3 sentences in your own words"; the 4B model filled all three with claims the passages did not make. v2 asks for "as few sentences as needed, each stating only what its cited passage says". Supported answers rose from 30/39 to 35/38 with the same accuracy. v2 was tuned on these same 40 questions, so this number is optimistic; a fresh question set would be the fair test.
- **Remaining 4B failures:**
  - Wrong passage attributed: D07, D17, D21.
  - Refused although the passage held the answer: D05.
  - Answered with a description instead of the glossary definition: D35.
  - It sometimes repeats one fact once per passage (D09, D20, D29). This is harmless but wordy.

**Speed.** Measured with llama-bench (prompt processing / generation, tokens per second, 4 threads):

| Model | Prompt processing | Generation |
|---|---:|---:|
| 1.5B | 22 | 5.7 |
| 4B | 9.7 | 2.6 |

Most of the ~1 minute per answer is reading the ~1,000-token prompt. Retrieval adds about 1–2 s. A GPU or a newer CPU would cut both steps; the design does not depend on one.

## M4: agent with tools (manuals + mission-log database)

**Data.** `scripts/make_mission_db.py` generates a **synthetic** SQLite mission log. It is labelled as such in its `meta` table. It holds a fictional "99th Synthetic" brigade:

| Table | Rows |
|---|---:|
| units | 19 |
| missions | 160 |
| reports | 453 |
| casualties | 81 |
| equipment | 56 |

The data is dated 2030 and is deterministic from a seed. The categories come from the manuals (report types, evacuation precedence, MEDEVAC/CASEVAC), so some questions need both sources. For example: *"How many URGENT casualties were evacuated later than the manuals allow?"* needs the one-hour rule from FM 4-02 para 11-7 and a count from the database.

**Read-only SQL tool** (`src/airgap/sqltool.py`). Three independent guards:

1. The file is opened with SQLite's read-only mode.
2. An authorizer allows only reading actions. Writes, schema changes, PRAGMA and ATTACH are denied; a test shows this holds even if the keyword check is bypassed.
3. Each call runs one statement, returns at most 50 rows and stops after 3 s.

Errors go back to the model, which uses them to fix its query; this happened in 5 of 24 questions.

**Agent** (`src/airgap/agent.py`):

- Qwen3-4B uses llama.cpp's native tool calling (`--jinja`) with two tools, `search_manuals` and `run_sql`, for at most 5 steps.
- Manual passages come back as `[M1]…` and query results as `[Q1]…`, and the answer must cite them.
- The schema, with column comments, is in the system prompt.
- In the first trial the model's date arithmetic on text timestamps went wrong, so the schema now has an `evac_minutes` column. Precomputing a derived value is a schema change, not prompt tuning.

**Evaluation.** 24 questions in `eval/agent_questions.csv`:

| Type | Questions | Answered from |
|---|---:|---|
| sql | 10 | the database |
| both | 8 | database + manuals |
| docs | 3 | the manuals |
| none | 3 | out of scope, must refuse |

Each answer is scored automatically:

- **Right tools**: it used the tools the question needs.
- **Answer correct**: every expected value appears in the answer. Numbers are compared as numbers, and unit names count as unit IDs.
- **SQL execution match**: one of its queries returned the gold query's values.
- **Cites gold passage**: it cites one of the expected manual passages.

Three versions of the agent loop:

| Run | Right tools | Answer correct | SQL execution match | Cites gold passage | Answered with no tool evidence | Cited a label it never received | Median time |
|---|---:|---:|---:|---:|---:|---:|---:|
| free (model decides) | 18/24 | 16/24 | 13/18 | 5/11 | 3 | 2 | 64 s |
| `tool_choice="required"` on turn 1 | 16/24 | 13/24 | 13/18 | 5/11 | 6 | 3 | 93 s |
| **evidence guard** | **20/24** | **17/24** | **15/18** | 5/11 | **0** | **0** | 76 s |

| Evidence-guard run, by type | Answer correct |
|---|---:|
| Database only | 9/10 |
| Both | 4/8 |
| Manuals only | 1/3 |
| Out of scope (refused) | 3/3 |

**What happened.**

- **Free run.** The model sometimes answered without calling a tool. On C01 it answered from memory ("area defense, position defense and mobile defense", which is wrong) and cited a passage `[M2]` it had never retrieved.
- **`tool_choice="required"`.** llama.cpp's forced tool call made it worse: on those questions the output degenerated into emoji loops.
- **Evidence guard.** An answer given before any tool ran is rejected. The model gets one reminder; if it still has no tool results, the agent refuses. This removed every unsupported answer. The cost is that C01 and C02 now refuse instead of answering. That is a safe failure, not a confident wrong one.

**Remaining failures.**

- **Combining both sources:**
  - B03: the search returned FM 3-08 passages instead of FM 4-02 para 11-7, so it found no ROUTINE time limit and refused.
  - B04: the search missed the SPOTREP page with report number S055.
  - B05 and B07: it skipped one of the two tools. B07 is answered from the database alone, so the doctrine half is missing.
  - B02: it listed only 2 of the 4 late casualties, then contradicted itself.
- **A07:** it guessed a wrong unit ID (`T/3-99CAV`), got no rows, and said the troop has no small UAS. That is right by accident, and it is scored wrong.

**Disclosure.** I fixed scorer false negatives after seeing the first run: unit names vs IDs, "Four" vs "4", 119 vs 119.0. All runs above are scored with the same final scorer. The evidence guard was designed after seeing the free run's failures on these 24 questions.

## M5: offline service in Docker

**Service** (`src/airgap/server.py`): FastAPI with three endpoints:

- `GET /health`
- `POST /ask` with `{"question": ..., "mode": "rag" | "agent"}`
- `GET /`: a one-page web UI with no external assets

The UI shows the answer together with its evidence:

- the passages given to the model, with the cited ones expanded;
- for the agent, every tool call, the SQL it ran and the rows it got back.

`?q=...&mode=agent` in the URL runs a question on load. Only one question is answered at a time, because llama.cpp runs a single slot. The API tests use fake components, so CI needs no models.

![Manuals answer with the cited passage expanded](docs/img/rag.png)

**Image** (`Dockerfile`): `python:3.12-slim` with CPU-only torch, pinned packages and the llama.cpp CPU build. It runs as a non-root user with `HF_HUB_OFFLINE=1`. Size: 2.2 GB on disk, 0.49 GB compressed.

The models (2.5 GB GGUF plus the two small Hugging Face models) and the embedding index are **mounted read-only** rather than copied in. This keeps the image small, and the container cannot change them.

**Offline proof.** `docker/run.sh selftest` runs `docker run --network none ... selftest`, which leaves the container no network interface except loopback. It then:

1. checks that DNS and outbound TCP fail;
2. starts the service;
3. asks three questions through the HTTP API.

The output from this laptop is in `docs/results/selftest_docker.log`:

```
== network check
   dns huggingface.co: failed (gaierror)
   tcp 1.1.1.1:443: failed (OSError)
   -> no network
   health: {'status': 'ok', 'agent': True, 'model': 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf', 'chunks': 11817} (38 s)
== [rag] How many steps does the MDMP have?            -> seven steps, cites FM 5-0 para 5-12 / 1-57    PASS
== [rag] Maximum effective range of the Javelin?       -> NOT IN DOCUMENTS                              PASS
== [agent] How many casualties did A Company, 1-99IN have? -> 11 casualties [Q1]                         PASS
== selftest PASSED | offline: True
```

For interactive use, the port is published only on `127.0.0.1`. The app makes no outbound calls, which the selftest shows.

## Usage

```bash
pip install -r requirements.txt          # plus poppler-utils for pdfinfo / pdftotext
python scripts/fetch_corpus.py           # download + verify the 13 manuals (~110 MB)
python scripts/ingest.py                 # -> data/chunks.jsonl
python scripts/find.py "9-line medevac"  # search, prints citations
python scripts/check_questions.py        # validate eval/questions_*.csv
python scripts/eval_retrieval.py         # retriever comparison (embeds the corpus, ~25 min per index on a 2-core CPU)
python scripts/rerank_depth.py           # rerank depth, failures, refusal thresholds
python scripts/fetch_models.py           # llama.cpp CPU build + GGUF models, SHA-256 checked (~3.6 GB)
python scripts/ask.py "How many steps does the MDMP have?"
python scripts/eval_answers.py models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf qwen3-4b   # answers + grading sheet
python scripts/eval_answers.py --score qwen3-4b                                     # after filling eval/grades_qwen3-4b.csv
python scripts/make_mission_db.py        # synthetic mission-log database -> data/mission_logs.db
python scripts/ask.py --agent "How many URGENT casualties were evacuated later than the manuals allow?"
python scripts/eval_agent.py models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf qwen3-4b     # agent run, scored automatically
python scripts/serve.py serve            # web UI on http://127.0.0.1:8000 without Docker (pip install fastapi uvicorn)
pytest -q
```

## License

Code: MIT. The field manuals are US Government works approved for public release; they are downloaded from armypubs.army.mil, not redistributed here.
