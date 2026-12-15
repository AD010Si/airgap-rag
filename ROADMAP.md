# Roadmap: P4, an offline (air-gapped) document assistant

Militaries and police often cannot send documents to cloud LLMs. The assistant must run
on local hardware, answer only from its documents, cite the exact paragraph, and say
"not in the documents" when the answer isn't there. Target startups: Innefu, NRT, Staqu.

Hardware target: a 2016 laptop (Intel i3-6006U, 2 cores, 11 GB RAM, no GPU), the kind of
machine a field unit might actually have. GPU (Kaggle T4) only for comparisons.

| # | Milestone | What gets built | New skills | Where |
|---|---|---|---|---|
| M1 | **Corpus + ingestion** | 13 public US Army field manuals, verified "approved for public release"; font-aware PDF parser that cuts at numbered paragraphs and glossary terms, so every chunk has a precise citation | PDF layout parsing, chunking for citation, data provenance | Laptop |
| M2 | **Retrieval + eval set** | Question set with gold paragraphs (incl. unanswerable questions); BM25 vs dense vs hybrid (RRF) vs cross-encoder reranking; Recall@k, MRR, CPU latency | Hybrid retrieval, rerankers, retrieval evaluation | Laptop |
| M3 | **Local LLM with citations** | llama.cpp with quantised Qwen2.5-1.5B and Qwen3-4B on the laptop (done; 3B dropped for its research-only license, the 7B Kaggle run skipped because the 4B already reached 0.93 correct); grounded prompt with citations and refusal; answer correctness, citation accuracy, faithfulness, refusal rate, tokens/s | GGUF quantisation, llama.cpp, prompt design for grounding, LLM evaluation | Laptop + Kaggle |
| M4 | **Agent with tools** | Synthetic mission-log database (SQLite, clearly synthetic); tools: search manuals, read-only SQL; tool-calling loop; questions needing docs, data or both (done: 17/24 correct, 0 answers without evidence) | Tool calling / agents, text-to-SQL, guarding tools | Laptop |
| M5 | **Offline service + showcase** | FastAPI + minimal web UI; Docker image run with `--network none` to prove it works offline; README (done: selftest passes offline, web UI with evidence view) | FastAPI, Docker, offline packaging | Laptop |
