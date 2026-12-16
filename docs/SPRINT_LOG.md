# Sprint log

> **Current status (2026-12-16):** Sprint 0 done. Next: Sprint 1 (evaluation set and baseline). Plan: `planning/SPRINTS.md`. Entries are kept as written at the time.

## Sprint 0: Assignment submission (2026-12-16)

**Built**
- `RAG_QA_System_Melvin_Mathew.ipynb`: ingestion (PDF, DOCX, TXT), sentence-aware chunking that never crosses a page, BGE-small embeddings, Chroma with metadata filters, Gemini 3.5 Flash-Lite with structured JSON output, `ask_question()`, explanations for every task.
- `get_dataset.py`: downloads the six NCERT chapters; retries and resumes after dropped connections.
- `check_and_zip.py`: checks the notebook (run order, errors, API keys, local paths, test summary) and builds the submission ZIP. *Removed later on 2026-12-16 at the owner's request; the checks return as tests in Sprint 2.*
- Virtual environment (`.venv`, Python 3.11.9), pinned `requirements.txt`, `.env.example`, `.gitignore`, `.gitattributes`, git repository.

**Results (full run, 2026-12-16)**
- Index: 359 chunks from 6 files; 448 after adding the held-back thermal chapter.
- Chunk size: 1,000 characters found the answer in first place for all 6 tuning questions (mean reciprocal rank 1.00), against 0.83 for 500 characters.
- Refusal threshold: 0.66. It blocked 0 of 6 answerable, 2 of 3 near-miss and 3 of 3 unrelated questions; the remaining near miss was refused by the model.
- Test summary: six of six checks pass.

**Deviations**
- Section 5.3: the filter question "What does the pressure of a liquid depend on?" failed for Class 8 because the answer page ranked 7th. Replaced with "How does the pressure of a liquid change with the height of the liquid column?" and recorded as a limitation in Section 6.
- Section 4: the example question was changed to one the materials answer, so the first example shows a successful answer.

**Open (carried to later sprints)**
- Retrieval misses just outside the top five (Sprint 3).
- Exercise sections compete with explanations (Sprint 3).
- Garbled equations (Sprint 4).
- Threshold from a small sample (Sprint 1).

**Release:** tag `v1.0-submission`.
