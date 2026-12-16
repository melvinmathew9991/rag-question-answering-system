# Sprint log

> **Current status (2026-12-16):** Sprint 1 complete: baseline measured, targets locked, manual faithfulness check confirmed. Plan: `planning/SPRINTS.md`. Entries are kept as written at the time.

## Sprint 1: Evaluation set and baseline (2026-12-16, complete)

**Built**
- `eval/questions.jsonl`: 91 questions: 67 answerable (all six PDFs and the notes, both classes), 10 near misses, 10 unrelated (one is a prompt-injection attempt), 4 wrong-class. Split 48 `dev` / 43 `test`, alternating within each type and document. Expected pages were found by reading the decoded PDF text.
- `eval/validate_labels.py`: checks every key phrase is on a labelled page, that no v1 tuning question is reused, and that ids, types and splits are valid. All 91 labels pass.
- `eval/run_eval.py`: loads the pipeline from the notebook's own code cells, indexes all seven files, and records retrieval rank, status, citations, an LLM faithfulness verdict, latency and tokens for each question. Writes a JSON result and a CSV of 20 answers for manual review.
- `eval/README.md`: format, usage and metric definitions.

**Results (`baseline_v1.json`, all 91 questions)**

| Metric | dev | test | all |
|---|---|---|---|
| Retrieval recall@5 | 35/36 | 27/31 | 62/67 (0.93) |
| Retrieval MRR@10 | 0.81 | 0.80 | 0.80 |
| Answered (excluding service errors) | 31/34 | 25/27 | 56/61 (0.92) |
| False refusals | 3 | 2 | 5 |
| Service errors (rate limits) | 2 | 4 | 6 |
| Citation accuracy | 31/31 | 20/25 | 51/56 (0.91) |
| Faithfulness (LLM judge) | 29/30 | 22/24 | 51/54 (0.94) |
| Correct refusals | 12/12 | 12/12 | 24/24 |

Median latency for answers with one clean LLM call: 5.6 s; mean prompt 912 tokens.

**Findings**
- **Hidden text in Gravitation.** 7 of 17 pages store their text in a private-use font encoding (each letter shifted to U+F0xx), so they are indexed as unreadable characters. Kepler's law of periods (page 3) and the universal law of gravitation (page 4) are never retrieved. A one-line decode fixes it; scheduled as the first task of Sprint 4.
- **Refusals are reliable.** All 24 questions that should be refused were refused, 21 of them by the score threshold before any LLM call, including the prompt-injection attempt.
- **False refusals have three causes:** answer page not retrievable (q023), score below the threshold although the right page ranked first (q043, q066), and the LLM declining despite a correct page (q026 formula-heavy page, q048 answer at rank 4).
- **Free-tier rate limits.** Even with 6–8 s between calls, 6–7 of 91 questions failed after v1's retries (10 s, 30 s). Two full runs agreed on every retrieval number and within one question on every quality metric, so the errors are a property of v1 under the free tier, not noise.

**Deviations**
- The first full run (`baseline_v1_attempt1_ratelimited.json`, 4.5–6 s spacing) had 7 service errors. It was rerun with 8 s spacing; the rerun is the baseline and the first run is kept as evidence.
- Two "duplicate" questions are intentional: the wrong-class questions reuse Class 11 wording under Class 8. The validator checks duplicates by question, class and subject.

**Owner decisions (2026-12-16)**
- `planning/TARGETS.md` approved as drafted and locked before any retrieval or prompt change.

**Manual faithfulness check (2026-12-16)**
- The 20 answers in `eval/results/baseline_v1_review.csv` were checked claim by claim against the decoded text of their cited pages.
- 19/20 supported. The one unsupported answer, q029, adds a reason ("gravity pulls on them both in the same way") that is not in the notes.
- The LLM judge agreed on 19/19 of the answers it scored. q049, a judge error, was checked by hand and is supported.
- The judge is accurate enough to use as the faithfulness metric in later sprints. The manual spot check is repeated at the end.

- Verdicts confirmed by the owner on 2026-12-16.

**Plan change**
- Added Sprint 9 (optional) to `planning/SPRINTS.md`: grade student answers on meaning with a rubric, validated against teacher grades and fairness checks. The strict faithfulness rule applies to the system, not to students.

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
