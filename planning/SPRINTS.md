# Sprint plan

From an assignment notebook (v1.0) to a tutoring service that is measured, tested and usable (v2.0).

> **Status (2026-12-16):** Sprint 0 done and tagged `v1.0-submission`. Sprints 1–8 not started. Live record: `docs/SPRINT_LOG.md`.

## Working rules

1. **One branch per sprint**, named `sprint-N-<topic>`, merged to `main` only when its "Done when" is met.
2. **Measure before changing.** The evaluation set and baseline (Sprint 1) are committed before any retrieval or prompt change. Every later sprint reports its numbers against that baseline.
3. **Change one thing at a time.** Each retrieval change is evaluated on its own before it is combined with others, so a regression can be traced to its cause.
4. **Never tune on the test questions.** Questions are split into `dev` (for tuning thresholds and settings) and `test` (scored once per sprint).
5. **`v1.0-submission` is never changed.** It is the submitted version and stays reproducible.
6. **No secrets or personal paths in commits or outputs.** Sprint 2 adds this as an automated test (the earlier `check_and_zip.py` script was removed; its logic is kept at tag `v1.0-submission`).

Estimates are in working days for one person.

| Sprint | Branch | Goal | Estimate |
|---|---|---|---|
| 0 | (`main`) | Assignment submission | Done |
| 1 | `sprint-1-evaluation` | Labelled questions, metrics, v1 baseline, targets | 2 days |
| 2 | `sprint-2-package` | Notebook code into a tested Python package with CI | 2 days |
| 3 | `sprint-3-retrieval` | Reranking, hybrid search, neighbouring chunks | 2–3 days |
| 4 | `sprint-4-ingestion` | Section-aware chunking, formulas, full Class 11 Physics | 3 days |
| 5 | `sprint-5-api-ui` | FastAPI service and Streamlit interface | 2–3 days |
| 6 | `sprint-6-tutor` | Follow-ups, hint mode, quiz generation | 3 days |
| 7 | `sprint-7-hardening` | Caching, cost and latency, safety, monitoring | 2–3 days |
| 8 | `sprint-8-release` | Final evaluation, documentation, `v2.0.0` | 1–2 days |

---

## Sprint 0: Assignment submission (done)
**Delivered:** notebook with ingestion (PDF, DOCX, TXT), sentence-aware chunking (1,000 characters, 150 overlap), BGE-small embeddings, Chroma with class and subject filters, Gemini 3.5 Flash-Lite with structured output, `ask_question()`, a refusal threshold (0.66) and the model's own `answerable` check. Six NCERT PDFs and one DOCX. All six summary checks pass. Virtual environment, `.gitignore`, `.env.example`, git repository.
**Known weaknesses (inputs to later sprints):**
- The Class 8 answer to "What does the pressure of a liquid depend on?" ranked 7th, so the system refused (Sprint 3).
- Exercise questions at the end of chapters match student questions without answering them (Sprint 3).
- Equations are garbled by text extraction, for example the fluids chapter, page 3 (Sprint 4).
- The threshold comes from 12 questions on one subject (Sprint 1).
- Answer quality is checked by reading only (Sprint 1).

## Sprint 1: Evaluation set and baseline
**Tasks:**
- Write about 80 labelled questions in `eval/questions.jsonl`: about 60 answerable (spread over all six PDFs and the notes, both classes), about 10 near misses (physics not in the materials) and about 10 unrelated. Each answerable question records the expected document, the page(s) that answer it and a key phrase.
- Split them 50/50 into `dev` and `test`, stratified by document and type.
- Retrieval metrics: recall@5, recall@10, mean reciprocal rank.
- Answer metrics: answer rate on answerable questions, correct refusals on the others, citation accuracy (cited page is a labelled answer page), faithfulness (every claim supported by the cited text, judged by an LLM with a manual check of 20 answers).
- Latency and token cost per question.
- Run the v1 system and save `eval/results/baseline_v1.json`.
- Write `planning/TARGETS.md`: the target for each metric, fixed before any improvement.
**Outputs:** question set, `eval/run_eval.py`, baseline results, targets.
**Done when:** the baseline and targets are committed **before** any retrieval or prompt change, and the evaluation can be rerun with one command.

## Sprint 2: Package, tests and CI
**Tasks:**
- Move the code into `src/rag_qa/`: `config`, `ingest`, `chunking`, `store`, `retrieve`, `generate`, `pipeline`.
- `pyproject.toml`, `ruff`, `pytest`, `Makefile`, matching the other projects.
- Tests that need no network: readers and edge cases (empty, damaged, duplicate, updated), chunking limits and overlap, metadata filters, response structure, refusal paths with a fake LLM, and a notebook scan for API keys, local user paths, cell errors and run order (rebuilt from the removed `check_and_zip.py`, see tag `v1.0-submission`).
- GitHub Actions workflow (lint and tests on a CPU runner).
- The notebook imports the package instead of defining everything itself.
**Outputs:** package, test suite, CI workflow, slimmer notebook.
**Done when:** CI is green; rerunning the Sprint 1 evaluation gives the **same numbers** as the baseline (the refactor changed nothing).

## Sprint 3: Retrieval upgrade
**Tasks:** each change is a separate commit, evaluated on `dev` alone, then combined:
- Reranking: retrieve 20, rescore with a cross-encoder (e.g. `BAAI/bge-reranker-base`), keep 5.
- Hybrid search: BM25 keyword scores merged with vector scores (reciprocal rank fusion).
- Neighbouring chunks: add the chunk before and after each hit, so ideas that cross a page arrive whole.
- Label chapter exercises and summaries in metadata and rank them lower.
- Recalibrate the refusal threshold on `dev`, per subject, on the reranker's score.
**Outputs:** comparison table (baseline vs each change vs combined), updated threshold.
**Done when:** recall@5 and answer rate meet the Sprint 1 targets on `test` without lowering correct refusals; the Class 8 question that ranked 7th is answered.

## Sprint 4: Ingestion quality and scale
**Tasks:**
- Section-aware chunking: split on NCERT headings (9.2, 9.2.1…) and store the section title in metadata.
- Equations: try a layout-aware parser (e.g. Marker) on the worst pages; keep it only if faithfulness improves.
- Figure and table captions stored as their own chunks.
- Add all Class 11 Physics chapters (both parts), using `get_dataset.py`.
- Batch ingestion that resumes after a failure and writes an ingestion report (pages, chunks, empty pages, time).
**Outputs:** new chunker, full Class 11 Physics index, ingestion report.
**Done when:** the full syllabus is indexed in one command; evaluation on `test` is no worse than Sprint 3; citations still point to the correct page.

## Sprint 5: API and user interface
**Tasks:**
- FastAPI service: `POST /ask`, `POST /documents` (upload with metadata), `GET /documents`, `DELETE /documents/{id}`, `GET /health`.
- Streamed answers.
- Streamlit page: choose class and subject, ask, see the answer with sources; clicking a source shows that PDF page.
- Teacher upload page.
- Dockerfile and `docker compose up` instructions.
**Outputs:** API, UI, container.
**Done when:** a clean machine runs the system from the README in under 10 minutes; API tests pass in CI.

## Sprint 6: Tutor features
**Tasks:**
- Follow-up questions: conversation memory, and rewriting "why?" into a standalone question before retrieval.
- Hint mode: guide the student towards the answer instead of giving it.
- Quiz generation: multiple-choice and short questions per chapter, each citing its source page.
- Class-aware wording (simpler for Class 8).
- Add follow-up and quiz questions to the evaluation set.
**Outputs:** new modes in the API and UI, extended evaluation.
**Done when:** the new modes pass their evaluation targets; the original metrics do not drop.

## Sprint 7: Production hardening
**Tasks:**
- Cache answers to repeated questions; log latency and token cost per request.
- Refusal-gap report: which questions were refused, grouped by topic, so teachers see what material is missing.
- Safety tests: instructions hidden inside uploaded documents (prompt injection), off-topic and unsafe requests.
- Rate limiting and basic authentication on the API.
- Optional: Qdrant server instead of embedded Chroma, behind the same interface.
**Outputs:** monitoring logs, gap report, safety test suite.
**Done when:** safety tests pass; median latency and cost per question are reported and within the targets.

## Sprint 8: Release
**Tasks:** final evaluation on `test`; a two-page results report (baseline vs final, with limitations); a system card; README and architecture diagram; tag `v2.0.0`.
**Outputs:** `reports/RESULTS.md`, `docs/SYSTEM_CARD.md`, release tag.
**Done when:** a clean clone reproduces the evaluation numbers in the report; CI is green.
