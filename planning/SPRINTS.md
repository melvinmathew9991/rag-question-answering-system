# Sprint plan

From an assignment notebook (v1.0) to a tutoring service that is measured, tested and usable (v2.0).

> **Status (2026-12-18):** Sprints 0–2 done. Sprint 3 nearly done: font fix and threshold 0.60 on; `test` run met recall, MRR, citations, refusals and faithfulness, not answer rate; the manual check of 20 answers and the PR into `develop` remain. Sprint 5 brought forward as a proof of concept for the submission and merged (PR #7). The rest of Sprint 3 and Sprints 4, 6, 7 and 8 remain. Live record: `docs/SPRINT_LOG.md`.

## Working rules

1. **One branch per sprint**, named `sprint-N-<topic>`, merged only when its "Done when" is met. While the submitted GitHub link is being graded, sprint branches start from and merge into `develop`; `main` stays at tag `v1.0-submitted-link` (from 2026-12-18).
2. **Measure before changing.** The evaluation set and baseline (Sprint 1) are committed before any retrieval or prompt change. Every later sprint reports its numbers against that baseline.
3. **Change one thing at a time.** Each retrieval change is evaluated on its own before it is combined with others, so a regression can be traced to its cause.
4. **Never tune on the test questions.** Questions are split into `dev` (for tuning thresholds and settings) and `test` (scored once per sprint).
5. **`v1.0-submission` and `v1.0-submitted-link` are never changed.** The first is the notebook as first submitted, the second the repository as it stood when the link was submitted; both stay reproducible.
6. **No secrets or personal paths in commits or outputs.** Sprint 2 adds this as an automated test (the earlier `check_and_zip.py` script was removed; its logic is kept at tag `v1.0-submission`).
7. **One model per evaluation run.** Each run names its answering model (and judge model) and records it in the results. A run never mixes models, so a fallback is switched off while evaluating. Official baseline and `test` scores use Gemini; a local model may be used for quick `dev` experiments.

Estimates are in working days for one person.

| Sprint | Branch | Goal | Estimate |
|---|---|---|---|
| 0 | (`main`) | Assignment submission | Done |
| 1 | `sprint-1-evaluation` | Labelled questions, metrics, v1 baseline, targets | 2 days |
| 2 | `sprint-2-package` | Tested Python package with CI; LLM provider interface; local models compared | 3 days |
| 3 | `sprint-3-retrieval` | Reranking, hybrid search, neighbouring chunks | 2–3 days |
| 4 | `sprint-4-ingestion` | Section-aware chunking, formulas, full Class 11 Physics | 3 days |
| 5 | `sprint-5-api-ui` | FastAPI service and Streamlit interface | 2–3 days |
| 6 | `sprint-6-tutor` | Follow-ups, hint mode, quiz generation | 3 days |
| 7 | `sprint-7-hardening` | Caching, cost and latency, safety, monitoring, local-model fallback | 3 days |
| 8 | `sprint-8-release` | Final evaluation, documentation, `v2.0.0` | 1–2 days |
| 9 | `sprint-9-assessment` | Optional: grade student answers with a rubric, validated against teachers | 4–5 days |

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
- `pyproject.toml`, `ruff`, `pytest`, `Makefile` (removed on 2026-12-18).
- Tests that need no network: readers and edge cases (empty, damaged, duplicate, updated), chunking limits and overlap, metadata filters, response structure, refusal paths with a fake LLM, and a notebook scan for API keys, local user paths, cell errors and run order (rebuilt from the removed `check_and_zip.py`, see tag `v1.0-submission`).
- GitHub Actions workflow (lint and tests on a CPU runner).
- The notebook imports the package instead of defining everything itself. *(Changed in Sprint 2: the submitted notebook stays self-contained, and `eval/check_parity.py` proves the package matches it. See the sprint log.)*
- **LLM provider interface** in `rag_qa.generate`: one function signature, two implementations. Gemini (the default) and a local model through Ollama, using the same system rules and the same JSON schema (`answerable`, `answer`, `used_context`) via Ollama's structured output. The provider and model name come from config.
- `eval/run_eval.py` gains `--provider` and `--judge-provider`, and records both in the results.
- **Evaluate local models on `dev`** (Gemini still answers in the official baseline): `llama3.1:8b` (already installed) and `qwen2.5:7b-instruct`, each as the answering model. Compare refusal accuracy, answer rate, faithfulness and latency with Gemini in `eval/results/local_models_dev.md`.
- **Independent judge:** rerun the baseline's faithfulness check with a local model as judge, so answers are no longer graded only by the model that wrote them. Report agreement between the two judges.
**Outputs:** package, test suite, CI workflow, slimmer notebook, provider interface, local-model comparison on `dev`.
**Done when:** CI is green; rerunning the Sprint 1 evaluation with Gemini gives the **same numbers** as the baseline (the refactor changed nothing); the local-model comparison is written up with a clear verdict on whether a local model is good enough to be a fallback.

## Sprint 3: Retrieval upgrade
**Tasks:** each change is a separate commit, evaluated on `dev` alone, then combined. Faithfulness is reported by both judges: Gemini, and `llama3.1:8b` as the second judge (Sprint 2). Answers the judges disagree on are checked by hand.
- First, exact search: replace Chroma's approximate (HNSW) lookup with exact cosine search over the filtered chunks, so results no longer vary between index rebuilds (Sprint 2 finding, q043). Re-measure the baseline with it.
- Reranking: retrieve 20, rescore with a cross-encoder (e.g. `BAAI/bge-reranker-base`), keep 5.
- Hybrid search: BM25 keyword scores merged with vector scores (reciprocal rank fusion).
- Neighbouring chunks: add the chunk before and after each hit, so ideas that cross a page arrive whole.
- Label chapter exercises and summaries in metadata and rank them lower.
- Recalibrate the refusal threshold on `dev`, per subject, on the reranker's score.
**Outputs:** comparison table (baseline vs each change vs combined), updated threshold.
**Done when:** recall@5 and answer rate meet the Sprint 1 targets on `test` without lowering correct refusals; the Class 8 question that ranked 7th is answered.
**Progress (2026-12-17):** exact search done and merged (PR #5). Reranking, hybrid search and neighbouring chunks built, tested and measured on `dev`, all off by default (results in the sprint log). Not done: exercise labelling, threshold recalibration, the combined `test` evaluation, and the second-judge report (the `dev` runs were judged by Gemini only). Sprint 5 was brought forward before these, for the submission.
**Progress (2026-12-18):** exercise labelling done: chunks carry an end-of-chapter `section`; ranking exercises lower changed nothing on `dev`, so the penalty is off. Second-judge report done (`eval/results/second_judge_sprint3.md`): Gemini stays the metric. Next, in the agreed order: the Sprint 4 font fix (brought forward), then threshold recalibration and the combined `test` evaluation.
**Progress (2026-12-18, later):** font fix done and on (dev recall@5 1.000, MRR 0.868; q023 found). Threshold: one value of 0.60 for both subjects, applied after Gemini refused every near miss on `dev` (answer rate 35/36, correct refusals 12/12). Gemini runs now answer and judge on separate days because of the free-tier quota. Combined `test` run done (`test_sprint3.json`): recall@5 0.968, MRR 0.866, citation accuracy 1.00, correct refusals 12/12 met; answer rate 0.935 not met (q051, q066). Faithfulness judged afterwards: `test` 28/29 (0.966, met), `dev` 34/35. Remaining: the manual check of 20 answers, then the PR into `develop`.

## Sprint 4: Ingestion quality and scale
**Tasks:**
- Decode private-use font characters (U+F020–F07E shifted back to ASCII) during PDF extraction. Found in Sprint 1: 7 of 17 Gravitation pages (1, 3, 4, 8, 13, 14, 16) are indexed as unreadable text, so Kepler's law of periods and the universal law of gravitation cannot be found. First task of the sprint, evaluated on its own.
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
- **Rule: Chroma stays embedded.** The API uses `chromadb.PersistentClient` inside its own process. No Chroma server (`chroma run`, a Chroma container, `HttpClient`) is run or exposed, because `chromadb` 1.5.9 and every earlier version from 0.4.17 have unpatched server vulnerabilities: code injection and missing tenant checks (GHSA-f4j7-r4q5-qw2c, GHSA-36p7-vc44-83pf, GHSA-xph7-9rjv-w5fr, GHSA-2wm9-hf6c-p5cr; Dependabot alerts dismissed on 2026-12-17 as not used). Update `chromadb` once a fixed version is released.
**Outputs:** API, UI, container.
**Done when:** a clean machine runs the system from the README in under 10 minutes; API tests pass in CI.
**Progress (2026-12-17, proof of concept):** FastAPI service with all five endpoints, Streamlit page with asking, upload and removal, API and page tests, README instructions. Not done: streamed answers, clicking a source to show the PDF page, Docker, and the clean-machine timing.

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
- **Local-model fallback** *(brought forward and built on 2026-12-17, off by default; see the sprint log. The API already returns the model name as `answered_by`. What remains here: monitoring the fallback rate, and the retry policy.)* Only if Sprint 2 found a local model good enough. Sprint 2 found that `llama3.1:8b` qualifies as an emergency fallback only: 12/12 correct refusals and faithfulness 0.88 on `dev`. `qwen2.5:7b-instruct` does not qualify. See `eval/results/local_models_dev.md`.
  - Switch to the local model only when Gemini is unavailable after its retries (rate limit, quota exhausted, outage, timeout). A Gemini reply that the question is not answerable is a real answer and is never sent to the local model for a second try.
  - Every answer records which model produced it (in the logs and API response metadata), and the fallback rate is monitored.
  - Clear retry policy: the baseline showed v1's waits of 10 s and 30 s were not enough under free-tier limits (7 of 91 questions failed in the first baseline run).
  - Tests: simulated Gemini failures (429, 503, timeout) route to the local model; a Gemini refusal does not; the response structure is unchanged.
**Outputs:** monitoring logs, gap report, safety test suite, fallback with tests.
**Done when:** safety tests pass; median latency and cost per question are reported and within the targets; with Gemini switched off, the system still answers from the local model, and on `dev` the local model's correct-refusal rate meets the Sprint 1 target (otherwise the fallback stays off and the system reports "service unavailable" instead).

## Sprint 8: Release
**Tasks:** final evaluation on `test`; a two-page results report (baseline vs final, with limitations); a system card; README and architecture diagram; tag `v2.0.0`.
**Outputs:** `reports/RESULTS.md`, `docs/SYSTEM_CARD.md`, release tag.
**Done when:** a clean clone reproduces the evaluation numbers in the report; CI is green.

## Sprint 9: Student answer assessment (optional extension)
**Goal:** grade a student's own written answer the way a teacher does: credit for the right ideas in any wording, extra credit for correct examples and analogies, and feedback that cites the textbook page. The assignment does not ask for this; it extends the system after `v2.0.0`.
**Principle:** the strict faithfulness rule applies to the system's answers, not to students. A student is marked on meaning and correctness, never on matching the book's wording, length, grammar or vocabulary.
**Tasks:**
- Generate a rubric from the retrieved pages: key points with marks, plus common misconceptions.
- Grade with an LLM against the rubric, point by point, by meaning. Separate content that is "not in the book but correct" (no penalty, can earn credit) from "wrong" (loses marks, with an explanation).
- Give rubric credit for clear reasoning and for a correct example or analogy in the student's own words. Language quality is judged on clarity only.
- Write feedback that names what was good, what was missing and the page to read.
- Return a confidence score, and send low-confidence or borderline cases to a teacher for review. The teacher approves or changes every final mark.
**Validation:**
- An assessment set of about 100 student-style answers covering correct answers in plain or second-language English, creative analogies, short and long answers, partly correct answers, misconceptions and off-topic text. Real student answers are used only with consent and anonymised.
- Two teachers grade the set independently. Agreement between them sets the bar.
- The LLM grade is compared with the teachers using quadratic weighted kappa and exact or adjacent mark agreement.
- Fairness checks:
  - Same ideas in short or long form, plain or fluent language, with or without grammar errors: same mark.
  - Correct creative answers: full marks.
  - Grading the same answer three times: same mark.
**Outputs:** `assess/` module, `eval/assessment_set.jsonl`, `reports/ASSESSMENT.md` with agreement and fairness results.
**Done when:** LLM-to-teacher agreement is at least as high as teacher-to-teacher agreement; all fairness checks pass; every mark can be traced to rubric points and a cited page.
