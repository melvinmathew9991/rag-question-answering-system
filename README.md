# RAG-Based AI Question Answering System

Melvin Mathew

Answers students' questions from their study materials, with the document and page used. If the materials do not contain the answer, it says so.

## How it works

```text
INGESTION   file -> read pages -> clean -> hash (duplicate check) -> chunk -> embed -> Chroma
                                                                                         |
QUESTION    question -> embed -> search, filtered by class and subject <-----------------+
                                        |
                          best score above threshold? -- no --> out_of_scope
                                        | yes                        ^
                          Gemini, with numbered context -- cannot answer
                                        | can answer
                          answer + document and page, taken from stored metadata
```

| Layer | Where | What it does |
|---|---|---|
| Notebook | `rag_qa_system.ipynb` | The submitted assignment: complete and self-contained |
| Pipeline | `src/rag_qa/` | The same pipeline as a tested package; search is exact instead of approximate |
| API | `src/rag_qa/api.py` | FastAPI service around the pipeline |
| Web page | `app/streamlit_app.py` | Streamlit page that talks only to the API |
| Evaluation | `eval/` | 91 labelled questions, metrics and stored results |

Main choices: PyMuPDF and python-docx for reading, `BAAI/bge-small-en-v1.5` embeddings (run locally), Chroma for storage, Gemini 3.5 Flash-Lite for answers. The notebook explains the reasons for each.

## Results

All 91 labelled questions through the package with Gemini (`eval/results/package_gemini.json`). Targets were fixed before any improvement work and are judged on the 43 `test` questions.

The answer-page labels were rechecked after this run, because they missed pages that also contain the answer. Both scores are shown for the metrics this affects. The answers are the same; only the labels changed.

| Metric | All | `test` | `test`, rechecked labels | Target (`test`) | Met |
|---|---|---|---|---|---|
| Correct refusals | 24/24 | 12/12 | same | all | Yes |
| Faithfulness (LLM judge) | 60/61 (0.98) | 27/28 (0.96) | same | ≥ 0.95 | Yes, manual check pending |
| Service errors | 0/91 | 0/43 | same | ≤ 1% | Yes |
| Retrieval recall@5 | 62/67 (0.93) | 27/31 (0.87) | 29/31 (0.94) | ≥ 0.94 (at most 2 misses) | Borderline, rechecked labels only |
| Retrieval MRR@10 | 0.80 | 0.80 | 0.83 | ≥ 0.85 | No |
| Answer rate | 61/67 (0.91) | 28/31 (0.90) | same | ≥ 0.95 | No |
| False refusals | 6 | 3 | same | ≤ 1 | No |
| Citation accuracy | 55/61 (0.90) | 24/28 (0.86) | 27/28 (0.96) | ≥ 0.92 | Rechecked labels only |
| Citation precision | 0.81 | 0.79 | 0.89 | ≥ 0.85 | Rechecked labels only |

The higher scores come from better labels, not a better system: the baseline rises in the same way. The targets were set with the original labels. `eval/label_recheck.md` lists every change and its limits.

The system is reliable at refusing what it cannot answer. The misses are mostly in retrieval. Known causes: some Gravitation pages store their text in an unreadable font encoding, and a few answers rank just outside the top five. `planning/TARGETS.md` lists every case and the planned fix.

### After Sprint 3 (2026-12-18, development branch)

One run on the 43 `test` questions with the Sprint 3 settings (`eval/results/test_sprint3.json`, judged in `judge_test_sprint3.json`), scored with the rechecked labels. Changes: the unreadable font encoding is decoded, and the refusal threshold is 0.60 instead of 0.66.

| Metric (`test`) | Submitted | After Sprint 3 | Target | Met |
|---|---|---|---|---|
| Retrieval recall@5 | 29/31 (0.94) | 30/31 (0.97) | ≥ 0.94 | Yes |
| Retrieval MRR@10 | 0.83 | 0.87 | ≥ 0.85 | Yes |
| Citation accuracy | 27/28 (0.96) | 29/29 (1.00) | ≥ 0.92 | Yes |
| Citation precision | 0.89 | 0.97 | ≥ 0.85 | Yes |
| Faithfulness (LLM judge) | 27/28 (0.96) | 28/29 (0.97) | ≥ 0.95 | Yes, manual check pending |
| Correct refusals | 12/12 | 12/12 | all | Yes |
| Answer rate | 28/31 (0.90) | 29/31 (0.94) | ≥ 0.95 | No (q051, q066) |

The submitted version on `main` (tag `v1.0-submitted-link`) is unchanged; this work is on the `develop` branch.

## Run it

1. Use Python 3.11 or later.
2. Create a virtual environment and install the packages:
   ```
   python -m venv .venv
   .venv\Scripts\activate          (Windows)
   source .venv/bin/activate       (macOS / Linux)
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and replace `your_key_here` with a Gemini API key (free from Google AI Studio).
4. Start `jupyter lab`, open `rag_qa_system.ipynb` and choose **Restart Kernel and Run All Cells**.

The embedding model downloads once, on the first run.

## Run the web app (proof of concept)

A FastAPI backend and a Streamlit page for students and teachers. After steps 1–3 above (the packages in `requirements.txt` include both), open two terminals in the project root with the virtual environment active:

```
pip install -e .                                   (once: makes the rag_qa package importable)
uvicorn rag_qa.api:app --port 8000                 (terminal 1: the API)
streamlit run app/streamlit_app.py                 (terminal 2: the page)
```

Then open http://localhost:8501. On its first start the API indexes the seven files in `data/` into `chroma_db/` (about 2–3 minutes); later starts reuse the index. Interactive API documentation is at http://localhost:8000/docs.

- **Ask:** choose the class and subject in the sidebar and type a question. The answer shows the status (answered, not covered, or service problem), the documents and pages it is based on, and the model that wrote it.
- **Study materials:** the indexed files per class and subject; teachers can upload a PDF, DOCX or TXT file (up to 20 MB) with its class, subject and chapter, or remove one.

| Endpoint | What it does |
|---|---|
| `GET /health` | Status, number of chunks and documents, answering and fallback model |
| `POST /ask` | `{"question", "class_id", "subject"}` → answer, sources, status, `answered_by` |
| `GET /documents` | Indexed documents with class, subject, chapter, chunks and pages |
| `POST /documents` | Upload a file (form fields `class_id`, `subject`, `chapter`) and index it |
| `DELETE /documents/{filename}?class_id=&subject=` | Remove a document from the index |

Limits of this proof of concept: one process serves all requests in turn, there is no login, and answers are not streamed (planned for Sprints 5 and 7). Chroma runs embedded in the API process; no Chroma server is started.

## Use it as a Python package

The notebook is the submitted assignment and is self-contained. The same pipeline is also available as the `rag_qa` package in `src/`; `eval/check_parity.py` confirms that it behaves exactly like the notebook.

```
pip install -e ".[dev]"
```

```python
from dotenv import load_dotenv
from rag_qa import RAGPipeline, config_from_env

load_dotenv()
pipeline = RAGPipeline(config_from_env(), reset=True)
pipeline.ingest_dataset()
print(pipeline.ask_question("What is the law of conservation of momentum?", 11, "physics"))
```

**Local model.** To answer with a local model through [Ollama](https://ollama.com) instead of Gemini, run `ollama pull llama3.1:8b`, then set `RAG_QA_PROVIDER=ollama` (and optionally `RAG_QA_MODEL`), or pass `config_from_env(llm_provider="ollama", llm_model="llama3.1:8b")`. No API key is needed.

**Fallback when Gemini is unavailable.** Set `RAG_QA_FALLBACK=ollama` (optionally `RAG_QA_FALLBACK_MODEL`, default `llama3.1:8b`). When Gemini still fails after its retries (rate limit, spent daily quota, outage, network problem), the question is answered by the local model, and Gemini is skipped for the next 5 minutes. A Gemini reply that the question cannot be answered is final and is never retried locally. `pipeline.answered_by` names the model behind each answer, and a warning is logged on every switch. The fallback is off by default and always off in `eval/run_eval.py`: `llama3.1:8b` refuses correctly (12/12 on `dev`) but its faithfulness, 0.88, is below the 0.95 target, so it is for emergencies only.

**Tests and evaluation.**

| Command | What it does |
|---|---|
| `pytest` | Offline tests: readers, chunking, storage, retrieval, refusal paths, providers, fallback, API and web page, notebook and secrets checks |
| `ruff check .` | Lint |
| `python eval/check_parity.py` | Package vs notebook on all labelled questions (offline, fake LLM) |
| `python eval/run_eval.py --name <run>` | Full evaluation; see `eval/README.md` |

## Project status

The assignment notebook is complete and tagged `v1.0-submission`; the repository as submitted is tagged `v1.0-submitted-link`. Work since then is on the `develop` branch and follows `planning/SPRINTS.md`:
- **Sprint 1 (done):** an evaluation set of 91 labelled questions, a measured baseline and locked targets.
- **Sprint 2 (done):** the `rag_qa` package, offline tests and CI, a local-model option that was evaluated (`eval/results/local_models_dev.md`), and a full Gemini run confirming the package matches the notebook.
- **Local-model fallback (built early, off by default):** answers from `llama3.1:8b` when Gemini is unavailable.
- **Sprint 3 (nearly done):** exact search (default); private-use font text decoded, so all Gravitation pages are readable (brought forward from Sprint 4); refusal threshold recalibrated to 0.60; chunks labelled by end-of-chapter section; reranking, hybrid search, neighbouring chunks and an exercise penalty built and measured, all off by default because none improved the `dev` results enough for its cost; a second judge (`llama3.1:8b`) compared with Gemini. Left: the manual check of 20 answers.
- **Sprint 5 (proof of concept):** the FastAPI backend and Streamlit page described above.

Where the quality targets stand is in `planning/TARGETS.md`; progress is recorded in `docs/SPRINT_LOG.md`.

## Contents

| Item | Purpose |
|---|---|
| `rag_qa_system.ipynb` | Full implementation, tests and explanations |
| `app/` and `src/rag_qa/api.py` | Web app: Streamlit page and FastAPI backend (see "Run the web app") |
| `src/rag_qa/` | The pipeline as a package: `config`, `ingest`, `chunking`, `store`, `retrieve`, `keyword`, `rerank`, `generate`, `pipeline`, and the HTTP API in `api` |
| `tests/` | Offline test suite, run by GitHub Actions on every push |
| `eval/` | Labelled questions, evaluation and parity scripts, results |
| `pyproject.toml` | Package definition, lint and test settings |
| `data/` | Five Class 11 Physics chapters and one Class 8 Science chapter (NCERT), plus revision notes in DOCX |
| `requirements.txt` | Package versions used |
| `.env.example` | Template for the API key and the optional settings (model, local fallback, API address) |
| `get_dataset.py` | Downloads the six NCERT chapters into `data/` and checks each one |
| `planning/SPRINTS.md`, `planning/TARGETS.md` | Sprint plan, and the locked quality targets |
| `docs/SPRINT_LOG.md` | What each sprint built, measured and changed |

Generated and private files are not committed: `.env` (your key), `.venv/`, `chroma_db/` (the index: rebuilt by the notebook and by evaluation runs, kept between starts by the web app), files uploaded through the web app (`data/uploads/`) and any ZIP files.

## Data sources

The six PDFs are unmodified chapters of NCERT textbooks, downloaded from the official site, https://ncert.nic.in/textbook.php. They are included only as study material for this assignment, and copyright remains with NCERT.

| File | NCERT source | Chapter |
|---|---|---|
| `physics_11_ch04_laws_of_motion.pdf` | `keph104.pdf` | Physics Part I, Class 11, Ch. 4: Laws of Motion |
| `physics_11_ch05_work_energy_power.pdf` | `keph105.pdf` | Physics Part I, Class 11, Ch. 5: Work, Energy and Power |
| `physics_11_ch07_gravitation.pdf` | `keph107.pdf` | Physics Part I, Class 11, Ch. 7: Gravitation |
| `physics_11_ch09_fluids.pdf` | `keph202.pdf` | Physics Part II, Class 11, Ch. 9: Mechanical Properties of Fluids |
| `physics_11_ch10_thermal.pdf` | `keph203.pdf` | Physics Part II, Class 11, Ch. 10: Thermal Properties of Matter |
| `science_08_pressure.pdf` | `hecu106.pdf` | Curiosity, Science Class 8, Ch. 6: Pressure, Winds, Storms, and Cyclones |

`physics_11_notes.docx` contains short revision notes written for this project.
