# RAG-Based AI Question Answering System

Melvin Mathew

Answers students' questions from their study materials, with the document and page used. If the materials do not contain the answer, it says so.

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
4. Start `jupyter lab`, open `RAG_QA_System_Melvin_Mathew.ipynb` and choose **Restart Kernel and Run All Cells**.

The embedding model downloads once, on the first run.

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
| `pytest` | Offline tests: readers, chunking, storage, filters, refusal paths, providers, notebook and secrets checks |
| `ruff check .` | Lint |
| `python eval/check_parity.py` | Package vs notebook on all labelled questions (offline, fake LLM) |
| `python eval/run_eval.py --name <run>` | Full evaluation; see `eval/README.md` |

## Project status

The assignment notebook is complete and tagged `v1.0-submission`. Work since then follows `planning/SPRINTS.md`:
- **Sprint 1 (done):** an evaluation set of 91 labelled questions, a measured baseline and locked targets.
- **Sprint 2 (nearly done):** the `rag_qa` package, 65 offline tests and CI, plus a local-model option that was evaluated (`eval/results/local_models_dev.md`).

Progress is recorded in `docs/SPRINT_LOG.md`.

## Contents

| Item | Purpose |
|---|---|
| `RAG_QA_System_Melvin_Mathew.ipynb` | Full implementation, tests and explanations |
| `src/rag_qa/` | The pipeline as a package: `config`, `ingest`, `chunking`, `store`, `retrieve`, `generate`, `pipeline` |
| `tests/` | Offline test suite, run by GitHub Actions on every push |
| `eval/` | Labelled questions, evaluation and parity scripts, results |
| `pyproject.toml`, `Makefile` | Package definition, lint and test settings |
| `data/` | Five Class 11 Physics chapters and one Class 8 Science chapter (NCERT), plus revision notes in DOCX |
| `requirements.txt` | Package versions used |
| `.env.example` | Template for the API key file |
| `get_dataset.py` | Downloads the six NCERT chapters into `data/` and checks each one |
| `planning/SPRINTS.md`, `planning/TARGETS.md` | Sprint plan, and the locked quality targets |
| `docs/SPRINT_LOG.md` | What each sprint built, measured and changed |

Generated and private files are not committed: `.env` (your key), `.venv/`, `chroma_db/` (rebuilt on every run) and any ZIP files.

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
