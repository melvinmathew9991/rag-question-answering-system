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

## Contents

| Item | Purpose |
|---|---|
| `RAG_QA_System_Melvin_Mathew.ipynb` | Full implementation, tests and explanations |
| `data/` | Five Class 11 Physics chapters and one Class 8 Science chapter (NCERT), plus revision notes in DOCX |
| `requirements.txt` | Package versions used |
| `.env.example` | Template for the API key file |
| `get_dataset.py` | Downloads the six NCERT chapters into `data/` and checks each one |
| `check_and_zip.py` | Cleans and checks the run notebook, then builds the submission ZIP |
| `planning/SPRINTS.md` | Sprint plan for extending the project |
| `docs/SPRINT_LOG.md` | What each sprint built, measured and changed |

Generated and private files are not committed: `.env` (your key), `.venv/`, `chroma_db/` (rebuilt on every run) and the ZIP.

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
