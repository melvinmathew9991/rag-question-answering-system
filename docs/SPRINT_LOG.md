# Sprint log

> **Current status (2026-12-18):** Submitted (GitHub link; `main` frozen at tag `v1.0-submitted-link`, work continues on `develop`). Sprints 0 to 2 are complete. Sprint 3 is partly done: exact search is on by default; reranking, hybrid search and neighbouring chunks are built and measured, all off by default; end-of-chapter sections are labelled (penalty off), the second-judge report is done, and private-use font characters are decoded (Gravitation readable); the refusal threshold is now 0.60 (checked with Gemini on `dev`); the combined `test` evaluation is done (recall, MRR, citations, refusals and faithfulness 0.966 met; answer rate 0.935 not met). Left in Sprint 3: the manual check of 20 answers, then a PR from `sprint-3-retrieval` into `develop`. Sprint 5 was brought forward as a proof of concept (FastAPI and Streamlit, PR #7). The local-model fallback (PR #4) is built, off by default. Plan: `planning/SPRINTS.md`. Entries are kept as written at the time.

## Answer-page label recheck (2026-12-17)

**Why:** several citations scored as wrong pointed to pages that do contain the answer.

**Done**
- All 67 answerable questions rechecked by one rule: a page counts only if its own text answers the question. 39 pages added in 30 questions, none removed (`eval/questions.jsonl`).
- Every addition compared with the printed page. A local model, not told which pages were added, accepted 25/39 of them, 64/89 of the original labels and 41/201 of the rejected pages. It is too unreliable to settle single pages.
- Stored answers scored again with the new labels; no model was run.

| `test`, package with Gemini | Original labels | Rechecked labels | Target |
|---|---|---|---|
| Recall@5 | 27/31 (0.87) | 29/31 (0.94) | ≥ 0.94 (at most 2 misses) |
| MRR@10 | 0.80 | 0.83 | ≥ 0.85 |
| Citation accuracy | 24/28 (0.86) | 27/28 (0.96) | ≥ 0.92 |
| Citation precision | 0.79 | 0.89 | ≥ 0.85 |

**Read with care:** the system did not change, the baseline rises too, and the recheck was not blind. Details: `eval/label_recheck.md`; recorded as a deviation in `planning/TARGETS.md`.

## Submission review (2026-12-17)

A check of the whole project before submission: the assignment brief, the code, the documents and the headline numbers quoted in them.

**Fixed (version 1.2.1)**
- A status check that arrived during an upload could leave search working from a half-indexed snapshot, so the new document was stored but never found. `VectorStore.documents()` now reads the collection directly, and the snapshot is dropped after every change instead of before it.
- Removing the last document made the next status check or document list fail. An empty store now works.
- A missing Gemini API key was retried for 40 seconds and then reported only as "unavailable". It now fails at once and the reason is logged.
- 3 new tests, one for each. 120 tests pass.

**Tidied**
- README: architecture and results added.
- Four review sheets that were never filled in were removed; their answers are in the JSON files with the same names.
- Local-model result files renamed so the model is readable (`dev_llama31_8b.json`, `dev_qwen25_7b_instruct.json` and the two `rejudge_baseline_*` files). Only the `name` field inside them changed.
- The headline metrics in the targets, this log and the local-model report were checked against the result files; no corrections were needed.

## Sprint 5 (brought forward): API and web page, proof of concept (2026-12-17)

**Why now:** the project is submitted tonight, and a usable backend and front end matter more for it than the rest of Sprint 3. The remaining Sprint 3 tasks and Sprints 4, 6, 7 and 8 stay in the plan as future work.

**Built**
- `rag_qa.api` (FastAPI): `GET /health`, `POST /ask` (answer, sources, status and `answered_by`), `GET /documents`, `POST /documents` (upload with class, subject and chapter; PDF, DOCX or TXT up to 20 MB; file names cleaned of path parts), `DELETE /documents/{filename}`. The pipeline is built once at start-up and indexes `data/` only when the store is empty; a lock serialises use of the pipeline. Request fields are validated (question 1–1000 characters, class 1–12). Chroma stays embedded (Sprint 5 rule).
- `app/streamlit_app.py`: class and subject chosen from what is indexed; a chat view with the status, cited pages and the model for each answer; a materials tab to list, upload and remove documents; a clear message when the API is down. It talks to the API over HTTP (`RAG_QA_API_URL`).
- `VectorStore.documents()` and `delete_document()`.
- Packaging: extras `api` and `ui` in `pyproject.toml`, the same pins in `requirements.txt`; CI installs `.[dev,api]`. `make api`, `make ui`. Ruff told that FastAPI's `Depends`, `File` and `Form` defaults are intended.
- Tests: 10 API tests (fake embedder, scripted LLM: answers, refusals, validation, upload, list, delete, unsupported, empty and oversized files) and 2 page tests (Streamlit's test runner against a fake API, skipped when Streamlit is not installed). 117 tests pass.

**Checked live** (real index, 448 chunks, Gemini): "What is the law of conservation of momentum?" answered from Laws of Motion p. 10; an off-topic question refused before any model call; the Class 8 pressure question answered from the Class 8 chapter p. 5. The Streamlit page, run headless against the live API, listed Classes 8 and 11 and answered a Bernoulli question citing Fluids p. 19.

**Limits:** one process, requests served in turn; no login or rate limits (Sprint 7); answers not streamed; neighbouring chunks, reranking and hybrid search off.

**Documentation brought up to date for the submission:** README (web app, status, contents), `.env.example` (every optional setting), `eval/README.md` (new flags and retrieval-only metrics), `planning/TARGETS.md` (where each target stands on `test`; no target changed), `planning/SPRINTS.md` (progress of Sprints 3 and 5). Package version 1.2.0. The notebook is unchanged (rule 5).

## Sprint 2 closed: Gemini confirmation run (2026-12-17)

The last open step of Sprint 2: all 91 questions through the package with Gemini, after the daily quota reset (`eval/results/package_gemini.json`, run on `main` at `09c5fce`, exact search, no uncommitted changes).

| Metric (all 91) | Baseline (v1 notebook) | Package |
|---|---|---|
| Retrieval recall@5 / MRR@10 | 0.93 / 0.80 | 0.93 / 0.80 |
| Answer rate | 0.84 | 0.91 |
| Service errors | 6 | 0 |
| False refusals | 5 | 6 |
| Citation accuracy | 51/56 (0.91) | 55/61 (0.90) |
| Faithfulness (Gemini judge) | 51/54 (0.94) | 60/61 (0.98) |
| Correct refusals | 24/24 | 24/24 |

- **Retrieval identical:** every question has the same rank and top 5 as the baseline, q043 included.
- The 6 baseline service errors (rate limits) were all answered. 5 questions still needed a retry; the retry policy recovered every one.
- q051 went from answered to refused (answer at rank 4; the baseline answer cited the wrong page). Model variation on a borderline case.
- Citations: 4 of the 6 wrong citations were wrong in the baseline too. The new ones, q033 and q050 (`dev`), cite another page although the right page was in the context.
- Faithfulness: only q034 is unsupported, as in the baseline; q059 passed the judge this time.
- Latency (median 1.8 s against 13.1 s) is not comparable: the baseline included rate-limit retry waits on a busy quota. Its median for answers with one clean call was 5.6 s.
- Mean prompt tokens 912 → 998, because the 6 baseline errors (0 tokens) are now answered.
- **Verdict:** the package reproduces the v1 notebook with real Gemini answers. Sprint 2 is complete. Results confirmed by the owner on 2026-12-17.

## Sprint 3: Retrieval upgrade (started 2026-12-17, in progress)

**Branching from 2026-12-18:** the assignment was submitted as a GitHub link, which shows `main`. `main` (`81e9efb`) is tagged `v1.0-submitted-link` and stays unchanged until grading is over; work continues on `develop`, with sprint branches cut from it. **Order agreed with the owner:** exercise labelling and the second judge first, then the private-use font fix brought forward from Sprint 4, then threshold recalibration and the combined `test` evaluation, so that the threshold and the one-time `test` run see the repaired Gravitation pages.

### End of day 2026-12-18: where to pick up

- Branch `sprint-3-retrieval`, pushed; no PR yet. `main` untouched (tag `v1.0-submitted-link`), `develop` = `main` so far.
- **Next:** (1) manual faithfulness check of 20 answers from `test_sprint3.json` and `dev_gemini_threshold_0.60.json`, including q022 and q067; (2) PR from `sprint-3-retrieval` into `develop`, recording answer rate as not met; (3) Sprint 4, starting with section-aware chunking (the notes DOCX by topic, for q066).
- **Gemini quota:** about 150 calls a day on the free tier, reset at midnight Pacific time (13:30 India time). Answer with `--no-judge` and judge later with `--rejudge`.
- **Local index:** delete `chroma_db/` before running the web app, so it re-indexes with decoded text.

### Combined `test` evaluation (2026-12-18)

One run on `test` with the final Sprint 3 settings (`test_sprint3.json`, commit `a6f7c42`, clean tree, Gemini, `--no-judge` to stay within the quota; complete, no service errors). Full table in `planning/TARGETS.md`.

- **Met:** recall@5 30/31 (0.968), MRR@10 0.866, citation accuracy 29/29, citation precision 0.966, correct refusals 12/12, prompt tokens 1,098, service errors 0.
- **Not met:** answer rate 29/31 (0.935, target 0.95) and false refusals 2 (target ≤ 1): q051 (answer at rank 4, refused by Gemini) and q066 (answer only in the notes DOCX, not in the top 10).
- **Faithfulness (judged afterwards by Gemini from the stored answers, `judge_test_sprint3.json`): 28/29 (0.966), target ≥ 0.95, met.** The one flag is q022: the answer states Kepler's law of periods correctly, then adds "planets farther from the Sun take much longer to complete one orbit", which follows from the law and Table 7.1 but is not said in words. To settle in the manual check.
- `dev` answers at threshold 0.60, judged the same way (`judge_dev_gemini_threshold_0.60.json`): 34/35 (0.971). The one flag, q067, is a real small addition: it names honey as a thick liquid, where the page names coal tar, blood and glycerine.
- **Still open:** the manual check of 20 answers that the faithfulness target asks for.
- Sprint 3's "Done when" (recall@5 and answer rate meet the targets on `test` without lowering correct refusals; the Class 8 question that ranked 7th is answered) is **met for recall and refusals, not for answer rate.** The Class 8 pressure question (q059) now ranks 3rd and is answered with a labelled citation.

### Change 7: refusal threshold recalibration (2026-12-18, 0.66 → 0.60, applied)

Tuned on `dev` only, on the best cosine score with decoded text (`dev_decoded.json`); the reranker is off, so there is no reranker score to calibrate. The threshold is a cheap first gate; Gemini's own `answerable` check is the second.

| Threshold | Answerable blocked (of 36) | Near misses sent to Gemini (of 5) | Unrelated sent (of 5) | Wrong class sent (of 2) |
|---|---|---|---|---|
| 0.55–0.58 | 0 | 5 | 1 | 1 |
| 0.59 | 0 | 5 | 1 | 0 |
| **0.60** | **0** | **4** | **1** | **0** |
| 0.62 | 1 | 3 | 1 | 0 |
| 0.66 (current) | 1 (q043) | 0 | 1 | 0 |

- Physics: answerable 0.611 (q043) to 0.855; near misses 0.593 to 0.642, so they overlap the answerable range and no threshold separates them. The unrelated q084 ("rules of cricket", 0.704) already passes 0.66 and Gemini refuses it in every run. At 0.66, q029 passes by 0.0003.
- Science (Class 8): answerable 0.709 to 0.846, wrong-class 0.527 and 0.587. Any value between them works.
- **Per-subject thresholds are not needed:** one value of 0.60 passes every answerable `dev` question in both subjects and blocks both wrong-class questions. Science has only 7 `dev` questions, too few to tune a value of its own.
- **Proposal: 0.66 → 0.60**, which fixes q043 and gives q029 a margin. The cost is 4 more near misses reaching Gemini (q068, q072, q074, q076), so the guardrail now depends on Gemini refusing them.
- **Not changed until checked.** The next `dev` run with Gemini used `--score-threshold 0.60` (new option in `run_eval.py`); the default would change only if Gemini refused all four near misses and every other refusal held.

**Gemini check on `dev`** (`dev_gemini_threshold_0.60.json`, commit `d92b263`, answers not judged yet; against `package_gemini` `dev`, both scored with the rechecked labels):

| `dev` | Before (0.66, text not decoded) | After (0.60, decoded) |
|---|---|---|
| Recall@5 | 0.972 | 1.000 |
| MRR@10 | 0.808 | 0.868 |
| Answer rate | 0.917 (33/36) | **0.972 (35/36)** |
| False refusals | 3 (q023, q043, q048) | **1 (q048)** |
| Correct refusals | 12/12 | **12/12** |
| Citation accuracy / precision | 1.000 / 0.985 | 1.000 / 0.986 |
| Service errors | 0 | 0 |
| Mean prompt tokens | 1,021 | 1,166 (more questions reach the model) |

- All five near misses, the unrelated q084 and both wrong-class questions were refused by Gemini. q023 (font fix) and q043 (threshold) are now answered.
- q048 (anomalous expansion of water) is refused by Gemini itself, not by the threshold: its answer page is at rank 4.
- **Decision:** default `score_threshold` 0.60. `check_parity.py` keeps 0.66 for the v1 notebook comparison; parity still holds. Faithfulness of these answers is judged later with `--rejudge` (quota).

### Change 6: private-use font characters decoded (2026-12-18, on; brought forward from Sprint 4)

**Built**
- `rag_qa.ingest.decode_private_use()`: characters U+F020–F07E are shifted back by 0xF000 to the ASCII they stand for. Other private-use glyphs (equation bracket pieces, U+F8xx, about 300 characters) are kept. Applied in `clean_text()` for every format.
- Config `decode_private_use` (on). `check_parity.py` turns it off, because the v1 notebook read the text without it; parity still holds.
- 3 tests; 133 pass.

**Effect on the index:** 448 → 446 chunks. Gravitation: 48 of 60 chunks change and are now readable, including Kepler's law of periods and the chapter summary (pages 13–14, now labelled `summary`). Work, Energy and Power: 2 chunks change (equation parentheses). Other documents unchanged. The labels still validate.

**Results on `dev`, retrieval only (`dev_decoded.json`):** recall@5 0.972 → **1.000**, MRR@10 0.840 → **0.868**. q023 (universal law of gravitation) goes from not found to rank 1, top score 0.70 → 0.83. Threshold blocks unchanged.

**Gemini on `dev`: not completed.** The free-tier daily quota ran out at q050 (`429 RESOURCE_EXHAUSTED`); 7 of 48 questions failed and 4 answers were not judged, so the run was set aside. Before that, q023 was answered for the first time and judged faithful. To stay within the quota, answering and judging are run on separate days from now on (`--no-judge`, then `--rejudge`).

**Note for local use:** an index built before this change still holds the unreadable text. The web app indexes only an empty store, so delete `chroma_db/` once.

### Second judge (2026-12-18)

Three sets of Gemini answers judged again by `llama3.1:8b`, and all 16 disagreements checked by hand against the exact context (`eval/results/second_judge_sprint3.md`).

| Answers | Agreement | Gemini | llama3.1:8b | By hand |
|---|---|---|---|---|
| `package_gemini` (current default, 61 answers) | 0.90 | 0.98 | 0.92 | 1.00 |
| `dev`, neighbouring chunks 2 (33) | 0.82 | 0.91 | 0.91 | 0.94 |
| `dev`, exercise penalty 0.05 (33) | 0.88 | 1.00 | 0.88 | 1.00 |

- Gemini was right in 14 of 16 disagreements. llama3.1:8b mostly objects to paraphrase ("force acting per unit area"); Gemini's two misses were strict calls (q034, q067).
- **Gemini stays the faithfulness metric;** llama3.1:8b serves as a filter for which answers to read by hand.
- The open question from change 4 is settled: with neighbouring chunks, two answers really do add unsupported detail (q021, q029), and q067 was a judge error. Faithfulness 0.94 by hand, so neighbouring chunks stay off.

### Change 5: end-of-chapter sections (2026-12-18, labels on, penalty off)

**Built**
- `rag_qa.chunking.label_sections()`: every chunk is labelled `body`, `summary`, `points_to_ponder` or `exercises` from the chapter headings (`SUMMARY`, `POINTS TO PONDER`, `EXERCISES`, `ADDITIONAL EXERCISES`; Class 8: "Snapshots", "Keep the curiosity alive", "Discover, design, and debate"). Chunk boundaries do not change. A chunk that holds a heading takes the section covering most of its text; a new page continues the furthest section reached, so the Class 8 "Snapshots" box inside the exercises does not turn the next page into summary.
- Stored as chunk metadata `section` and returned on every `Hit`. Chunks indexed earlier count as `body`.
- Config `section_penalty` (0 = off) and `demoted_sections` (`exercises`): demoted chunks rank as if their cosine score were that much lower; the score itself is unchanged. Needs exact search. `run_eval.py --section-penalty`, `--demote`.
- The refusal threshold now takes the highest cosine score among the vector hits rather than the first one (the same value whenever nothing reorders them).
- `check_parity.py` ignores the new `section` key; parity with the v1 notebook still holds (448 chunks, identical vectors and results).
- 10 tests (`tests/test_sections.py`); 130 pass.

**Labels on the dataset:** 85 of 448 chunks are end matter (summary, points to ponder, exercises); checked page by page against the PDFs. Gravitation has no `SUMMARY` label yet: that page is unreadable until the font fix.

**Results on `dev`**
- Exercise chunks rarely compete with answers under exact search: the only answer they push out is q023, whose answer page is unreadable.
- Retrieval only (`dev_sections_*.json`): penalty 0.02, 0.05, 0.1 or 1.0 on exercises changes no answer rank (recall@5 0.972, MRR 0.840 throughout); it replaces exercise chunks in the context of 13 questions. Demoting summary and points to ponder as well lowers MRR to 0.812 (q003 and q033 have their answer in a summary).
- Gemini, penalty 0.05 (`dev_gemini_sections_0.05.json`) against `package_gemini` `dev`, both scored with the rechecked labels: answer rate 0.917 both, citation accuracy 1.00 both, citation precision 0.985 both, faithfulness 1.00 both, correct refusals 1.00 both. All 13 changed contexts gave the same outcome. (This run started seconds before commit `da63e69`, so its file shows uncommitted changes; the code was identical.)
- **Decision:** labels kept (they cost nothing and Sprint 6 quizzes can use the exercises), penalty off: no measured benefit.

### Change 4: neighbouring chunks (built, off by default)

**Built**
- `add_neighbours()`: the top `neighbour_hits` hits bring the end of the chunk before and the start of the chunk after, in document order across page breaks, each cut to `neighbour_chars` (400) at a word boundary. Neighbours are separate context pieces with their own page, so citations stay correct; chunks already present are not repeated.
- `VectorStore.neighbour_rows()`, kept with the snapshot. `RAGPipeline.context()` returns exactly what the LLM sees; the faithfulness judge in `run_eval.py` now uses it.
- `run_eval.py --neighbours N`; retrieval-only runs report context recall and context size. 8 tests; one caught `cut_text` dropping a whole word when the cut fell exactly between two words (fixed).

**Results on `dev`**
- Context recall 35/36 with 0, 2 or 5 neighbour hits: the only miss (q023) is unreadable text. Context grows by 24% (2 hits) or 63% (5 hits, about 1,500 prompt tokens, over the 1,400 limit).
- Gemini, 2 hits, against today's run without neighbours: answer rate 0.92 both, false refusals 3 both (q023, q043, q048), citation accuracy 0.94 → 0.97, **faithfulness 1.00 → 0.91** (q021, q029, q067 judged unsupported), mean prompt tokens 1,021 → 1,242.
- **Decision:** off by default. The faithfulness drop was not investigated (time); recorded for later.

**Also in this commit:** `VectorStore.documents()` and `delete_document()`, used by the Sprint 5 API.

### Change 3: hybrid search (built, off by default)

**Built**
- `rag_qa.keyword`: a BM25 index (k1 = 1.5, b = 0.75; lower-case words, stopwords and possessive 's removed, final plural "s" dropped) and reciprocal rank fusion. Written in the package: no new dependency, nothing to download.
- `VectorStore.keyword_index()`: built from the same snapshot as exact search, and rebuilt when a document is added or replaced.
- `rag_qa.retrieve.search()` returns (vector hits, final hits). With `hybrid_search`, the vector top 20 and the BM25 top 20 (same filters) are merged by rank fusion (`rrf_k` = 60). Every hit keeps its cosine score, computed from the stored vector for keyword-only hits, and gets `fusion_score`. The refusal threshold still uses the best vector hit. Hybrid search needs exact search.
- Config `hybrid_search` (off), `hybrid_pool` (20), `rrf_k` (60); `run_eval.py --hybrid`, `--hybrid-pool`, `--rrf-k`.
- 9 tests: tokenizer, BM25 ranking, fusion arithmetic and tie order, filters, cosine kept, vector hits unchanged for the threshold, index rebuilt after changes, chunk keys equal stored ids, exact search required. A test caught possessives ("Gauss's") leaving a stray "s" token; fixed.

**Results on `dev` (retrieval only, `dev_hybrid.json`)**

| | Exact search | Hybrid | Reranking 10 × 256 |
|---|---|---|---|
| Recall@5 | 35/36 | 34/36 | 35/36 |
| MRR@10 | 0.81 | 0.79 | 0.87 |
| Right page first | 25 | 25 | 28 |
| Time per question | ~0 | 110 ms | 4.2 s |

- Worse on `dev`. q044 ("What is heat?") fell from rank 3 to 8: with one keyword, BM25 prefers the chunks that use "heat" most (calorimetry, specific heat), not the definition. Three questions slipped from rank 2 to 3; one improved (q029, 3 to 2). Threshold decisions unchanged.
- **`dev` cannot show a recall gain.** Its only miss, q023, is on a Gravitation page whose text is stored in a private-use font encoding (Sprint 4). Every retrieval change on `dev` can only reorder the top 5. The recall target is judged on `test` (4 misses). BM25 weights were not tuned on 36 questions with no headroom.
- **Decision:** kept, off by default. The best combination is evaluated once on `test` at the end of the sprint, as planned.

### Change 2: reranking (built, off by default)

**Built**
- `rag_qa.rerank`: `CrossEncoderReranker` (sentence-transformers, loaded on first use) and `rerank()`, which orders the vector candidates by the cross-encoder's score and keeps `top_k`. Ties keep the vector order. Each hit keeps its vector score and gets `rerank_score`.
- `RAGPipeline.search()` returns the vector candidates and the final hits. **The refusal threshold still uses the best vector score**, so this change reorders chunks and does not change refusals. Recalibrating on the reranker's score is the sprint's last task.
- Config: `reranker_model` (empty = off), `rerank_candidates` (20), `rerank_max_length` (512). `run_eval.py`: `--reranker`, `--rerank-candidates`, `--rerank-max-length`; retrieval-only runs also record time per question.
- 5 tests with a fake cross-encoder, including a case where reranking moves the best vector hit down and the threshold still passes.

**Results on `dev` (retrieval only, 36 answerable questions, CPU)**

| | Exact search | v2-m3, 20 candidates × 512 tokens | v2-m3, 10 × 256 |
|---|---|---|---|
| Recall@5 | 35/36 | 35/36 | 35/36 |
| MRR@10 | 0.81 | 0.90 | 0.87 |
| Right page first | 25 | 30 | 28 |
| Reranking time per question (median) | ~0 | 9.5 s | 4.2 s |
| Refusal threshold decisions | – | unchanged | unchanged |

- Model: `BAAI/bge-reranker-v2-m3` (568M parameters, already cached). `BAAI/bge-reranker-base`, the plan's example, could not be measured: its 1.1 GB download stalled twice (at 470 MB and 268 MB).
- Every improvement moved the right page from rank 2–4 to rank 1 or 2. On `dev` reranking improves order, not recall. q048 moved from rank 4 to 1 (20 candidates) or 2 (10): the baseline LLM declined it with the answer at rank 4. q023 is still missed (not retrievable). Three questions slipped from rank 1 to 2.
- **Cost:** on this CPU-only machine, 4.2 s per question at best, against a latency target of a median of 4 s for the whole answer (Gemini alone: 5.6 s in the baseline). On a GPU it would be well under a second.
- **Decision:** kept in the code and off by default, with 10 × 256 as the suggested setting. Hybrid search (milliseconds) goes next; reranking is reconsidered when the changes are combined, against the `test` recall target.
- **Process note:** the first run waited about 1.5 hours on the stalled download with no time limit. Long runs now get a time limit and a progress check, and model runs use `HF_HUB_OFFLINE=1` when the model is cached.

### Change 1: exact search

**Built**
- `rag_qa.retrieve`: exact cosine search over every chunk that passes the class, subject and document filters, replacing Chroma's approximate HNSW lookup. Ties keep chunk-id order, so the same documents always give the same results.
- `VectorStore.snapshot()`: all chunks and normalised vectors, read from Chroma once and kept in memory until the next document is added or replaced. Chroma is still the store; only the search changed.
- `Config.exact_search` (default `True`). `False` restores the v1 search; `eval/check_parity.py` uses it, because it checks the refactor against the notebook.
- `eval/check_parity.py` also checks the package's exact search against its brute-force reference: same top 10 for all 91 questions.
- `eval/run_eval.py --retrieval-only`: retrieval and the score gate only, with no LLM calls and no quota. `--approximate` selects the v1 search.
- 8 new tests: exact search matches brute force, agrees with the approximate index on a small store, applies the filters in both modes, sees every added or replaced document, gives identical results after a rebuild, and keeps id order on ties. 84 tests pass.

**Results (all 91 questions, retrieval only: `retrieval_exact.json`, `retrieval_hnsw.json`)**

| Metric | dev | test | all |
|---|---|---|---|
| Retrieval recall@5 | 35/36 | 27/31 | 62/67 (0.93) |
| Retrieval recall@10 | 35/36 | 29/31 | 64/67 (0.96) |
| Retrieval MRR@10 | 0.81 | 0.80 | 0.80 |
| Answerable above the threshold | 35/36 | 30/31 | 65/67 (0.97) |
| Near misses blocked by the threshold | 5/5 | 3/5 | 8/10 |
| Unrelated blocked by the threshold | 4/5 | 5/5 | 9/10 |
| Wrong class blocked | 2/2 | 2/2 | 4/4 |

- Exact and approximate search gave the same top 10 for every question in this build, and the same retrieval rank and top 5 as `baseline_v1.json` for every question. So the baseline's retrieval numbers stand, and from now on they cannot change between rebuilds.
- q043 still ranks the right page first, but its score (0.611) is below the threshold (0.66), so it is refused before the LLM. It was a borderline case because of the threshold, not because of the index. Recalibrating the threshold is the last task of this sprint.
- **Correction to Sprint 1:** that entry lists q066 with q043 as "right page ranked first but below the threshold". In fact q066's answer, in the revision notes, is not in the top 10 at all (both runs); the Work, Energy and Power chapter fills it, with a top score of 0.656. q066 is a retrieval miss, for reranking and hybrid search to fix.
- Speed: 5.1 ms per question for exact search against 6.9 ms for the approximate index, plus 52 ms once to load 448 vectors.
- Parity check: still OK, and the package's exact search matches the brute-force reference on all 91 questions.

**Not yet measured:** answers with Gemini on `dev`. Retrieval is unchanged, so the LLM numbers are expected to match the baseline. They are measured with the next change, to save quota.

## Local-model fallback, brought forward from Sprint 7 (2026-12-17)

**Why now:** the Gemini free tier's daily quota ran out again on 2026-12-17, and every question failed with "service unavailable" although a local model was installed.

**Built**
- `FallbackProvider` in `rag_qa.generate`: answers with Gemini, and with the local model only when Gemini is unavailable after its retries.
  - A new error, `LLMUnavailableError`, is raised when retries run out (rate limit, quota, outage, network problem, invalid JSON). It is the only error that triggers the fallback.
  - A Gemini refusal is a real answer and is never sent to the local model. Permanent errors such as a bad request are not sent either.
  - After a failure Gemini is skipped for 5 minutes (`fallback_cooldown`), so a spent daily quota does not add the 40 s retry wait to every question.
  - If both fail, the response is the usual "service unavailable".
- Every call records the provider and model that made it. `RAGPipeline.answered_by` names the model behind the last answer, and a warning is logged on every switch. The response dict keeps the v1 structure, so parity with the notebook still holds; the API (Sprint 5) will put the model name in its metadata.
- Configuration: `RAG_QA_FALLBACK=ollama`, optionally `RAG_QA_FALLBACK_MODEL` (default `llama3.1:8b`). **Off by default**, because the local model's faithfulness (0.88 on `dev`) is below the 0.95 target.
- `eval/run_eval.py` always turns the fallback off, so a run measures one model (rule 7), and records `answered_by` for each question.
- `tests/test_fallback.py`: 11 tests. They check that a simulated 429 routes to the local model, that refusals and permanent errors do not, the cooldown, both models failing, the response structure, and the configuration.

**Checked with the real services**
- With the Gemini quota spent, three questions on the Fluids chapter, with the fallback on:
  - Gemini failed with 429 three times, the warning was logged, and llama3.1:8b answered with correct citations in 20.9 s, retries included.
  - The second question went straight to llama during the cooldown (6.3 s).
  - The unrelated question was refused by the score threshold with no model call.
- `eval/check_parity.py` still passes: all 448 chunks and vectors identical, all 91 responses match the v1 notebook. 76 offline tests and `ruff` pass.

**Left in Sprint 7:** model name in the API response metadata, monitoring the fallback rate, and the retry policy under free-tier limits.

## Sprint 2: Package, tests and CI (2026-12-16 to 2026-12-17; closed by the confirmation run above)

**Built**
- `src/rag_qa/`: the notebook's pipeline as a package. It has seven modules: `config`, `ingest`, `chunking`, `store`, `retrieve`, `generate` and `pipeline`. `RAGPipeline.ask_question()` returns the same response as the notebook.
- LLM provider interface in `rag_qa.generate`:
  - One interface, `complete_json(system, prompt, schema)`, with Gemini (the default) and Ollama (local) behind it.
  - Both use the same rules and JSON schema, and the same retry policy. Rate limits, busy services, network problems and invalid JSON are retried; other errors fail at once.
  - Every call's tokens and time are logged.
  - Configuration comes from `RAG_QA_PROVIDER`, `RAG_QA_MODEL` and `OLLAMA_HOST`.
- `pyproject.toml`, `Makefile`, `ruff` and `pytest`. *The `Makefile` was removed on 2026-12-18: it only repeated commands given in the README.*
- `tests/`: 65 offline tests that need no network, API key or embedding model. They cover:
  - readers and file problems (empty, damaged, scanned, unsupported, DOCX tables)
  - chunk size, overlap and page boundaries
  - duplicates, updates and rollback after a storage error
  - metadata filters
  - response structure and every refusal and error path, using a scripted LLM
  - retry rules for both providers
  - notebook checks (run order, errors, final tests) and a scan of committed files for API keys and local user paths. These replace `check_and_zip.py`.
- `.github/workflows/ci.yml`: lint and tests on Python 3.11 and 3.12, using CPU-only PyTorch.
- `eval/check_parity.py`: builds the notebook pipeline and the package side by side, with the same scripted fake LLM, so it runs offline and uses no quota. It compares the stored chunks and vectors, the threshold, the top-10 retrieval, prompts and responses for all 91 questions.
- `eval/run_eval.py` now runs the package:
  - `--provider` and `--model` choose the answering model; `--judge-provider` and `--judge-model` choose the judge.
  - Both are recorded in each result.
  - `--rejudge` grades stored answers with a second judge and reports agreement.

**Parity (refactor check)**
- Three runs. Each time all 448 chunks, every stored vector and every question vector were bit-identical, the threshold was the same (0.66), and every prompt and response matched.
- **Finding: Chroma's HNSW index is approximate.**
  - In two of the three runs, one build (the notebook once, the package once) returned a top 10 for q043 that differs from an exact brute-force search over the same vectors.
  - The other 90 questions matched exact search in every build.
  - So retrieval in v1 can vary slightly between index rebuilds, and q043, a borderline false refusal in the baseline, is the question affected.
  - Exact search is cheap at this size (448 chunks). Moved to Sprint 3, because it changes retrieval.

**Local models (`eval/results/local_models_dev.md`)**
- On the 48 `dev` questions, judged by Gemini:
  - llama3.1:8b had 12/12 correct refusals and an answer rate of 0.94, with faithfulness 0.88 and a median of 4.2 s.
  - qwen2.5:7b-instruct also had 12/12 refusals and 0.94 answered, with faithfulness 0.79.
  - Gemini (baseline) had faithfulness 0.97.
- Verdict:
  - llama3.1:8b is fit to be an emergency fallback (Sprint 7), but not the default model, because 0.88 is below the 0.95 target.
  - qwen2.5 is not recommended.
- Second judge on the 56 baseline answers:
  - llama3.1:8b agrees with the Gemini judge on 46/54 and with the manual check on 20/20.
  - qwen2.5 agrees with the manual check on only 12/20.
- From Sprint 3, llama3.1:8b is used as a second judge, and answers the two judges disagree on are checked by hand.

**Gemini quota (2026-12-17)**
- The full Gemini run through the package hit the free tier's daily quota at question 7: every call returned 429 RESOURCE_EXHAUSTED.
- The run was stopped and nothing was saved. It is repeated after the quota resets.
- The quota went on the Sprint 1 runs and on Gemini judging the two local-model runs.
- This is the failure the Sprint 7 fallback is meant to cover.
- Parity already shows the package reproduces the notebook exactly, with an offline fake LLM, so the Gemini run is a confirmation and not the proof.

**Deviation**
- The plan said the notebook would import the package. Instead the submitted notebook is left unchanged, so the assignment deliverable stays self-contained and `v1.0-submission` stays the version submitted.
- The parity check is the evidence that the two match.

**Commits on `sprint-2-package`**
- `8e2fee5`: package, provider interface, tests, CI and parity check. CI passed on Python 3.11 and 3.12.
- `200e7ec`: local-model evaluation and second-judge check.

**Next session: to close Sprint 2**
1. After the Gemini quota resets (midnight Pacific time), run:
   `python eval/run_eval.py --name package_gemini --min-interval 8`
2. Compare with `baseline_v1.json`:
   - Retrieval numbers should match. The exception is q043, which can vary with the approximate index.
   - LLM numbers should match within noise.
   - Add the result here.
3. Open the Sprint 2 pull request, and merge it once the owner approves.
4. Then Sprint 3. Exact search goes first.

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
- `RAG_QA_System_Melvin_Mathew.ipynb` (renamed `rag_qa_system.ipynb` on 2026-12-18, contents unchanged): ingestion (PDF, DOCX, TXT), sentence-aware chunking that never crosses a page, BGE-small embeddings, Chroma with metadata filters, Gemini 3.5 Flash-Lite with structured JSON output, `ask_question()`, explanations for every task.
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
