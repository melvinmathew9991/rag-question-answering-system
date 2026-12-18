# Evaluation

A labelled question set and a script that scores the question answering pipeline on it. Every change from Sprint 2 onwards is compared against the v1 baseline stored here.

## Run it

From the project root, with the virtual environment active and `.env` in place:

```
python eval/validate_labels.py                       # check the labels first
python eval/check_parity.py                          # package matches the v1 notebook (offline)
python eval/run_eval.py --name package_gemini        # full run with Gemini, about 20 minutes
python eval/run_eval.py --name quick --split dev --limit 10 --no-judge   # quick check
python eval/run_eval.py --name dev_llama31_8b --split dev --provider ollama --model llama3.1:8b
python eval/run_eval.py --name rejudge_baseline_llama31_8b --rejudge eval/results/baseline_v1.json \
    --judge-provider ollama --judge-model llama3.1:8b   # second, independent judge
python eval/run_eval.py --name retrieval_exact --retrieval-only   # no LLM calls, no quota
```

`run_eval.py` uses the `rag_qa` package. `check_parity.py` shows that the package gives the same stored chunks, retrieval results, prompts and responses as the submitted notebook, so results are comparable with the v1 baseline. (The Sprint 1 baseline itself was produced by loading the notebook's code cells; that version of the script is in commit `8083728`.) The script indexes all seven data files, including the chapter the notebook holds back for its upload demo.

One answering model and one judge model per run: `--provider`/`--model` choose the answering model and `--judge-provider`/`--judge-model` the judge (default Gemini), and both are recorded in the results. Gemini calls are spaced out (`--min-interval`, default 4.5 s for Gemini and 0 for Ollama) to stay inside the free tier; that waiting time is excluded from latency. `--rejudge` judges the answers in an earlier results file again with a different judge and reports how often the two judges agree. On a run made with `--no-judge` it is simply the judging step, done later: the free-tier quota does not cover answering and judging a full split on one day, so since Sprint 3 the two are run separately.

Retrieval uses exact search by default since Sprint 3; `--approximate` switches back to Chroma's approximate index (v1). `--retrieval-only` makes no LLM calls: it records the top 10 and the score gate for every question, and reports recall, MRR, the share of answerable questions that pass the threshold and the share of the others it blocks. The fallback model is always off in evaluation runs. `--reranker MODEL` reranks the vector candidates with a cross-encoder (`--rerank-candidates`, `--rerank-max-length`), `--hybrid` merges BM25 keyword ranking with the vector ranking (`--hybrid-pool`, `--rrf-k`), and `--neighbours N` gives the top N hits their neighbouring chunks (`--neighbour-chars`). `--score-threshold T` overrides the refusal threshold (0.60 since Sprint 3; 0.66 in v1). `--section-penalty P` ranks chunks in the demoted end-of-chapter sections as if their cosine score were P lower (`--demote`, default `exercises`). All four are off by default, and the threshold always uses the best vector score. The faithfulness judge sees exactly the context the answering model saw.

Results go to `eval/results/<name>.json` (settings, git commit, summary per split, results per document and every question) and `<name>_review.csv` (20 answers for a manual faithfulness check).

| Result | What it is |
|---|---|
| `baseline_v1.json`, `baseline_v1_review.csv` | Sprint 1 baseline (v1 notebook, Gemini), with the manual check filled in |
| `baseline_v1_attempt1_ratelimited.json` | First baseline attempt, kept as evidence of rate-limit errors |
| `dev_llama31_8b.json`, `dev_qwen25_7b_instruct.json` | Sprint 2: local models answering `dev`, judged by Gemini |
| `rejudge_baseline_*.json` | Sprint 2: baseline answers judged again by a local model |
| `local_models_dev.md` | Sprint 2 write-up and verdict on local models |
| `retrieval_exact.json`, `retrieval_hnsw.json` | Sprint 3: retrieval only, exact search and v1's approximate index |
| `package_gemini.json`, `package_gemini_review.csv` | Sprint 2 confirmation: all 91 questions through the package with Gemini |
| `dev_neighbours_*.json`, `dev_gemini_neighbours_2.json` | Sprint 3: neighbouring chunks, `dev` retrieval-only (0, 2, 5 hits) and with Gemini (2 hits) |
| `dev_hybrid.json` | Sprint 3: `dev` retrieval with hybrid search (BM25 + vector) |
| `dev_rerank_v2-m3*.json` | Sprint 3: `dev` retrieval with `bge-reranker-v2-m3` (20 × 512 and 10 × 256) |
| `dev_sections_*.json` | Sprint 3: `dev` retrieval with no section penalty, exercises at 0.05 and 1.0, and all end matter at 0.05 |
| `dev_gemini_sections_0.05.json` | Sprint 3: `dev` with Gemini, exercise penalty 0.05 |
| `rejudge_package_gemini_*`, `rejudge_dev_gemini_*` | Sprint 3: Gemini answers judged again by `llama3.1:8b` |
| `second_judge_sprint3.md` | Sprint 3: both judges compared, with every disagreement checked by hand |
| `dev_decoded.json` | Sprint 3: `dev` retrieval with private-use font characters decoded |
| `dev_gemini_threshold_0.60.json`, `judge_dev_gemini_threshold_0.60.json` | Sprint 3: `dev` with Gemini at threshold 0.60, answered and later judged |
| `test_sprint3.json`, `judge_test_sprint3.json` | Sprint 3: the one `test` run with the final settings, answered and later judged |

## The question set: `questions.jsonl`

One JSON object per line:

| Field | Meaning |
|---|---|
| `id` | `q001`… |
| `split` | `dev` (may be used for tuning) or `test` (scored once per sprint, never tuned on) |
| `type` | `answerable`, `near_miss` (physics not in the materials), `unrelated`, `wrong_class` (answerable for Class 11 but asked under Class 8 science) |
| `class_id`, `subject` | The filter passed to `ask_question()` |
| `question` | The student question |
| `expected` | Answerable only: list of `{document, pages}`; `pages` is `null` for a DOCX. An entry may carry its own `key_phrase` when that source words the answer differently |
| `key_phrase` | Text that must appear on a labelled page; `validate_labels.py` checks this |

| Type | dev | test | Total |
|---|---|---|---|
| answerable | 36 | 31 | 67 |
| near_miss | 5 | 5 | 10 |
| unrelated | 5 | 5 | 10 |
| wrong_class | 2 | 2 | 4 |
| **Total** | **48** | **43** | **91** |

The split alternates within each group of type and document, so both halves cover every document. No question repeats one the v1 notebook used to choose its chunk size or score threshold. Labelled pages were found by reading the decoded PDF text, so a page counts as an answer location even if an extractor fails to read it.

**Labels rechecked on 2026-12-17:** 39 answer pages were added (`label_recheck.md`). The files in `results/` were scored with the original labels, so their retrieval and citation scores cannot be compared directly with new runs.

## Metrics

| Metric | Definition |
|---|---|
| `retrieval_recall_at_5` / `_at_10` | Share of answerable questions with a labelled page among the top 5 / 10 retrieved chunks (same class and subject filter as the pipeline) |
| `retrieval_mrr_at_10` | Mean of 1 / rank of the first labelled page in the top 10 (0 if absent) |
| `answer_rate` | Share of answerable questions with status `success` |
| `false_refusal_rate` | Share of answerable questions with status `out_of_scope` |
| `error_rate` | Share of all questions with status `error` (LLM failure or invalid input) |
| `citation_accuracy` | Of answered questions, share where at least one cited source is a labelled page |
| `citation_precision` | Of answered questions, mean share of cited sources that are labelled pages. A lower bound: an unlabelled page may also support the answer |
| `faithfulness` | Of answered questions, share where an LLM judge finds every claim supported by the retrieved context |
| `correct_refusal_*` | Share of near-miss, unrelated, wrong-class (and all three) questions answered `out_of_scope` |
| `latency_median_s`, `latency_p90_s` | Time inside `ask_question()`, excluding free-tier spacing; includes the pipeline's own retries |
| `mean_prompt_tokens`, `mean_output_tokens` | Gemini tokens per question for answering (judge calls excluded) |
| `llm_call_rate` | Share of questions that reached the LLM (the rest were refused by the score threshold) |
| `answerable_passing_threshold` | Retrieval-only runs: share of answerable questions whose best vector score passes the threshold |
| `blocked_by_threshold_*` | Retrieval-only runs: share of near-miss, unrelated and wrong-class questions the threshold refuses before any LLM call |
| `context_recall` | Retrieval-only runs: share of answerable questions with a labelled page anywhere in the context the LLM would see (top hits plus any neighbours) |
| `mean_context_chars`, `retrieval_median_s` | Retrieval-only runs: size of that context, and time to retrieve it |

## Known limits of this evaluation

- 91 questions: a difference of one or two questions in a small group (e.g. 4 wrong-class questions) is not meaningful.
- The faithfulness judge is Gemini, the same model that writes the answers, so it may be lenient with its own style. The review CSV is for a manual check of 20 answers. Since Sprint 2, `--rejudge` adds `llama3.1:8b` as an independent second judge, which agreed with the manual check on 20/20 answers.
- Up to Sprint 2, retrieval used Chroma's approximate index, whose top 10 could differ slightly after a rebuild (at most one question, q043). Since Sprint 3, exact search is the default and gave the same retrieval as the baseline for all 91 questions, so earlier results stay comparable.
- A full run with a judge makes about 150 Gemini calls. On the free tier, two or three full runs can use up the daily quota.
- Page-level labels: retrieving the right page does not guarantee the chunk contains the exact sentence.
