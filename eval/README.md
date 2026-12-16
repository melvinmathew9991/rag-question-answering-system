# Evaluation

A labelled question set and a script that scores the question answering pipeline on it. Every change from Sprint 2 onwards is compared against the v1 baseline stored here.

## Run it

From the project root, with the virtual environment active and `.env` in place:

```
python eval/validate_labels.py                       # check the labels first
python eval/run_eval.py --name baseline_v1           # full run, about 15-20 minutes
python eval/run_eval.py --name quick --split dev --limit 10 --no-judge   # quick check
```

`run_eval.py` loads the pipeline from the notebook's own code cells (imports up to `ask_question()`), so it measures the system exactly as submitted. It indexes all seven data files, including the chapter the notebook holds back for its upload demo. Gemini calls are spaced out (`--min-interval`, default 4.5 s) to stay inside the free tier; that waiting time is excluded from latency.

Results go to `eval/results/<name>.json` (settings, git commit, summary per split, results per document and every question) and `<name>_review.csv` (20 answers for a manual faithfulness check).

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

## Known limits of this evaluation

- 91 questions: a difference of one or two questions in a small group (e.g. 4 wrong-class questions) is not meaningful.
- The faithfulness judge is the same model that writes the answers, so it may be lenient with its own style. The review CSV is for a manual check of 20 answers.
- Page-level labels: retrieving the right page does not guarantee the chunk contains the exact sentence.
