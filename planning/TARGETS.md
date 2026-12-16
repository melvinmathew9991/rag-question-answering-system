# Targets

> **Status: SIGNED OFF by the owner on 2026-12-16 and LOCKED.** Later sprints report against these targets and may not change them. Any change is recorded under "Deviations" with a reason.

Baseline: `eval/results/baseline_v1.json` (v1 notebook as submitted, Gemini 3.5 Flash-Lite, all 7 documents indexed, 448 chunks, threshold 0.66), run on 2026-12-16. Final scores are measured on the **`test`** split with Gemini; `dev` is for tuning.

## Quality targets

| Metric | Baseline `test` | Baseline all | Target (`test`) | Main lever |
|---|---|---|---|---|
| Retrieval recall@5 | 27/31 (0.87) | 62/67 (0.93) | **≥ 0.94** (at most 2 misses) | Sprint 3 reranking and hybrid search; Sprint 4 text decoding |
| Retrieval MRR@10 | 0.80 | 0.80 | **≥ 0.85** | Sprint 3 |
| Answer rate, excluding service errors | 25/27 (0.93) | 56/61 (0.92) | **≥ 0.95** | Sprints 3–4 |
| False refusals (answerable, refused) | 2 | 5 | **≤ 1** | Sprints 3–4, threshold recalibration |
| Citation accuracy (a labelled page cited) | 20/25 (0.80) | 51/56 (0.91) | **≥ 0.92** | Sprint 3 |
| Citation precision | 0.76 | 0.82 | **≥ 0.85** | Sprint 3 |
| Faithfulness (LLM judge) | 22/24 (0.92) | 51/54 (0.94) | **≥ 0.95**, confirmed by a manual check of 20 answers | Sprint 3 (cleaner context); Sprint 2 independent judge |

## Guardrails: must not get worse

| Metric | Baseline | Rule |
|---|---|---|
| Correct refusals (near-miss, unrelated, wrong class) | 24/24 (1.00) | **Stays 24/24.** No gain in answer rate may cost a refusal. Any new failure is investigated before merging |
| Mean prompt tokens per question | 912 | **≤ 1,400** (allows neighbouring chunks, limits cost) |

## Reliability targets

| Metric | Baseline | Target | Main lever |
|---|---|---|---|
| Service errors (LLM unavailable after retries) | 6/91 (6.6%); 7/91 in the first run | **≤ 1%** | Sprint 7 retry policy and local-model fallback |
| Latency, answers with one clean LLM call | median 5.6 s, p90 12.0 s | **median ≤ 4 s, p90 ≤ 8 s** | Sprint 7 caching and streaming |

## Specific cases that must pass by the end

| Case | Baseline | Sprint |
|---|---|---|
| Gravitation questions whose answer pages are stored in a private-use font encoding (q022 Kepler's law of periods, q023 universal law of gravitation) | Not retrieved; q022 cites the wrong page, q023 is refused | 4 |
| Answer just outside the top five (q013 kinetic energy, q059 atmospheric pressure: rank 7) | Answered, but citing the wrong pages | 3 |
| Below the score threshold although answerable (q043 detergents 0.61, q066 notes question 0.66) | Refused before the LLM is called | 3 |

## How results are reported

- Every sprint reruns `python eval/run_eval.py` on `dev` while working and on `test` once at the end, with Gemini, and adds a row to the results table in `docs/SPRINT_LOG.md`.
- Service errors are reported separately and excluded from answer quality, because they measure the API's free tier, not the pipeline.
- With about 31 answerable `test` questions, one question moves a rate by about 3 points. A target counts as met only if it is met on `test`; `dev` results are indicative.

## Deviations

None. No target has changed.

## Measurement notes (Sprint 2)

These don't change any target or how it is scored. They explain how numbers should be read from now on.
- **Approximate index.** Chroma's HNSW index can return a slightly different top 10 after a rebuild. In the parity runs this affected at most one question (q043). Sprint 3 switches to exact search; until then, a one-question change on q043 is noise.
- **Second judge.** From Sprint 3, faithfulness is also reported with `llama3.1:8b` as an independent judge. It agreed with the manual check on 20/20 answers. The target is still scored with the Gemini judge, as in the baseline.
- **Quota.** The free tier's daily Gemini quota can run out during a full run with a judge. Results are only recorded from runs without quota errors.
