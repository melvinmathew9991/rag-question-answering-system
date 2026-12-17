# Local models on `dev` (Sprint 2)

**Question:** is a local model good enough to answer when Gemini is unavailable, and can one serve as a second, independent judge?

**Setup:**
- The `rag_qa` package, which matches the v1 notebook (see `eval/check_parity.py`).
- The same index, prompt, JSON schema and refusal threshold for every model.
- Local models run through Ollama on an RTX 4060 laptop GPU (8 GB), at temperature 0.
- One answering model per run. Every run's answers were judged by Gemini (`gemini-3.5-flash-lite`).
- The Gemini column is the Sprint 1 baseline, restricted to the same 48 `dev` questions.

**Files:**
- `dev_llama31_8b.json`
- `dev_qwen25_7b_instruct.json`
- `rejudge_baseline_llama31_8b.json`
- `rejudge_baseline_qwen25_7b_instruct.json`

## 1. As the answering model

| `dev` (48 questions: 36 answerable, 12 to refuse) | Gemini (baseline) | llama3.1:8b | qwen2.5:7b-instruct |
|---|---|---|---|
| Correct refusals | 12/12 | **12/12** | **12/12** |
| Answer rate (answerable) | 0.86 | 0.94 | 0.94 |
| False refusals | 3 | 2 | 2 |
| Service errors | 2 (rate limits) | 0 | 0 |
| Citation accuracy | 1.00 | 0.97 | 0.97 |
| Citation precision | 0.86 | 0.79 | 0.74 |
| **Faithfulness (Gemini judge)** | **0.97** (29/30) | 0.88 (30/34) | 0.79 (27/34) |
| Median / p90 latency | 12.4 s / 31.8 s * | 4.2 s / 4.7 s | 4.3 s / 4.6 s |
| Mean prompt tokens | 958 | 1,009 | 1,029 |

\* Gemini latency on the free tier includes retries after rate limits.

**How the models failed:**
- Both local models refused the full refusal set correctly, including the prompt-injection question and the wrong-class questions.
- Their weak point is **faithfulness**: they add a sentence of general knowledge that the page does not contain.
  - llama3.1:8b: "filling the gaps between surfaces" (q009).
  - qwen2.5: "lubricants create a thin layer that separates moving parts" (q009), "creating an area of low pressure" (q054).
- No answer from either model contradicted the book.

## 2. As a second judge

The 56 answers in the Sprint 1 baseline (`baseline_v1.json`) were judged again by each local model. That run's judge was Gemini, the same model that wrote the answers.

| Second judge | Agreement with Gemini judge (54 scored by both) | Agreement with the manual check (20 answers) | Baseline faithfulness it reports |
|---|---|---|---|
| **llama3.1:8b** | **0.85** (46/54) | **20/20** | 0.88 |
| qwen2.5:7b-instruct | 0.72 (39/54) | 12/20 | 0.73 |

- **llama3.1:8b agrees with the manual check on every answer**, including q029, the one unsupported answer.
- It is stricter than Gemini. They disagree on 8 answers: q022, q032, q034, q052, q056, q058, q059 and q065. These go on the shortlist for the manual check in Sprint 8.
- **qwen2.5 is not reliable as a judge.** It marked near-verbatim sentences as unsupported, for example the Cavendish 1798 sentence (q024).

## Verdict

1. **Fallback: llama3.1:8b is good enough as an emergency fallback, but not as the default.**
   - It never answered a question it should refuse.
   - It had no service errors and is about 3 times faster.
   - But its faithfulness (0.88) is below the locked target (≥ 0.95).
   - So it should answer only when Gemini fails, with the response marked as coming from the backup model. That is Sprint 7's design; Sprint 7 also gates it on the refusal rate.
2. **qwen2.5:7b-instruct is not recommended** for either role.
3. **Judging: from Sprint 3 on, use llama3.1:8b as a second judge alongside Gemini.**
   - Report both faithfulness numbers.
   - Check by hand every answer the two judges disagree on.
   - Answers are then no longer graded only by the model that wrote them.

**Limits:**
- Only 36 answerable `dev` questions, so one question changes a rate by about 3 points.
- The judge in part 1 is Gemini, which may favour answers written in its own style.
- Local latency was measured on one laptop GPU, with the model already loaded. The first call after loading took about 80 s.
