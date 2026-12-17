# Answer-page label recheck (2026-12-17)

**Why:** the evaluation marked answers as citing the wrong page when the cited page, often a chapter summary, did contain the answer. The original labels usually listed only the main page.

**Method**
- All 67 answerable questions were checked, not only the ones that scored badly.
- For each question, the closest passages from every page of that class's materials were read, with private-use font characters decoded. The system's citations were not shown in that list.
- **Rule:** a page counts only if its own text answers the question. Mentioning the topic, asking it as an exercise, or using the idea in a worked example does not count.
- Pages were only added. No existing label was removed, and no question, split or key phrase changed.

**Limits**
- The recheck came after the results were known, and the reviewer had already read the pages behind six flagged citations. It is not a blind check.
- Candidates came from the same embedding model the system uses, which could favour pages the system finds. Key-phrase matches were added to reduce this.
- No other person has reviewed the additions yet.

## Pages added: 39, in 30 questions

| Document | Additions (question: page) |
|---|---|
| Laws of Motion | q011: 16 · q020: 10 · q065: 19, 20 |
| Work, Energy and Power | q013: 3 · q020: 17 |
| Gravitation | q015: 8 · q021: 13 · q022: 13 · q023: 13 · q025: 8, 13 · q026: 8, 14 · q027: 14, 15 · q028: 14 |
| Mechanical Properties of Fluids | q031: 19 · q032: 6, 19 · q033: 5, 20 · q037: 19 · q042: 18 · q067: 9 |
| Thermal Properties of Matter | q044: 20 · q045: 20 · q047: 20 · q049: 21 · q050: 21 · q051: 21 · q053: 21 · q055: 21 |
| Science, Class 8 | q056: 3, 15 · q059: 15 · q061: 14, 15 |
| Revision notes | q003 |

## Borderline pages left out

| Question | Page | Why it was left out |
|---|---|---|
| q003 | Laws of Motion 5 | Says a greater rate of change needs a greater force, but does not state the law |
| q005 | Laws of Motion 9 | Defines impulse only in passing, inside a worked example |
| q012 | Revision notes | Says when work is done, not how it is defined |
| q013 | Work, Energy and Power 5 | Holds only the end of the definition |
| q017 | Laws of Motion 11 | Gives F = -kx but calls k the "force constant" |
| q022 | Gravitation 11 | Gives the law only for Earth satellites |
| q022 | Gravitation 15 | Gives T² = K R³ for planets without saying what the symbols mean |
| q033 | Fluids 6 | Uses the formula only in a worked example |
| q066 | Work, Energy and Power 4 | Gives the principle for a different situation |

**q022 decides a target.** If Gravitation 15 were accepted, recall@5 on `test` would be 30/31 (0.97) and would clearly meet its target. It was left out because the page does not explain the law.

Summary tables at the ends of the Class 11 chapters also state some answers, such as "Impulse = force × time". They are pictures in the PDFs, so their text is never extracted, and they were not counted.

## Cross-check

1. **Page images:** all 39 additions were compared with the PDF pages as printed, or with the notes text. None had to be removed.
2. **Second reviewer:** a local model (`llama3.1:8b`) judged each page by the same rule, without being told which group it was in.

| Group | Accepted by the model |
|---|---|
| Original labels | 64/89 (72%) |
| Added pages | 25/39 (64%) |
| Borderline pages left out | 1/8 |
| Other close pages, not labelled | 41/201 (20%) |

The added pages score close to the original labels and far above the rejected pages. The model is not reliable on single pages: it turned down pages while quoting the correct answer from them, and accepted pages that only mention the topic. Its disagreements were read again, and no label changed. Gravitation 15 was counted among the rejected pages in this run.

## Effect on the stored results

The same stored answers, scored with the old and the new labels. No model was run again.

| Metric on `test` | Baseline, old | Baseline, new | Package, old | Package, new | Target |
|---|---|---|---|---|---|
| Recall@5 | 27/31 (0.87) | 29/31 (0.94) | 27/31 (0.87) | 29/31 (0.94) | ≥ 0.94 (at most 2 misses) |
| MRR@10 | 0.80 | 0.83 | 0.80 | 0.83 | ≥ 0.85 |
| Citation accuracy | 20/25 (0.80) | 24/25 (0.96) | 24/28 (0.86) | 27/28 (0.96) | ≥ 0.92 |
| Citation precision | 0.76 | 0.92 | 0.79 | 0.89 | ≥ 0.85 |

- The baseline rises as much as the package, so this corrects the measurement. It is not an improvement in the system.
- The targets were set against the old labels, which makes them easier to reach with the new ones.
- Recall@5 is exactly 0.935: it meets "at most 2 misses" but is just under 0.94 before rounding.
- Answer rate, false refusals, faithfulness and correct refusals do not depend on page labels and are unchanged.
- The JSON files in `eval/results/` keep the labels and scores they were created with.
