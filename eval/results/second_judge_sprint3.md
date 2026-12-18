# Second judge for Sprint 3 (2026-12-18)

Gemini 3.5 Flash-Lite answers, judged for faithfulness by Gemini (the first judge) and again by `llama3.1:8b` through Ollama (`--rejudge`). Every answer the two judges disagree on was checked by hand against the exact context the answering model saw, rebuilt with the same settings.

| Answers (results file) | Answers | Agreement | Gemini | llama3.1:8b | After the hand check |
|---|---|---|---|---|---|
| Current default system, all 91 questions (`package_gemini`) | 61 | 0.902 | 0.984 | 0.918 | 61/61 (1.00) |
| `dev`, neighbouring chunks 2 (`dev_gemini_neighbours_2`) | 33 | 0.818 | 0.909 | 0.909 | 31/33 (0.94) |
| `dev`, exercise penalty 0.05 (`dev_gemini_sections_0.05`) | 33 | 0.879 | 1.000 | 0.879 | 33/33 (1.00) |

Files: `rejudge_package_gemini_llama31_8b.json`, `rejudge_dev_gemini_neighbours_2_llama31_8b.json`, `rejudge_dev_gemini_sections_0.05_llama31_8b.json`.

## The 16 disagreements

| Run | Question | Gemini | llama | By hand | Reason |
|---|---|---|---|---|---|
| package | q022 Kepler's law of periods | supported | not | **supported** | T² = k(R_E + h)³ for satellites (p. 11) and T² = K_S R³ for planets (p. 15) are both in the context |
| package | q029 weightless astronaut | supported | not | **supported** | The revision notes say it in nearly the same words |
| package | q034 mercury barometer | not | supported | **supported** | Inverted tube in a trough, P_a = ρgh and the 76 cm column are in the context; "pushes down on the bowl" is a fair paraphrase of the balance |
| package | q052 pressure cooker | supported | not | **supported** | "boiling point is increased inside a pressure cooker by increasing the pressure. Hence cooking is faster" (Thermal p. 11) |
| package | q056 pressure, force and area | supported | not | **supported** | "pressure, which is the force per unit area" (Class 8 p. 2) |
| package | q065 action and reaction | supported | not | **supported** | Includes "cancel only for both bodies together", which Laws of Motion p. 8 states |
| neighbours | q021 Kepler's law of areas | not | supported | **not supported** | Adds "this law shows how planets travel in their elliptical orbits", which the law of areas does not say |
| neighbours | q029 weightless astronaut | not | supported | **not supported** | Adds "no normal contact force from the floor", which is not in the context |
| neighbours | q052, q056, q065 | supported | not | **supported** | As above |
| neighbours | q067 viscosity | not | supported | **supported** | "Internal friction between layers" (notes); "how thick a fluid is" matches "thick liquids are more viscous" (Fluids p. 12) |
| sections | q021 Kepler's law of areas | supported | not | **supported** | Law and "slower when farther" are on Gravitation p. 2 |
| sections | q052, q056, q065 | supported | not | **supported** | As above |

**Gemini was right in 14 of 16 disagreements, llama3.1:8b in 2.** llama's objections are mostly to plain paraphrase: it marked "force acting per unit area" and "food cooks faster" as unsupported although the pages say them. Gemini's two misses were strict calls on paraphrase (q034, q067).

## Verdict

- Gemini stays the faithfulness metric. Its scores are slightly low, not high: after the hand check, faithfulness was 0.94–1.00 against Gemini's 0.91–1.00.
- llama3.1:8b is too strict to use as a metric by itself, but it is a useful filter: the answers it flags are the ones worth reading by hand.
- Same conclusion as the Sprint 1 manual check (19/20 supported, judge agreed on 19/19).
