# Assignment 2 — Week 2 portfolio

[Course home](../../README.md) · [Syllabus](../SYLLABUS.md) · Due at the end of day 10 · 50 points · 15% of the course

## What to submit

| Part | Points | Source |
| --- | ---: | --- |
| Sheet 6: alignment | 10 | [exercises/06_alignment.md](../exercises/06_alignment.md) |
| Sheet 7: multilingual modelling and data building | 10 | [exercises/07_multilingual.md](../exercises/07_multilingual.md) |
| Sheet 8: CLIP and SigLIP | 10 | [exercises/08_contrastive.md](../exercises/08_contrastive.md) |
| Sheet 9: vision-language models I | 10 | [exercises/09_vlm.md](../exercises/09_vlm.md) |
| Sheet 10: vision-language models II | 10 | [exercises/10_vlm_applications.md](../exercises/10_vlm_applications.md) |

Each sheet comes with its notebook, with both "Your turn" tests passing.

## Capstone milestone: one improvement

Marked under the capstone rubric (system, 20 points; evaluation and analysis, 25 points).

1. **Day 8.** Make the one change you named in week 1. Compare it with the baseline on the same development items, with the official metric. Read ten errors of the new system.
2. **Day 10.** Hand in the comparison as a half-page note: the two scores on the same items, the ten errors sorted into kinds, and the two ablations you plan to run. Draft the task, data, system and setup sections of the paper.

The experiment plan is frozen on day 12, after the evaluation session teaches paired tests and intervals. The plan is one page:

- the research question in one sentence;
- the systems you will compare, in a table: baseline, main system, two ablations, and for Task 7 a random-direction control;
- the data split each number will come from;
- the metric, the scorer version and how you will report uncertainty;
- what result would count against your idea;
- your compute budget in GPU-hours and what you will drop if it runs out.

After day 12 you may run what the plan lists; you may not add comparisons because a result disappointed you.

| Task | Changes that fit a two-week budget |
| --- | --- |
| 12 ArtEmotion-28 | A better fusion than concatenation; per-language heads; a multilingual image-text encoder in place of ViT plus XLM-R. Check the image is used with the decoy test. |
| 6 MMCultureQA | Retrieval of cultural facts before answering; answer-length control for BERTScore; for the spoken track, a cascade against an end-to-end model. |
| 7 CLaS | Clamping in place of adding; a layer sweep; norm-scaled strength; language-specific neurons. |
| 9 Framing | A multilingual encoder trained on all four languages; threshold tuning per label; using text frames to predict image frames. |
| AfriGuard | A refusal preference set in two of your languages against SFT alone; over-refusal checks on benign prompts. |

A change that does not help still earns full marks if the comparison is fair and the error analysis says something.
