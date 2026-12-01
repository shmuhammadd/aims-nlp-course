# Exercise sheet 14 — Video, omni models and generative media

[Course home](../../README.md) · [Lecture notes](../lectures/14_video_omni.md) · [Notebook](../tutorials/14_video_omni.ipynb)

Budget: 45–60 minutes. This sheet is worth 10 points. Submit your working, your changed notebook, the numbers you measured and 150–250 words on what they show. Your paper draft comes first tonight; keep this sheet to its budget.

## 1. Derive (2 points)

a. A 30-second clip is sampled at 1, 2 and 4 frames a second, with 196 tokens per frame. Compute the visual tokens for each rate, then for each with 2 × 2 pooling. Name two costs the count leaves out.

b. The true interval of an event is (10, 12) seconds. Compute the interval IoU of the predictions (11, 13), (8, 16) and (0, 60).

## 2. Implement (4 points)

In notebook 14, use your `detection_rate` and `event_lengths_rate`.

- Tabulate the share of offsets that catch an event of 1, 2, 4 and 8 frames when reading every 2nd, 4th and 8th frame.
- Change the start frame of the event from 7 to 0 and to 22. Does the table change? Explain why or why not.
- Add an assertion that an event of length n, read every k-th frame with n ≤ k, is caught at exactly n of k offsets.

## 3. Investigate (4 points)

Read the Qwen3.5-Omni technical report. Write a claim-evidence table with three rows: one claim about the architecture, one reported result, and one limitation the authors state or that you see. For each row give the section or table, what the evidence shows, and what would make you doubt it. Mark which claims an independent group has checked, if any. Then write two lines on whether a model like it could serve your team's task, and what comparison you would need before saying so.

## Submission checklist

- Seed, NumPy version and every changed setting are recorded.
- Each number in your write-up appears in a notebook output.
- You say which results are measured and which are your explanation.
- Collaboration and any AI assistance are disclosed. You can explain every line you submit.
