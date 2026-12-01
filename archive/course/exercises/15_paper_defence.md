# Exercise sheet 15 — Paper clinic, peer review and defence

[Course home](../../README.md) · [Lecture notes](../lectures/15_paper_defence.md) · [Notebook](../tutorials/15_paper_defence.ipynb)

Budget: 45–60 minutes. This sheet is worth 10 points and is the last sheet of portfolio 3. Submit your working, your changed notebook, the numbers you measured and the review asked for in part 3. The revised paper, the response to your review and the package are handed in separately tonight.

## 1. Derive (2 points)

Eight items have gold labels 1 1 1 0 0 0 0 0. System A predicts 1 1 0 0 0 0 0 1. System B predicts 1 1 1 1 1 0 0 0.

a. Compute accuracy and macro-F1 for each system. Show TP, FP and FN for each class. One bootstrap draw picks items 1 1 2 4 5 6 7 7: compute macro-F1 for A and for B on that draw, and the difference B − A, and compare it with the difference on the full set.
b. A third system answers 8 of the 12 questions in a separate set and gets 6 right. Compute its coverage, its selective accuracy, and its overall accuracy with abstentions counted as wrong.

## 2. Implement (4 points)

Task 12 ranks macro-F1 computed per language and then averaged. In notebook 15, give every item a language with `lang = np.random.default_rng(14).integers(0, 4, n_items)`.

Write `macro_f1_by_language(y_true, y_pred, lang)`, which returns the mean over languages of that language's macro-F1. Then write a stratified paired bootstrap that resamples items within each language, so that every resample keeps each language's item count. Use 1,000 resamples and `np.random.default_rng(0)`.

Report the per-language macro-F1 of both systems, the two averaged scores, and the 95% interval for B − A. Add an assertion that with one language `macro_f1_by_language` equals `macro_f1`.

## 3. Investigate (4 points)

a. Write up the peer review you began in class: 300–500 words with the five parts (a supported claim, a claim that needs evidence, a reproducibility gap, a results or error-analysis issue, three revisions in order). Quote the draft and name the table row or log entry for every number you cite. Send it to the authors and the instructor.
b. For your own paper, compute your task's metric for the baseline and your main system on the same development items, with a paired bootstrap interval for the difference from 1,000 resamples. Say what unit you resampled and why.
c. Write the three hardest questions an examiner could ask about your main result, and your answer to each in two or three sentences. One answer must name a result that would change your conclusion.

If your team has no saved predictions for two systems, say so, do part b on the notebook's synthetic data, and add the command you will run to save predictions. The mark for part 3 is then capped at 3.

## Submission checklist

- Seed, NumPy version and every changed setting are recorded.
- Each number in your write-up appears in a notebook output or in `experiment_log.md`.
- You say which results are measured and which are your explanation.
- Collaboration and any AI assistance are disclosed. You can explain every line you submit.
