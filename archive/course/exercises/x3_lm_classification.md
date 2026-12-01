# Exercise sheet 2 — Language models, tokens, text classification and word vectors

[Course home](../../README.md) · [Lecture notes](../lectures/x3_lm_classification.md) · [Notebook](../tutorials/x3_lm_classification.ipynb)

Budget: 45–60 minutes. This sheet is worth 10 points. Submit your working, your changed notebook, the numbers you measured and 150–250 words on what they show.

## 1. Derive (2 points)

a. A bigram model is trained on this corpus, each sentence padded with `<s>` and `</s>`:

```
<s> I like tea </s>
<s> I like coffee </s>
<s> you like tea </s>
```

Write the maximum-likelihood probability of "you like coffee" from its four factors. The vocabulary has $V=7$ symbols. Recompute it with add-one smoothing, and give the perplexity of the sentence under each model over its four predictions.

b. A classifier is run on 200 news paragraphs, 40 of which carry the frame "economic". It labels 50 paragraphs "economic", and 30 of those are right. Write the confusion matrix and compute accuracy, precision, recall and F1. A second classifier labels every paragraph "economic": compute the same four numbers and say which of them you would put in a paper, and why.

## 2. Implement (4 points)

In notebook 2, use your `bpe_merge_step` and `precision_recall_f1`.

- Write six short sentences in a language you read well, other than English. Keep four for training and two held out. NFC-normalise them first. Learn 0, 5, 10 and 20 merges on your four training sentences with the notebook's `learn_bpe`, and report tokens per letter on your two held-out sentences and on the notebook's held-out English sentence, in one table.
- Write ten short labelled sentences in the same language, five positive and five negative. Add them to the eight training rows and train logistic regression on the eighteen rows. Report the four largest and four smallest weights.
- Score the notebook's development set once with bag-of-words features and once with TF-IDF features. Report accuracy and the per-class precision, recall and F1 from your function in one table.

State who wrote the sentences and in which language.

## 3. Investigate (4 points)

Use your team's shared task data.

- Open the training file, or for Task 7 the development sentences for three of your languages. Report the number of rows per language, and per label where the task has labels.
- Compute the majority-label baseline, scored with the task's metric (macro-F1, micro-F1, weighted F1, BERTScore or the task's own). For Task 6, answer every question with the most frequent training answer. For Task 7, report mean characters and UTF-8 bytes per sentence for each language instead.
- Train bag-of-words logistic regression on the training file and score it on the development file with the same metric, using the notebook code or `scikit-learn`; say which. Task 7 teams skip this step.
- Name the unit that must stay in one split (painting, image, article). Count how many of those units appear in both the training and the development files.

Report the results in one table beside the organisers' published baseline, and say what each means for your experiment plan. If the data is not yet released for your task, do this on its trial or sample data and say so.

## Submission checklist

- Seed, NumPy version and every changed setting are recorded.
- Each number in your write-up appears in a notebook output.
- You say which results are measured and which are your explanation.
- Collaboration and any AI assistance are disclosed. You can explain every line you submit.
