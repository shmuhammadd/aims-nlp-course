# Lecture 02 — instructor guide

Keep this file private if the cohort can see the repository. Change the numbers in quiz questions 3 to 5 and exercise 1 before reusing them for marks.

## Teaching the session

- Minutes 0–20: the reading quiz on Adebara and Abdul-Mageed (2022) and Alabi et al. (2025), in [course/slides/Quiz/](../slides/Quiz/reading_quiz_africanlp.md), with its key beside it. Collect the sheets before the slides. There is no quiz on day 1 content.
- The class has no NLP background, so Part 1 starts from "what is a language model". Do not skip it for students who did the DeepMind path: they trained a model without ever counting one, and the counting view is what makes perplexity and smoothing concrete.
- The deck has 62 slides for 45 minutes and covers five parts. Board work: the three-sentence bigram example (slides 12–14), the smoothed sentence (17), the BPE pairs and merges (28–29), the three-token example (34), the one gradient step (50) and the spam confusion matrix (53–55). The three check slides (20, 36, 57) take one minute each; answers are in the speaker notes. Everything else is read at reading pace. If Part 5 is squeezed, show its slides while notebook cells run.
- Do the three-sentence bigram example on the board before its slide. Write the padded corpus, give two minutes for $c(\text{the})$ and $c(\text{the},\text{class})$, ask for $p(\text{class}\mid\text{the})$, multiply out "the class starts today" to $1/3$, then try "the lab ends soon" and let the class find the zero.
- Say the die sentence twice: perplexity $V$ means the model is as unsure as a fair $V$-sided die.
- Do the BPE example on the board before showing the table. Tie it back: BPE found *na* the way the bigram model found "the class", by counting.
- Open Part 4 with the 95% spam filter and hold the answer until the confusion matrix. Students who say "yes" at the start and "no" after it have learned the part.
- Derive the logistic-regression gradient on the board, three lines; the point is that day 4's next-token gradient has the same shape.
- Common confusion: add-one smoothing is taken as harmless. Show that it drops the seen sentence from $1/3$ to $0.0011$.
- Common confusion: a higher token count is read as "the model is worse at this language". It is a cost. Accuracy is a separate measurement.
- Common confusion: perplexities from different tokenisers are compared. Use the 6.31 against 3,994 result to stop it.
- Common confusion: F1 is read as an average of precision and recall. Use precision 1.0, recall 0.01: arithmetic mean 0.5, F1 0.02.
- Common confusion: a development accuracy of 1.0 on four rows is read as a good classifier. Ask how many rows it was tested on.
- Remind teams at the start and the end: team addendum on the task card by day 3, reproduced baseline by day 5.

## Practical questions

**1.** On this sample and with this tokeniser, Hausa text costs twice as many tokens: twice the price, more latency, half the text in a fixed context window. It does not show lower accuracy on Hausa or that Hausa is a harder language. A fair comparison uses parallel text in the same domain and more than one sample.

**2.** The vocabulary is fitted to data. Built on all rows, it has seen the words of the held-out rows, so held-out text has fewer unknown tokens than new text would. Split first, then build the vocabulary on training rows.

**3.** Low recall means seven in ten hateful tweets are missed, so the people targeted by them are harmed. Lowering the threshold raises recall and lowers precision: more non-hateful tweets are flagged, so the people whose posts are wrongly removed are harmed instead. The threshold is a choice between the two harms, chosen on development data and stated in the paper, with a human review queue sized to the precision you can afford.

## Notebook

Solutions for the two stub cells are in [solutions/x3_lm_classification.py](solutions/x3_lm_classification.py). `python scripts/run_notebooks.py --only x3_lm_classification` runs the notebook with those solutions in place of the stubs.

Reference outputs (seed 42; only section 6 draws random numbers, and it is the first cell to use the generator):

- Section 1: $V=9$; $c(\text{the})=3$, $c(\text{the},\text{class})=2$; $p(\text{class}\mid\text{the})=0.667$, $p(\text{lab}\mid\text{the})=0.333$, $p(\text{starts}\mid\text{class})=0.5$. "the class starts today": MLE 0.3333, add-one 0.001127 (−9.79 bits). "the lab ends soon": MLE 0, add-one 0.000222 = 1/4500 (−12.14 bits), perplexity 5.378. Greedy generation: `<s> the class ends soon </s>`.
- Section 2: pair counts (n,a) 4, (l,a) 3, then four pairs at 2.
- Section 3: development NLL 33.170 nats over 18 predictions; perplexity uniform 17, unigram 14.485, bigram 6.314 at α = 0.5. α = 0.01, 0.1, 0.5, 1.0 give 2.901, 3.764, 6.314, 8.261 on the first development document and 6.101, 5.441, 7.242, 8.903 on the one with two unseen transitions. Leak: 6.314 fitted on training only, 4.751 with the development document leaked; per word 3,993.9; bits per byte 2.815; the three-token check 0.417.
- Section 4: train 8 rows (4 positive, 4 negative), dev 4 (2, 2); 23 vocabulary words; six development words dropped (enjoyable, examples, hated, liked, tutorial, unpleasant). Lowest idf: this 1.588, was 1.588, a 2.099; highest 2.504. Loss 0.693, 0.480, 0.183, 0.049 at steps 1, 10, 50, 200. Most negative weights: awful −2.36, unclear −1.55, terrible −1.55, confusing −1.43. Most positive: helpful 2.59, delightful 2.46, clear 1.59, wonderful 1.59. Development probabilities 0.916, 0.164, 0.770, 0.127; accuracy 1.0. With TF-IDF features: 0.944, 0.127, 0.854, 0.110.
- Section 5: logistic regression on dev TP 2, FP 0, FN 0, TN 2, all four scores 1.0. Majority baseline: accuracy 0.5, precision 0.5, recall 1.0, F1 0.667. Lazy spam filter: accuracy 0.95, precision, recall and F1 0. Smart filter: accuracy 0.96, precision 0.571, recall 0.8, F1 0.667.
- Section 6: 35 words, 320 pairs. Before training, swahili → the 0.64, coffee 0.47, yoruba 0.38; tea → the 0.57, tutor 0.56, ends 0.50. After: swahili → hausa 0.91, amharic 0.90, yoruba 0.81; tea → water 1.00, coffee 0.86, before 0.79.
- Section 7: merges (h,e), (l,a), (t,he), (a,r), (a,y), (ar,t), … After 20 merges on the English training documents: English 6 tokens for 14 letters, Hausa 13 for 15, Swahili 16 for 17. Per-class precision, recall and F1 on dev are 1.0 for both classes.

A student who reruns section 6 alone gets different similarities and the same groups.

## Exercise sheet

**Exercise 1.** a. Counts: $c(\text{<s>})=3$, $c(\text{you})=1$, $c(\text{like})=3$, $c(\text{coffee})=1$. MLE: $p(\text{you}\mid\text{<s>})=1/3$, $p(\text{like}\mid\text{you})=1$, $p(\text{coffee}\mid\text{like})=1/3$, $p(\text{</s>}\mid\text{coffee})=1$; sentence $1/9=0.111$, perplexity $9^{1/4}=1.73$. Add-one with $V=7$: $2/10$, $2/8$, $2/10$, $2/8$; sentence $1/400=0.0025$, perplexity $400^{1/4}=4.47$. b. TP 30, FP 20, FN 10, TN 140. Accuracy $170/200=0.85$, precision $30/50=0.6$, recall $30/40=0.75$, F1 $2\cdot0.6\cdot0.75/1.35=0.667$. The all-"economic" classifier: TP 40, FP 160, FN 0, TN 0; accuracy 0.2, precision 0.2, recall 1.0, F1 0.333. The paper reports precision, recall and F1 for the frame, with the two trivial baselines beside them; accuracy alone would favour a classifier that labels nothing. One point for each part.

**Exercise 2.** Full marks need the merge table at 0, 5, 10 and 20 merges for three held-out sentences, the eighteen-row training run with its eight weights, the two-feature table with per-class numbers from the student's own `precision_recall_f1`, and the authorship statement. Tokens per letter starts at 1.0 for every sentence and falls fastest on the language of the training sentences; with four training sentences the merges may run out before 20. Accept any numbers the student's output supports.

**Exercise 3.** Marks are for the measurements and what the student does with them. A majority-label predictor on an eight-class task with majority share $p$ has F1 of $2p/(1+p)$ on that class and 0 on the others, so macro-F1 is $2p/(8(1+p))$; with $p=0.25$ that is 0.05. A student who reports the majority share as the macro-F1 has used accuracy. Bag-of-words logistic regression on short captions usually lands a few points above the majority baseline; the Task 12 text-only baseline is 0.550. For Task 12 the split unit is the painting; for Task 6 the image; for Task 9 the article. Teams whose data is not yet released use trial data and say so.

Marking anchors. Derivation (2): one point per part. Implementation (4): working code 2, tests 1, reproducible run 1. Investigation (4): measurements 2, comparison with the published baseline 1, consequence for the plan 1. Give no marks for numbers that do not appear in an output.

## Quiz 2 key

1. C. 2. B: (a,b) occurs 2 times in "abab" and once in each of the two copies of "abc", 4 in all; (b,c) occurs 2 times and (b,a) once. 3. C: $c(\text{eat},\text{rice})=2$, $c(\text{eat})=3$. 4. B.

5. a. TP 15, FP 10, FN 5, TN 70. b. Precision $15/25=0.6$, recall $15/20=0.75$. c. F1 $2\cdot0.6\cdot0.75/1.35=0.667$; the do-nothing classifier has accuracy $80/100=0.8$.

6. Leaks, any two (1 each): the vocabulary saw the held-out rows; a random row split can put rows from one source, or duplicates, on both sides; the threshold was chosen on the test set, so the test F1 is a selection score. Order (1): remove duplicates, split by source, build the vocabulary on training rows, choose the threshold on development data, score the test set once.
