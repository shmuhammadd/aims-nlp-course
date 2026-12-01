# Quiz 2 — Language models, tokens, text classification and word vectors

[Course home](../../README.md) · [Lecture notes](../lectures/x3_lm_classification.md) · Sat at the start of day 3 · 10 minutes · 10 points · closed book

**1. (1 point)** Model A uses a subword tokeniser and reports perplexity 20 on a test set. Model B uses characters and reports perplexity 4 on the same test set. Which statement is right?

- A. B is the better model.
- B. A is the better model.
- C. The two numbers cannot be compared; convert both to bits per byte.
- D. The two numbers can be compared after dividing by the vocabulary size.

**2. (1 point)** A BPE training corpus holds the word "abab" once and the word "abc" twice. Each word starts as single letters. Which pair is merged first?

- A. (b, a)
- B. (a, b)
- C. (b, c)
- D. (c, a)

**3. (1 point)** A bigram model is trained on `<s> we eat rice </s>`, `<s> we eat beans </s>` and `<s> they eat rice </s>`. What is the maximum-likelihood estimate of $p(\text{rice}\mid\text{eat})$?

- A. 1/3
- B. 1/2
- C. 2/3
- D. 2/9

**4. (1 point)** A hate-speech dataset has 2,000 tweets, 100 of them hateful. A detector flags nothing. What are its accuracy and its F1 on the hateful class?

- A. Accuracy 0.95, F1 0.95
- B. Accuracy 0.95, F1 0
- C. Accuracy 0.05, F1 0
- D. Accuracy 0.5, F1 0.5

**5. (3 points)** A classifier for the frame "health" is run on 100 paragraphs. 20 carry the frame. The classifier labels 25 as "health"; 15 of those are right.

a. Write TP, FP, FN and TN. (1)
b. Compute precision and recall. (1)
c. Compute F1, and state the accuracy of a classifier that labels nothing "health". (1)

**6. (3 points)** A team builds its vocabulary on the whole dataset, then splits it at random by row, then picks the classification threshold with the best test F1. Name two leaks in this procedure (2). Write the steps in an order that removes them (1).
