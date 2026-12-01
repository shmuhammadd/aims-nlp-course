# Quiz 3 — Pretraining II

[Course home](../../README.md) · [Lecture notes](../lectures/03_pretraining_2.md) · Sat at the start of day 4 · 10 minutes · 10 points · closed book

**1. (1 point)** In a decoder, what makes it possible to train on raw text with no labels?

- A. The model sees the whole sentence in both directions.
- B. The causal mask hides later tokens, so each next token of the text is the target.
- C. An annotator writes the next word for each position.
- D. Beam search chooses the best training sentence.

**2. (1 point)** GPT-3 answers a new question after seeing three solved examples in its prompt. What happened to its weights?

- A. They were fine-tuned on the three examples.
- B. They did not change.
- C. Only the last layer was updated.
- D. They were reset to the pretrained values after each example.

**3. (1 point)** As the temperature goes to 0, sampling becomes

- A. uniform over the vocabulary.
- B. greedy decoding.
- C. beam search with width 2.
- D. top-p with p = 1.

**4. (1 point)** Which of these models releases its training data as well as its weights?

- A. GPT-4.
- B. Llama 3.1.
- C. OLMo.
- D. Mistral.

**5. (3 points)** A model gives four tokens the probabilities 0.4, 0.3, 0.2 and 0.1.

a. Give the distribution after top-k with $k=2$. (1)
b. Give the distribution after top-p with $p=0.75$. (1)
c. Estimate the training compute for a model with $10^9$ parameters on $10^{10}$ tokens, using $6ND$. (1)

**6. (3 points)** A bigram model predicts $p=(0.6, 0.3, 0.1)$ for the next token. The true next token is the third one.

a. Write the gradient of the loss with respect to the three logits. (1)
b. What do its entries sum to, and why? (1)
c. During training, held-out loss is lowest at step 60 and rises until step 100. Which weights do you keep, and on which data do you report the final score? (1)
