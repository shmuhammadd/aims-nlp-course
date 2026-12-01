# Quiz 2 — Pretraining I: the block, transfer learning, encoders and BERT

[Course home](../../README.md) · [Lecture notes](../lectures/02_pretraining_1.md) · Sat at the start of day 3 · 10 minutes · 10 points · closed book

**1. (1 point)** A batch has B = 3 sequences of T = 5 tokens. The model has width d = 16 and H = 4 heads. What is the shape of the attention scores?

- A. (3, 5, 16)
- B. (3, 4, 5, 5)
- C. (3, 4, 5, 4)
- D. (4, 5, 5)

**2. (1 point)** BERT picks 15% of the tokens of each training sequence. What happens to those tokens?

- A. All of them are replaced by `[MASK]`.
- B. 80% become `[MASK]`, 10% become a random token, 10% stay as they are.
- C. They are deleted from the sequence.
- D. They are moved to the end of the sequence.

**3. (1 point)** Why can an encoder with attention in both directions not be trained to predict the next token?

- A. It has too few parameters.
- B. Its attention already sees the token it would have to predict.
- C. It has no softmax layer.
- D. It can only read text from right to left.

**4. (1 point)** ULMFiT has three stages. Which stage needs labelled data?

- A. Pretraining on general text.
- B. Continued pretraining on the target domain.
- C. Fine-tuning on the task.
- D. All three.

**5. (3 points)** Two tokens have scaled scores [2, 0] in row 0 and [1, 1] in row 1, and values V = [[1, 0], [0, 1]].

a. Give the attention weights of row 0 without a mask, to two decimals. (1)
b. Give the weights of both rows with the causal mask. (1)
c. A colleague applies the mask by zeroing weights after the softmax. What does row 0 sum to, and why is that wrong? (1)

**6. (3 points)** A model gives the targets at four positions the probabilities 0.5, 0.25, 0.5 and 0.125. Positions 2 and 4 were masked.

a. Compute the masked-language-modelling loss in nats, to three decimals. (1)
b. Compute the causal loss over all four positions. (1)
c. Your team needs one emotion label per Hausa caption and has 2,000 labelled captions. Name the architecture you start from and one model, and give one reason. (1)
