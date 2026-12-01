# Quiz 3 — From RNNs and attention to the causal Transformer

[Course home](../../README.md) · [Lecture notes](../lectures/x2_rnn_transformer.md) · Sat at the start of day 4 · 10 minutes · 10 points · closed book

**1. (1 point)** A batch has B = 3 sequences of T = 5 tokens. The model has width d = 16 and H = 4 heads. What is the shape of the attention scores?

- A. (3, 5, 16)
- B. (3, 4, 5, 4)
- C. (3, 4, 5, 5)
- D. (3, 5, 5)

**2. (1 point)** A decoder uses a causal mask. What are the attention weights of the first position?

- A. Uniform over all T positions.
- B. 1 on itself and 0 elsewhere, whatever the weights of the model.
- C. They depend on the query and key matrices.
- D. 0 everywhere.

**3. (1 point)** A tanh recurrent network has a recurrent matrix $W$ with $\|W\|=0.4$. What happens to $\|\partial h_T/\partial h_1\|$ as $T$ grows?

- A. It stays equal to 0.4.
- B. It shrinks towards 0, because each step multiplies by at most 0.4.
- C. It grows, because tanh adds to it at each step.
- D. It depends on the vocabulary size.

**4. (1 point)** An encoder-decoder translator without attention loses quality on long sentences. What does attention over the encoder states change?

- A. The decoder reads one fixed vector, but a bigger one.
- B. Each target word reads its own weighted average of all encoder states.
- C. The encoder no longer needs a recurrence.
- D. The target sentence is generated all at once.

**5. (3 points)** Two tokens have value rows $v_0=(2,0)$ and $v_1=(0,4)$. After scaling, the scores of query 1 are $\ln 3$ for key 0 and $0$ for key 1.

a. Compute the attention weights of query 1. (1)
b. Compute the output row for query 1. (1)
c. A new decoder with a vocabulary of 1,000 tokens and random weights reports a loss of 0.9 after a few training steps, although $\ln 1000\approx6.9$. Name the most likely bug and the test that catches it. (1)

**6. (3 points)** A pre-norm block has width $d=100$, MLP width 400, no biases, and two LayerNorms with a gain and a bias each.

a. Count its parameters, part by part. (2)
b. The block changes from 4 heads to 10 heads. How does the count change? (1)
