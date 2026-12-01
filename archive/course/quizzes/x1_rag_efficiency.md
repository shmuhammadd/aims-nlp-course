# Quiz 13 — Retrieval, tools and agents; efficient inference

[Course home](../../README.md) · [Lecture notes](../lectures/x1_rag_efficiency.md) · Sat at the start of day 15 · 10 minutes · 10 points · closed book

**1. (1 point)** With the gold passage handed to the reader, answer accuracy is 30%. With retrieved passages it is 28%. Where is the limit?

- A. The retriever: it finds the wrong passages.
- B. The reader: it fails even with the right passage.
- C. The index: the chunks are too small.
- D. The test set: it is too small to tell.

**2. (1 point)** A TF-IDF index of English documents gives every document a score of zero for a question written in Swahili. Why?

- A. TF-IDF cannot handle questions.
- B. The question and the documents share no words.
- C. The inverse document frequency of Swahili words is negative.
- D. The index needs more documents.

**3. (1 point)** A retrieved document contains a well-formed call to a tool on the allow-list, with valid arguments. Which guard stops the agent from running it?

- A. The schema check on argument types.
- B. The allow-list of tool names.
- C. Running only calls that the controller proposed.
- D. The step budget.

**4. (1 point)** A team quantises a model's weights from 16 bits to 4 bits and keeps 16-bit computation. What happens to the KV cache for a 4,096-token prompt?

- A. It shrinks by a factor of four.
- B. It disappears, because quantised models need no cache.
- C. It stays the same size.
- D. It grows by a factor of four.

**5. (3 points)** The relevant document has ranks [1, missing, 2, 4, 1] for five queries.

a. Compute MRR. (1)
b. Compute hit@1 and hit@2. (1)
c. The system adds a second, overlapping copy of every chunk to the index. Name one way this can change a retrieval score without the system getting better. (1)

**6. (3 points)** A model has $L=16$ layers and $H_{kv}=4$ key/value heads of dimension $d_h=64$. The cache holds 16-bit numbers.

a. Compute the KV-cache memory for a batch of 4 at 2,048 tokens, in MiB. (2)
b. Quantise the channel $(0.6, -2.1, 1.0)$ symmetrically at 4 bits. Give the scale and the three stored integers. (1)
