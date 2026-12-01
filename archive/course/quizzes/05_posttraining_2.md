# Quiz 5 — Post-training II: fine-tuning, its cost, and parameter-efficient methods

[Course home](../../README.md) · [Lecture notes](../lectures/05_posttraining_2.md) · Sat at the start of day 6 · 10 minutes · 10 points · closed book

**1. (1 point)** A LoRA adapter starts with $A$ random and $B=0$. At the first training step:

- A. Both gradients are zero.
- B. The gradient of $A$ is zero and the gradient of $B$ is not.
- C. The gradient of $B$ is zero and the gradient of $A$ is not.
- D. The model's output already differs from the base model's.

**2. (1 point)** Which method belongs to the selective family of parameter-efficient fine-tuning?

- A. Adapters
- B. Prefix tuning
- C. BitFit
- D. LoRA

**3. (1 point)** Full fine-tuning in 16-bit mixed precision with Adam holds about how many bytes per weight before activations?

- A. 2
- B. 4
- C. 8
- D. 16

**4. (1 point)** QLoRA stores the frozen base in 4 bits. Which memory does that leave unchanged?

- A. The base weights
- B. The activations and the KV cache
- C. The gradients of the frozen weights
- D. None: every part becomes four times smaller

**5. (3 points)** A rank-4 adapter sits on a 1024×2048 matrix, with $\alpha=8$.

a. How many parameters does the adapter train? (1)
b. What percentage of the matrix is that? (1)
c. What is the scale $s$, and what does the layer compute at step 0? (1)

**6. (3 points)** Quantise the row $[0.9,\ -0.3,\ 0.45]$ symmetrically to 3 bits.

a. Give the scale and the stored integers. (2)
b. Give the reconstructed values and the largest error. (1)
