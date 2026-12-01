# Exercise sheet 5 — Post-training II: fine-tuning, its cost, and parameter-efficient methods

[Course home](../../README.md) · [Lecture notes](../lectures/05_posttraining_2.md) · [Notebook](../tutorials/05_posttraining_2.ipynb)

Budget: 45–60 minutes. This sheet is worth 10 points. Submit your working, your changed notebook, the numbers you measured and 150–250 words on what they show. The baseline note for assignment 1 is a separate hand-in.

## 1. Derive (2 points)

Let $Y=X(W+sAB)$ with targets $T$ and loss $L=\frac{1}{n\,d_{out}}\sum (Y-T)^2$.

a. Derive $\partial L/\partial A$ and $\partial L/\partial B$. Show that with $B=0$ the first is zero and the second is not.

b. A 3-billion-weight model is fine-tuned in full with 16-bit mixed precision and Adam. Give the memory of the weights, the gradients, the optimiser state and the master copy, and the total. Then give the base-weight memory of the same model at 4 bits.

## 2. Implement (4 points)

In notebook 5 the true change has rank 2. Keep it at rank 2 and train adapters of rank 1, 2, 4 and 8, for seeds 42, 43 and 44. Report held-out MSE and the adapter's parameter count in one table, with the frozen base as the first row. Assert in every run that `Wbase` is unchanged. Say which rank you would choose and why.

Then use your `quantise_rows` on the matrix `V` from the notebook at 2, 3, 4 and 8 bits. Report the mean squared error at each, and the largest error in row 0 against half its step.

## 3. Investigate (4 points)

Write the memory line for your team's shared task.

- Name the model you plan to adapt, with its parameter count from its model card.
- Using `train_memory_gb` and `kv_cache_bytes` from the notebook, give the memory of full fine-tuning, LoRA on a 16-bit base, and QLoRA, for the rank and target matrices you plan. State the adapter's parameter count.
- Give the KV cache for your longest training sequence, with the layer count, KV heads and head dimension read from the model's configuration file.
- Say which set-up fits your hardware, with the margin left for activations, and what you will drop if it does not fit.

If your task does not need a generative model (an encoder for Task 12 or Task 9, say), do the same for the encoder you will fine-tune and compare full fine-tuning with LoRA on it.

## Submission checklist

- Seed, NumPy version and every changed setting are recorded.
- Each number in your write-up appears in a notebook output.
- You say which results are measured and which are your explanation.
- Collaboration and any AI assistance are disclosed. You can explain every line you submit.
