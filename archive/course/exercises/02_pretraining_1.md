# Exercise sheet 2 — Pretraining I

[Course home](../../README.md) · [Lecture notes](../lectures/02_pretraining_1.md) · [Notebook](../tutorials/02_pretraining_1.ipynb)

Budget: 45–60 minutes. This sheet is worth 10 points. Submit your working, your changed notebook, the numbers you measured and 150–250 words on what they show.

## 1. Derive (2 points)

a. Two tokens have $Q=K=[[1,0],[0,1]]$ and $V=[[2,0],[0,4]]$, with $d_k=2$. Compute the attention weights and the output, first without a mask and then with the causal mask. Which row does the mask change, and why only that one?
b. A BERT-base model sees a sequence of 128 tokens. How many tokens are chosen for the masked objective, how many of those become `[MASK]`, and how many positions give a loss term? Compare with a causal model on the same sequence, and say in one sentence what the encoder gets in return.

## 2. Implement (4 points)

In notebook 2, use your `multi_head_attention` and `masked_lm_loss`.

- Build a one-block **encoder** by changing the decoder of section 1 to take a mask argument, and run it with the padding mask only. Show with the invariance test that its early logits do move when later tokens change.
- Repeat the masking of section 3 with 10 different seeds (0 to 9) at 15%, and then at 30%. For each rate report the mean and the spread of the left-only and both-sides losses, using your `masked_lm_loss` for the left-only one.
- Add an assertion that `masked_lm_loss` with every position masked equals the causal loss of section 3.

## 3. Investigate (4 points)

Use your team's shared task and its baseline.

- Name the pretrained model the baseline uses, its architecture (encoder, decoder or encoder-decoder), its pretraining objective, its width, layer count and vocabulary size. Give the source of each fact (`config.json`, model card, paper).
- Find its tokeniser's language list. Say whether your languages are on it, and where you looked.
- Count tokens per word with that tokeniser on 100 sentences of your task's training data in each of your languages, and on 100 English sentences of similar length if your task has them. Report the table and say what it means for your sequence length and cost.

Mark anything you could not find as "not found" and say where you looked.

## Submission checklist

- Seed, NumPy version and every changed setting are recorded.
- Each number in your write-up appears in a notebook output.
- You say which results are measured and which are your explanation.
- Collaboration and any AI assistance are disclosed. You can explain every line you submit.
