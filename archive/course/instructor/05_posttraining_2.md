# Lecture 05 — instructor guide

Keep this file private if the cohort can see the repository. Change the numbers in quiz questions 5 and 6 and exercise 1b before reusing them for marks.

## Teaching the session

- Today the week-1 milestone falls due. Say at the start that you will collect each team's baseline score during the lab, and do it.
- Open with the 500-captions question and take a vote. Vote again at the decision table (slide 50).
- Part 1 is 15 minutes. Do the 7B memory table on the board (slide 9) and let the class fill in the 56 GB of Adam state. Keep the GPT-3 and compute-gap slides (11 and 12) to two minutes together.
- Part 2 is 20 minutes. Walk the three families quickly; spend the time on LoRA. Derive the two gradients on the board from $Y=X(W+sAB)$. Set $B=0$ and ask which gradient vanishes. Then set both to zero.
- Part 3: do the three-weight quantisation by hand (slide 40) before showing the table.
- Common confusion: LoRA is taken to cut memory by the same 99.6% as it cuts trainable weights. The base weights and the activations stay. The notebook's 14.5 GB for LoRA on a 16-bit 7B base makes the point.
- Common confusion: QLoRA is read as "train in 4 bits". The base is stored in 4 bits; the adapters train in 16 bits; computation runs in 16 bits.
- Common confusion: a low weight error after quantisation is taken for a safe model. Weight error is not task accuracy, and English is not Hausa.
- The instructor's own deck holds the selective-method and MonteCLoRA result figures. Show them on slides 27 and 34 if you have them to hand; the built deck states only the orderings.

## Practical questions

**1.** With both factors at zero, $\partial L/\partial A=sGB^\top=0$ and $\partial L/\partial B=sA^\top G=0$, so nothing trains. One random factor gives the other a non-zero gradient, and a zero factor keeps $W'=W$ at the start.

**2.** LoRA removes the gradients, optimiser state and master copy of the frozen weights, 14 of the 16 bytes per weight. The base weights stay in memory, and so do the activations. In the notebook a 7B model falls from 112 GB to 14.5 GB, not to 0.4%.

**3.** The Hausa scores of both models, on the same development items, with a paired test (day 12). A language with less training data may sit on weights that quantisation disturbs more, or may not. Nobody knows until it is measured.

## Notebook

Solutions for the two stub cells are in [solutions/05_posttraining_2.py](solutions/05_posttraining_2.py). `python scripts/run_notebooks.py --only 05_posttraining_2` runs the notebook with those solutions in place of the stubs.

Reference outputs (seed 42):

- Section 1: base test MSE 0.0541; adapter 40 and full matrix 96 parameters.
- Section 2: test MSE 0.0539 at step 0, 0.0041 at step 100, $1.3\times10^{-9}$ at step 400.
- Section 3: adapter 29,360,128 numbers, 0.42% of 7B. Full fine-tuning 112.0 GB, LoRA on a 16-bit base 14.5 GB, QLoRA 4.0 GB, all before activations. KV cache for Llama-3.1-8B with 8 KV heads: 0.125, 0.5, 2 and 16 GiB at 1,024, 4,096, 16,384 and 131,072 tokens; four times as much with 32 heads.
- Section 4 (fresh seed-42 generator): weight MSE 1.1978 (4-bit per tensor), 0.2321 (4-bit per channel), 0.0205 (8-bit per tensor), 0.0006 (8-bit per channel); output MSE 78.495, 15.426, 1.327 and 0.036. At 4 bits per tensor every weight outside channel 0 rounds to zero (share 1.0).
- Your turn A: share of a 4096 × 4096 matrix at rank 8 is 0.00390625; merged test MSE $1.3\times10^{-9}$. Your turn B: row-wise MSE 2.29971 at 4 bits and 0.0069993 at 8 bits.

The rank question after section 2: a rank-1 adapter fits the larger singular direction of the true change (singular values 0.608 and 0.327) and leaves the smaller one, with held-out MSE 0.015.

## Exercise sheet

**Exercise 1.** a. Let $E=Y-T$ and $G_Y=2E/(n\,d_{out})$. Then $G=\partial L/\partial W'=X^\top G_Y$, $\partial L/\partial A=sGB^\top=sX^\top G_YB^\top$ and $\partial L/\partial B=sA^\top G=sA^\top X^\top G_Y$. With $B=0$ the first is zero. The second is non-zero when $A$ is random and the base model has error. b. Weights 6 GB, gradients 6 GB, Adam moments 24 GB, master copy 12 GB: 48 GB. At 4 bits the base is 1.5 GB. One point for each part.

**Exercise 2.** Reference held-out MSE for the adapter, with $A$ drawn from a separate generator so that the data are the same for every rank; students' rank-1 numbers will match to two digits and the others in order of magnitude.

| Seed | Base | Rank 1 (20) | Rank 2 (40) | Rank 4 (80) | Rank 8 (160) |
|---|---|---|---|---|---|
| 42 | 0.0541 | 0.0154 | below $10^{-8}$ | below $10^{-8}$ | below $10^{-8}$ |
| 43 | 0.0290 | 0.0124 | below $10^{-6}$ | below $10^{-7}$ | below $10^{-8}$ |
| 44 | 0.0429 | 0.0057 | below $10^{-6}$ | below $10^{-6}$ | below $10^{-7}$ |

Rank 1 cannot fit a rank-2 change. Ranks 2, 4 and 8 all fit it; rank 2 does so with the fewest parameters. Rank 8 has 160 parameters against 96 in the full matrix, so it is larger than what it adapts. For the quantisation part, reference values on the notebook's `V` (fresh seed-42 generator, after `W` and `Xq`): MSE 84.289 at 2 bits, 14.104 at 3, 2.2997 at 4 and 0.0070 at 8; the largest error in row 0 is 42.87, 14.27, 6.22 and 0.345 against half-steps of 43.81, 14.61, 6.26 and 0.345. Every error stays within half a step. Full marks need both tables from the student's own run, the assertion, and the rank-8 observation. A student who lets `r` change the true rank as well has not kept the comparison controlled: at most 2 of 4.

**Exercise 3.** Look for: a parameter count taken from the model card; the formula applied with the student's own rank and target matrices, with the adapter count shown; layer count, KV heads and head dimension read from `config.json`; a stated margin for activations on the team's actual hardware; and a fallback (smaller model, shorter sequences, 4-bit base). An encoder team comparing full fine-tuning with LoRA on XLM-R or AfroXLM-R earns the same marks.

Marking anchors. Derivation (2): part a 1, part b 1. Implementation (4): working code 2, assertion 1, reproducible run 1. Investigation (4): counts 1, cache 1, fit and margin 1, fallback 1. Give no marks for numbers that do not appear in an output.

## Quiz 5 key

1. B. 2. C. 3. D. 4. B.

5. a. $4\times(1024+2048)=12{,}288$. b. $1024\times2048=2{,}097{,}152$; $12{,}288/2{,}097{,}152=0.586\%$. c. $s=\alpha/r=8/4=2$; with $B=0$ the layer computes $XW$, the base model's output.

6. a. At 3 bits $q_{max}=3$, so $s=0.9/3=0.3$. $0.9/0.3=3$, $-0.3/0.3=-1$, $0.45/0.3=1.5$, which rounds to 2 under both round-half-to-even and round-half-away: integers $[3,-1,2]$. One point for the scale, one for the integers. b. Reconstructed $[0.9,-0.3,0.6]$; the largest error is 0.15, which equals $s/2$, the most rounding can cost.
