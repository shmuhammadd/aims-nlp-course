# Exercise sheet 4 — Post-training I: prompting and instruction tuning

[Course home](../../README.md) · [Lecture notes](../lectures/04_posttraining_1.md) · [Notebook](../tutorials/04_posttraining_1.ipynb)

Budget: 45–60 minutes. This sheet is worth 10 points. Submit your working, your changed notebook, the numbers you measured and 150–250 words on what they show.

## 1. Derive (2 points)

a. A prompted classifier is run on 200 development items. It gets 120 right, 50 wrong, and 30 replies fit no label. Compute accuracy with invalid replies scored as wrong, and with them dropped. Which do you report, and what else goes beside it?

b. One training row has input IDs `[5, 6, 7, 8, 9, 30, 31, 32, 2, 0, 0]`. The prompt is the first five tokens, 2 is the end-of-sequence token and 0 is padding. Write the labels for response-only fine-tuning and count the positions that carry loss.

## 2. Implement (4 points)

In notebook 4, extend section 1.

- Score all 24 orders for $\gamma$ = 1, 0.8, 0.5 and 0.2. Use your `order_spread` to report the lowest, highest and mean test accuracy for each $\gamma$ in one table.
- For $\gamma=0.5$, list the label sequences of the three best and the three worst orders and state the pattern.
- Add an assertion that for $\gamma=1$ the spread is zero.

## 3. Investigate (4 points)

Use your team's shared task and its official scorer.

- Write one zero-shot and one few-shot prompt for your task. Take four demonstrations from the training split, balanced across labels where the task has labels. Write the parsing rule before you run anything.
- Run both prompts on the same 50 development items with one instruction-tuned model. Run the few-shot prompt under at least four orders of the same demonstrations.
- Report, in one table: the model name and size, the zero-shot score, the few-shot score of each order, the spread from `order_spread`, and the invalid-reply rate of each run.

Say which order you would keep and how you chose it. For Task 7, use the organisers' prompting baseline as the zero-shot row, and report language compliance from their scorer. If your task's rules forbid a prompted model in the final submission, say so: the table is still your baseline.

## Submission checklist

- Seed, NumPy version, model name and revision, and every changed setting are recorded.
- Each number in your write-up appears in a notebook output or a scorer output.
- The full prompt text, the demonstrations and their order are saved with the results.
- Collaboration and any AI assistance are disclosed. You can explain every line you submit.
