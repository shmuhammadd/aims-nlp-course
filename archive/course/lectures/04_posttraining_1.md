# Lecture 04 — Post-training I: emergent abilities, prompting, chain of thought and instruction tuning

[Course home](../../README.md) · Week 1, day 4 · 120 minutes · [Slides](../slides/04_posttraining_1.pptx) · [Notebook](../tutorials/04_posttraining_1.ipynb) · [Exercises](../exercises/04_posttraining_1.md) · [Quiz](../quizzes/04_posttraining_1.md)

## Learning outcomes

- Explain why a pretrained model continues text instead of following a request, and name the two ways to close that gap.
- State what "emergent" means for an ability, and say how the choice of metric can make an ability look sudden.
- Write a zero-shot, a few-shot and a chain-of-thought prompt, choose between prompts on development data, parse the replies and report the spread over demonstration orders.
- Describe the three sources of instruction data and what each costs.
- Build response-only labels for supervised fine-tuning, and say what instruction tuning cannot fix.

## Session plan

| Minutes | Activity |
|---|---|
| 0–10 | Quiz 3 (pretraining II) |
| 10–25 | Slides 1–15: the base-model question, the objective gap, emergence, zero-shot and few-shot, a Swahili prompt in three settings, the metric caveat; check question (15) |
| 25–45 | Slides 16–35: prompting. The order figure (19), choosing an order on development data (21), the spread (23), invalid replies (25), chain of thought (26–31), limits of in-context learning; check question (35) |
| 45–60 | Slides 36–52: instruction tuning. FLAN, the three data sources, the dataset table, generated data, the SFT loss, labels on the board (48), what SFT cannot fix; check question (52) |
| 60–65 | Break |
| 65–105 | [Notebook 4](../tutorials/04_posttraining_1.ipynb): sections 1–4 together, section 5 in pairs |
| 105–115 | Slides 53–57: routes into each task, the comparison table, the closing question |
| 115–120 | Slides 58–60 and the exit ticket |

## Teaching notes

### The objective gap
Pretraining rewards one thing: predicting the next token of web text. A user wants the model to follow a request, helpfully and safely. Most web text is not in instruction-answer form, so a base model given "What is the capital of Nigeria?" may write more questions, because a list of questions is a likely continuation. It is doing its job; its job is not answering. There are two ways to close the gap. Show the pattern in the prompt, which changes no weight. Or train on instruction-answer pairs, which is instruction tuning, also called supervised fine-tuning (SFT).

### Emergent abilities
Wei et al. (2022) call an ability emergent "if it is not present in smaller models but is present in larger models, and the increase in performance is more sudden than predicted by extrapolating from smaller models." The abilities usually listed are zero-shot and few-shot task performance, in-context learning, chain-of-thought reasoning (reported for PaLM at 62B and above) and tool use. None was a training target; all come from the next-token objective at scale.

Give the caveat. A jump often appears when the metric is all-or-nothing, such as exact match, because partial progress is invisible until the last piece is right. Scored with a smooth measure, the same outputs often rise steadily (Schaeffer et al., 2023). Before calling a result sudden, say which metric made it so. The capstone metrics are all-or-nothing per item.

### Zero-shot and few-shot
GPT-2 answered "Who wrote the novel 'Pride and Prejudice'?" with "Jane Austen" without question-answering training (Radford et al., 2019). The Q:/A: pattern and the fact were both in its web text. Zero-shot works when the task already looks like web text; a language with little web text gets fewer patterns and fewer facts.

Brown et al. (2020) defined zero-shot, one-shot and few-shot prompting with GPT-3 and called them in-context learning: the task is inferred inside the context window and no weight changes. Few-shot gains grow with model size, so a prompt tuned on a 70B model is not a finding about a 1B model. AfriGuard caps models at 5B weights.

### Demonstration choice and order
A prompt fixes more than its words: the instruction's language, the label words, the separator, and the number, choice and order of demonstrations. Lu et al. (2021) reordered the same demonstrations and saw accuracy range from near the best to near chance. Zhao et al. (2021) named two causes: a lean towards the most frequent label among the demonstrations, and a lean towards the labels nearest the end of the prompt.

The lab toy has the second property built in by hand: a similarity vote over four demonstrations in which position $i$ has weight $\gamma^{k-1-i}$. With $\gamma=1$ all 24 orderings score 0.733. With $\gamma=0.5$ they score between 0.497 and 0.713. Say once that the bias is hand-built: the toy shows what such a bias does to a score, not that a given model has it.

### The prompt is a hyperparameter
Choose the prompt on development data. In the lab the best of 24 orderings scores 0.775 on 40 development queries and 0.708 on 2,000 test queries, against a test mean of 0.584. The development score is the best of 24 noisy numbers. Report the test score once, say how many prompts you tried, and save the prompt text with its demonstrations in order. A fixed sample of six orders gives 0.497 to 0.625, mean 0.546: report that spread, not one lucky order.

### Structured output
A language model returns text and a scorer needs a label. Ask for one word from a closed list or for JSON with named fields, and write the parsing rule before the run. Score replies that fit no label as wrong. On 100 items with 70 correct and 10 invalid, accuracy is 0.70; dropping the invalid ones gives 0.78, a gain of 8 points from nothing. Report the invalid rate beside the metric.

### Chain of thought
A direct prompt asks for the answer as the next tokens, with one forward pass per output token. Chain-of-thought prompting (Wei et al., 2022) asks for intermediate steps first, by example or by instruction. Each step is generated text that the next step can read. The instructor's example: "3 cars, 4 wheels each" answered with "Each car has 4 wheels. There are 3 cars. So the total is 3 × 4 = 12." Zero-shot chain of thought adds one sentence, "Let's think step by step" (Kojima et al., 2022). The gain is reported for large models and multi-step problems; small models write fluent wrong steps. Chain of thought also changes the parsing: the answer is at the end of several sentences, and every extra token costs more in languages that already need more tokens per word.

### Limits of in-context learning
The demonstrations must fit in the context window, and every query pays for them again: $k$ demonstrations of $m$ tokens add $k\times m$ tokens per query. The score varies with order, phrasing, format and the number of examples. Nothing is learned: close the prompt and the model is unchanged.

### Instruction tuning
Instruction tuning continues training on (instruction, output) pairs with the same next-token loss. Basic fine-tuning builds a model for one task; instruction tuning builds a generalist from many tasks phrased as instructions. FLAN (Wei et al., 2021) rewrote many NLP datasets as instructions and tested on held-out task types; the tuned model beat the untuned one zero-shot on most of them. The held-out design is the point.

An example holds an instruction, an optional input and an output. There are three sources. People write them, as in Natural Instructions (1,616 tasks with expert-written instructions): high quality, slow, costly. Templates turn labelled datasets into instructions, as in FLAN: cheap and large, but uniform. A strong model generates them, as in Self-Instruct, Alpaca (from text-davinci-003) and Vicuna (70K user-shared ChatGPT conversations): cheap and varied, but the student copies the teacher's errors and may inherit its terms of use. WizardLM's Evol-Instruct has a model rewrite instructions to be harder.

### Response-only labels
SFT minimises $-\sum_{t\in\text{response}}\log p_\theta(y_t\mid\text{prompt},y_{<t})$. A chat template turns roles into special tokens; train and test with the same template. Prompt and padding positions get the label −100 and the model still reads the prompt. Common libraries shift labels internally, so do not shift them again. Supervise the end token, or the model never learns to stop. Print the token IDs and labels of three examples before every run.

### What instruction tuning cannot fix
Each example gives one target. Nothing says what a worse answer looks like, valid alternatives are penalised, the model can overfit a narrow style, and it learns to sound like the data, including confident wrong answers. Refusing harmful requests needs examples of what not to do. Day 6 trains on preference pairs.

### The capstone link
Task 12 subtask 1 and Task 9 subtask 1 are classification. A prompt for Task 12 needs the eight-label list and balanced demonstrations; it must beat the organisers' text-only XLM-R baseline at macro-F1 0.550. Task 9 is multi-label over 14 frames, so a prompt must return a list. Task 12 has not yet published its guidance on LLMs and extra data. Task 6 scores a short text answer with BERTScore F1, so answer length matters; its rules on LLM APIs were not stated. Task 7 does not rank a target-language instruction in the prompt, so prompting is only a baseline. AfriGuard allows generative models of at most 5B weights and no external safety component. Facts are from the [task cards](../SEMEVAL_TASK.md).

## Worked example

Choose a prompt order on development data and report it honestly. The lab scores all 24 orders of four demonstrations on 40 development and 2,000 test queries, with recency weight $\gamma=0.5$.

| Step | Accuracy |
|---|---|
| Best of 24 orders, on development | 0.775 |
| That same order, on test | 0.708 |
| Mean over all 24 orders, on test | 0.584 |
| Worst order, on test | 0.497 |

The drop from 0.775 to 0.708 is the selection effect: the development number is the best of 24, and one development query is 2.5 points. The chosen order still beats the average order on test by 12 points. Report 0.708, say that 24 orders were tried on 40 items, and give the spread.

Then build labels for one padded row: input IDs `[10, 11, 12, 20, 21, 2, 0, 0]` with a three-token prompt give labels `[-100, -100, -100, 20, 21, 2, -100, -100]`. Three of eight positions carry loss.

## Guided tutorial

**Question:** How much does the order of four demonstrations move a toy in-context classifier, how should you choose and report it, and which tokens carry loss in instruction tuning?

The notebook scores all 24 orders with and without a recency bias, chooses an order on development data and scores it once on test, summarises six fixed orders, and builds response-only labels. Students write `response_only_labels` and `order_spread` against tests. The data are synthetic and say nothing about a real model.

**Shared-task path:** score a zero-shot and a few-shot prompt on 50 development items of your task with the official scorer, under several orders, and report the spread. The exercise sheet asks for exactly this.

## Practical questions

1. Your 1B model fails with five demonstrations and a 70B model succeeds. What have you learned about your prompt?
2. Should prompt tokens be removed from the input for response-only SFT?
3. You tried 24 prompt orderings and the best scores 0.775 on 40 development items. What do you report, and what do you expect on test?

## After class

Complete the [exercise sheet](../exercises/04_posttraining_1.md) in 45–60 minutes. Read the introduction and figure 1 of the FLAN paper before the next session (20 minutes). [Quiz 4](../quizzes/04_posttraining_1.md) opens day 5, when your team's baseline is due.

## Readings

**Required**
- [Finetuned Language Models Are Zero-Shot Learners](https://arxiv.org/abs/2109.01652) (Wei et al., 2021). Introduction and figure 1: instruction tuning on many tasks, tested on held-out task types.

**Emergence and prompting**
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (Brown et al., 2020). Section 2 defines zero-shot, one-shot and few-shot prompting.
- [Emergent Abilities of Large Language Models](https://arxiv.org/abs/2206.07682) (Wei et al., 2022). The definition and the list of abilities.
- [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004) (Schaeffer et al., 2023). The metric argument.
- [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903) (Wei et al., 2022).
- [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916) (Kojima et al., 2022). "Let's think step by step."
- [Fantastically Ordered Prompts and Where to Find Them](https://arxiv.org/abs/2104.08786) (Lu et al., 2021). Sections 1–3.
- [Calibrate Before Use](https://arxiv.org/abs/2102.09690) (Zhao et al., 2021). Section 4: majority-label and recency bias.

**Instruction data**
- [Self-Instruct](https://arxiv.org/abs/2212.10560) (Wang et al., 2022).
- [Alpaca](https://crfm.stanford.edu/2023/03/13/alpaca.html) (Taori et al., 2023).
- [Vicuna](https://lmsys.org/blog/2023-03-30-vicuna/) (LMSYS, 2023).
- [Super-NaturalInstructions](https://arxiv.org/abs/2204.07705) (Wang et al., 2022). 1,616 tasks with expert-written instructions.
- [The Flan Collection](https://arxiv.org/abs/2301.13688) (Longpre et al., 2023).
- [WizardLM](https://arxiv.org/abs/2304.12244) (Xu et al., 2023). Evol-Instruct.
