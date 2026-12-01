# Lecture 02 — instructor guide

Keep this file private if the cohort can see the repository. Change the numbers in quiz questions 5 and 6 and exercise 1 before reusing them for marks.

## Teaching the session

- Minutes 0–20: the [reading quiz](../slides/Quiz/reading_quiz_africanlp.md), closed book, collected before the slides. Its key is beside it. Mark it before day 3 and use the commonest wrong answer to open the discussion slot.
- Part 1 is a recap for students who did the DeepMind path. Take it at a minute a slide, except the two-token example (slides 9–10): do it on the board first, and let the class compute the four dot products. If several students look lost, name the optional modules x2 and x3 and offer office hours rather than slowing the class.
- The jollof analogy (slide 22) and "school, then medical school" are the instructor's own and land well. Use one, not both, if time is short.
- Slide 31 is the hinge of the day: draw the three 3×3 masks side by side. Everything in Parts 3 and 4 follows from which positions a token may read.
- The deck is 59 slides for 45 minutes of teaching. Dwell on 9–10, 22, 31–32, 38, 42–43 and 52–53. Read the rest at pace. The three "Check" slides (19, 39, 54) are aloud questions with answers in the speaker notes.
- Common confusion: "BERT is a language model, so it can generate text". It saw both sides of every token; it has no next-token distribution to sample from.
- Common confusion: the lower masked loss means a better model. It is a different question at fewer positions.
- Common confusion: the number of heads changes the parameter count. Heads are a reshape of the same matrices.
- Common confusion: masking by zeroing weights after the softmax. Rows no longer sum to 1, and early rows shrink most.

## Practical questions

**1.** XLM-R reads the caption in both directions and has a classification head, fits one GPU, covers Hausa, Yoruba and Swahili among its hundred languages, and is the organisers' own baseline, so it is the cheapest sound start. Switch to a decoder when the output must be text, when a prompt lets you use labels you do not have, or when the task rules require a generative model, as AfriGuard's do.

**2.** No. The masked loss is measured at 3 positions with both neighbours visible; the causal loss at all 22 with only the left. They answer different questions. Compare the models on the task metric, or compare like with like.

**3.** A first loss far below $\ln 32{,}000 = 10.4$ means the model sees its targets. Run the causal-invariance test; check that the targets are shifted by one; check that the mask is added before the softmax and is not all zeros.

## Notebook

Solutions for the two stub cells are in [solutions/02_pretraining_1.py](solutions/02_pretraining_1.py). `python scripts/run_notebooks.py --only 02_pretraining_1` runs the notebook with those solutions in place of the stubs.

Reference outputs (seed 42):

- Section 1: scores [[2.828, 1.414], [1.414, 1.414]]; weights without a mask [[0.804, 0.196], [0.5, 0.5]], output [[0.804, 0.391], [0.5, 1.0]]; with the causal mask [[1, 0], [0.5, 0.5]], output [[1, 0], [0.5, 1.0]]. The block's logits are (6, 12) and the attention (6, 6), row 1 [0.53, 0.47, 0, …]. Causal prefix difference 0.0; without the mask 0.183.
- Section 2: next-token loss 2.766 against $\ln 12=2.485$.
- Section 3: vocabulary 22, 93 training pairs, initial development loss 3.095; after 300 steps training 1.093 and development 1.077. Masked characters n, h and space (3 of 21 inner positions); causal loss over all 22 positions 1.062; masked loss with the left neighbour only 1.343, with both neighbours 0.718.
- Section 4: test A prints zero weight on padding keys and shapes (2, 6, 8) and (2, 4, 6, 6); the encoder check shows position 0 reading later keys. Test B prints causal 1.062 and masked, left only, 1.343.

## Exercise sheet

**Exercise 1.** a. Scores are $I/\sqrt2$, so each row has one score of 0.707 and one of 0. Without a mask the weights are [[0.670, 0.330], [0.330, 0.670]] and the output [[1.340, 1.321], [0.660, 2.679]]. With the causal mask row 0 becomes [1, 0] with output [2, 0]; row 1 is unchanged, because the last position may see every earlier one. b. 15% of 128 is 19.2, so about 19 tokens are chosen; 80% of those, about 15, become `[MASK]`; about 19 positions give a loss term, against 127 for a causal model (128 with an end symbol). In return the encoder reads both neighbours at every target, which lowered the lab's loss from 1.343 to 0.718. One point for each part.

**Exercise 2.** Full marks need: the encoder variant with the invariance test failing as expected (the early logits move); the 10-seed table at 15% and 30% with means and spreads; the assertion. Expected pattern: both-sides loss below left-only loss at both rates; the spread across seeds is large because only 3 or 6 positions are masked in a 21-character sentence. Accept any numbers the student's output supports. A student who reuses one seed and reports a spread of zero has not repeated the experiment.

**Exercise 3.** Marks are for sourced facts. From the task cards: the Task 12 baseline is XLM-R plus ViT, so the text side is an encoder trained by masked language modelling; Task 7 ranks `meta-llama/Llama-3.1-8B-Instruct` and `CohereLabs/tiny-aya-global`, both decoders; AfriGuard allows only generative models of at most 5B weights. "Not found, looked in the model card and `config.json`" is acceptable for the language list. The token-count table should name the tokeniser and the data.

Marking anchors. Derivation (2): part a 1, part b 1. Implementation (4): encoder and invariance test 1, the seed table 2, the assertion 1. Investigation (4): model facts with sources 1, language list 1, token-count table 1, what it means for length and cost 1. Give no marks for numbers that do not appear in an output or a cited source.

## Quiz 2 key

1. B. 2. B. 3. B. 4. C.

5. a. $e^2/(e^2+1)=0.88$ and 0.12. b. Row 0 [1, 0]; row 1 [0.5, 0.5]. c. Row 0 sums to 0.88: the weight on the future key is removed but the rest is not renormalised, so the output's scale depends on the position.

6. a. $-(\ln0.25+\ln0.125)/2=(1.386+2.079)/2=1.733$ nats. b. $(0.693+1.386+0.693+2.079)/4=1.213$ nats. c. An encoder with a classification head, such as AfroXLM-R or XLM-R: the output is a label, 2,000 examples are enough to fine-tune one, and both models list Hausa. Accept any encoder whose language list includes Hausa, with a reason.
