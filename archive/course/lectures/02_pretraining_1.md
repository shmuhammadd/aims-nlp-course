# Lecture 02 — Pretraining I: the Transformer in brief, transfer learning, encoders, decoders and BERT

[Course home](../../README.md) · Week 1, day 2 · 120 minutes · [Slides](../slides/02_pretraining_1.pptx) · [Notebook](../tutorials/02_pretraining_1.ipynb) · [Exercises](../exercises/02_pretraining_1.md) · [Quiz](../quizzes/02_pretraining_1.md)

## Learning outcomes

- Trace the shapes through one decoder block, compute attention for two tokens by hand, and test a block for causal leaks.
- Explain the pretrain-then-adapt recipe and ULMFiT's three stages, and say what contextual vectors added to static ones.
- Choose an encoder, a decoder or an encoder-decoder from what a task needs at the output, and say why an encoder cannot be trained to predict the next token.
- State BERT's masked-language-modelling recipe and next-sentence prediction, and compute a masked loss over the hidden positions only.

## Session plan

| Minutes | Activity |
|---|---|
| 0–20 | [Reading quiz](../slides/Quiz/reading_quiz_africanlp.md) on the two African NLP papers, closed book. Collect it before the slides. |
| 20–32 | Slides 1–19: the Transformer in brief. Tokens, the residual stream, attention, the two-token worked example (9–10) on the board, the masks, shapes, the parameter count, teacher forcing, generation; check question (19) |
| 32–42 | Slides 20–28: pretrain, then adapt. ImageNet, the jollof analogy (22), the free label, ULMFiT, ELMo |
| 42–52 | Slides 29–39: three architectures. What each position may read (31), why an encoder cannot predict the next token (32), when to use each, which one for your task (38); check question (39) |
| 52–65 | Slides 40–54: BERT. The masking recipe (42–43), next-sentence prediction, the training run, fine-tuning, RoBERTa, the family and the African encoders, the lab's two losses (52–53); check question (54) |
| 65–70 | Break |
| 70–110 | [Notebook 2](../tutorials/02_pretraining_1.ipynb): sections 1–3 together, section 4 in pairs |
| 110–115 | Slides 55–56: what each team does today, then the 200-million-token question |
| 115–120 | Slides 57–59 and the exit ticket |

The class has done the DeepMind path, so Part 1 is a recap at speed. If the reading quiz shows students who have not met attention or tokenisation, point them to the optional modules [x2](x2_rnn_transformer.md) (RNNs and the full Transformer day) and [x3](x3_lm_classification.md) (n-grams, classification, word vectors).

## Teaching notes

### The block in ten slides
A language model factorises $p(x_{1:T})=\prod_t p(x_t\mid x_{<t})$ over tokens, and a token is a learned piece of text: byte-pair encoding merges the most frequent pair of symbols until the vocabulary is full. Text in languages with little training data falls back to small pieces, so the same sentence costs more tokens in Hausa or Swahili than in English. Report token counts with the tokeniser named; a high count is a cost, not a measure of difficulty.

The pre-norm decoder block is $H=X+\mathrm{Attention}(\mathrm{Norm}(X))$ and $Y=H+\mathrm{MLP}(\mathrm{Norm}(H))$. The stream $X$ has one row per token. Attention moves information between positions and the MLP works on each position alone; each sublayer adds its result to the stream. Attention is $\mathrm{softmax}(QK^\top/\sqrt{d_k}+M)V$: each row of weights sums to 1 and each output row is a weighted average of the value rows. The mask $M$ is 0 where attention is allowed and $-\infty$ where it is forbidden, and it goes in before the softmax. Dividing by $\sqrt{d_k}$ keeps the variance of the scores at 1 whatever the head width, so the softmax does not saturate.

The shapes run (B, T) → (B, T, d) → (B, H, T, d/H) for the heads → (B, H, T, T) for the scores → (B, T, V) for the logits. Heads are a reshape of the same three matrices. One GPT-2 small block has $4d^2+4d=2{,}362{,}368$ attention parameters, $4{,}722{,}432$ in the MLP and $3{,}072$ in two LayerNorms: $7{,}087{,}872$. Twelve blocks and the embedding tables give 124,439,808.

Teacher forcing shifts the targets by one, so one forward pass gives $T$ training examples and none sees its answer. An untrained model should start near $\ln V$. Generation runs one token at a time and caches earlier keys and values. The causal-invariance test changes the tokens from position $t$ on and checks that earlier logits do not move: it needs no trained weights and no labels.

### Pretrain once, adapt many times
Computer vision trained on ImageNet, then fine-tuned on a few hundred photos per class. Text had no ImageNet, but it had a free label: the next word. ULMFiT (Howard and Ruder, 2018) made the recipe work for text in three stages: pretrain a language model on general text, continue it on the target domain, fine-tune it with a classification head. Stage 2 returns on day 3 and on day 7 for African languages; stage 3 is day 5. GPT and BERT put the same recipe on the Transformer months later.

The instructor's analogies carry the idea. Teaching someone who has never cooked to make jollof rice means first teaching them to boil, cut and fry; someone who already cooks needs only the recipe. Pretraining is school, fine-tuning is medical school, and nobody relearns reading in medical school.

ELMo (Peters et al., 2018) gave each word a vector that depends on its sentence by combining a forward and a backward LSTM language model. Static embeddings gave "cute" one vector in "a cute puppy" and "a cute trick"; ELMo gives one per sentence. The Transformer models that followed kept the idea and dropped the recurrence.

### Three architectures
All three are stacks of the same block. An **encoder** attends in both directions and is trained to fill in masked tokens. A **decoder** attends to the left only and is trained to predict the next token. An **encoder-decoder** reads the input both ways and writes the output left to right with cross-attention, and is pretrained to rebuild a corrupted text (T5 drops spans; BART shuffles and masks). An encoder cannot be trained to predict the next token: in "I love [next] cake" it can already see the answer. Choose by what the task needs at the output: a label or a vector, an encoder; free text, a decoder; text from text, an encoder-decoder or a prompted decoder. The Task 12 text-only baseline is XLM-R with a classification head; Task 7 ranks Llama-3.1-8B-Instruct; AfriGuard rejects encoder-only models.

### BERT
BERT (Devlin et al., 2019) picks 15% of the tokens of each sequence; of those, 80% become `[MASK]`, 10% a random token and 10% stay as they are, and the loss counts only the chosen positions. `[MASK]` never appears at fine-tuning time, and the random tokens teach the model that an unmasked token can be wrong. BERT also trained on next-sentence prediction: given `[CLS]` A `[SEP]` B `[SEP]`, predict whether B followed A. RoBERTa (Liu et al., 2019) dropped it, trained longer on more text with dynamic masks, and scored higher. BERT base has 12 layers, width 768 and 110 million weights; BERT large 24 layers, width 1,024 and 340 million. Both were trained on BooksCorpus and English Wikipedia, 3.3 billion words. Fine-tuning adds one small layer per task and updates all weights.

XLM-R (Conneau et al., 2019) is a masked model trained on one hundred languages from more than two terabytes of filtered CommonCrawl text; AfroXLM-R (Alabi et al., 2022) continues it on 17 African languages and three others widely spoken in Africa, which is ULMFiT's stage 2; AfriBERTa (Ogueji et al., 2021) is pretrained from scratch on African-language text only. Check a model's language list before choosing it. Day 7 compares these encoders.

### What the lab shows about the two objectives
In the notebook a bigram model predicts a hidden character from its left neighbour at a loss of 1.343 nats, and from both neighbours, by Bayes' rule, at 0.718. Seeing both sides lowers the loss, which is what an encoder buys. The price is fewer gradient terms per pass: 3 of 22 positions against all 22 for the causal loss of 1.062. The two losses are not comparable.

## Worked example

Two tokens with $Q=K=[[2,0],[1,1]]$ and $V=[[1,0],[0,2]]$, so $d_k=2$.

| Step | Row 0 | Row 1 |
|---|---|---|
| $QK^\top$ | [4, 2] | [2, 2] |
| Divide by $\sqrt2$ | [2.83, 1.41] | [1.41, 1.41] |
| Softmax, no mask | [0.804, 0.196] | [0.5, 0.5] |
| Output, no mask | [0.804, 0.391] | [0.5, 1.0] |
| Softmax, causal mask | [1, 0] | [0.5, 0.5] |
| Output, causal mask | [1, 0] | [0.5, 1.0] |

The scores in row 0 differ by 1.414 and $e^{1.414}=4.11$, so the weights are $4.11/5.11=0.804$ and $0.196$. The causal mask changes row 0 only.

**A masked loss.** A sequence has three hidden positions with target probabilities 0.5, 0.25 and 0.125 under the model. The masked loss is $-(\ln0.5+\ln0.25+\ln0.125)/3=(0.693+1.386+2.079)/3=1.386$ nats, whatever the model predicts at the other positions.

## Guided tutorial

**Question:** What does a block compute, and what does each objective pay the model for?

The notebook computes attention for two tokens and checks it against the board, runs one random pre-norm block with every shape printed, applies the causal-invariance test at every cut, and computes the shifted next-token loss (2.77 against $\ln12=2.48$). It then trains a character bigram model on four sentences, masks 3 of the 21 inner characters of a development sentence, and compares the loss from the left with the loss from both sides. Students write `multi_head_attention` and `masked_lm_loss` against tests. The weights of the block are random and the corpus is four authored sentences.

**Shared-task path:** each team names its baseline model's architecture and objective, finds its tokeniser's language list, and counts tokens per word on its own data.

**Real model:** the [extension guide](../extensions/README.md) lists scripts that load a production tokeniser and fine-tune a small encoder.

## Practical questions

1. Your task needs one label per caption. Why start from XLM-R rather than Llama-3.1-8B, and when would you switch?
2. The masked loss in the lab is lower than the causal loss. Does that make the encoder the better language model?
3. A colleague's decoder passes every unit test but the first training loss is 0.4 with a vocabulary of 32,000. What do you check first?

## After class

Complete the [exercise sheet](../exercises/02_pretraining_1.md) in 45–60 minutes. Read sections 1 and 3 of the BERT paper before the next session (20 minutes). [Quiz 2](../quizzes/02_pretraining_1.md) opens day 3.

## Readings

**Required**
- [BERT](https://arxiv.org/abs/1810.04805) (Devlin et al., 2019). Sections 1 and 3: the masked objective and the 80/10/10 recipe.

**The recipe**
- [Universal Language Model Fine-tuning](https://arxiv.org/abs/1801.06146) (Howard and Ruder, 2018). ULMFiT's three stages.
- [Deep Contextualized Word Representations](https://arxiv.org/abs/1802.05365) (Peters et al., 2018). ELMo.
- [RoBERTa](https://arxiv.org/abs/1907.11692) (Liu et al., 2019). Dropping next-sentence prediction and training longer.

**The block**
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017). Sections 3.1–3.3.
- [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/) (Jurafsky and Martin). The chapters on the Transformer and on masked language models.

**Going deeper**
- [T5](https://arxiv.org/abs/1910.10683) (Raffel et al., 2019) and [BART](https://arxiv.org/abs/1910.13461) (Lewis et al., 2019). The encoder-decoder objectives.
- [XLM-R](https://arxiv.org/abs/1911.02116) (Conneau et al., 2019), [AfriBERTa](https://aclanthology.org/2021.mrl-1.11/) (Ogueji et al., 2021) and [AfroXLM-R](https://arxiv.org/abs/2204.06487) (Alabi et al., 2022). Encoders for African languages; day 7 compares them.
- [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) (Petrov et al., 2023). Token counts across languages.
