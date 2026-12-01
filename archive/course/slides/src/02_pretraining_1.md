type: title
title: Pretraining I: the Transformer in brief, transfer learning, encoders and BERT
subtitle: Day 2 · Week 1
footer: Shamsuddeen Hassan Muhammad and Idris Abdulmumin | AIMS 2026

---
type: big
title: Two models have the same size and the same text. One reads left to right, one reads both ways. Which one can write?

Notes: Take answers for one minute. Only the left-to-right one. A model that has already seen the word after the gap has no next-word distribution to sample from. By the end of today the class can say why, and what the both-ways model is for instead.

---
title: Today
subtitle: Yesterday was the course. Today is the first mechanism.

| Minutes | Activity |
|---|---|
| 0–20 | Reading quiz on the two African NLP papers, closed book |
| 20–65 | Part 1 the Transformer in brief · Part 2 transfer learning · Part 3 three architectures · Part 4 BERT |
| 65–70 | Break |
| 70–110 | Lab: one decoder block, the shifted loss, masked language modelling |
| 110–120 | Discussion and exit ticket |

- Day 3 fills the decoder with weights: data, scale, decoding. Days 4 and 5 adapt it. Day 5 is the baseline deadline.
- Team addendum on your task card is due tomorrow.

Notes: Collect the reading quiz before the slides start. Students who need the basics have two optional modules: x2 (RNNs and the full Transformer day) and x3 (n-grams, classification, word vectors). Say so once here and once on slide 18.

---
title: Where today sits
subtitle: Three weeks, one shared-task paper

| Days | What we do | What your team does |
|---|---|---|
| **2** | **The block in brief; pretrain then adapt; encoders and BERT** | Name your baseline's architecture |
| 3 | Decoder LLMs, data, scaling laws, decoding | Read your model's configuration and licence |
| 4, 5 | Prompting, instruction tuning, fine-tuning and LoRA | Run the organisers' baseline by day 5 |
| 6, 7 | Alignment; multilingual and African-language data | One improvement by day 10 |
| 8 to 11 | Images, vision-language models, speech | Freeze the plan on day 12 |
| 12 to 15 | Evaluation, steering, video, the paper | Paper, package and defence on day 15 |

Notes: Keep this to one minute. Every session feeds the system the team submits.

---
type: section
title: Part 1: The Transformer in brief
subtitle: Ten slides on the block that everything today is built from

---
title: A model predicts the next token, and someone chose what a token is

$$
p(x_{1:T}) = \prod_{t=1}^{T} p(x_t \mid x_{<t})
$$

- The chain rule is exact. The model only has to supply each factor.
- A **token** is a learned piece of text. Byte-pair encoding merges the most frequent pair of symbols, again and again, until the vocabulary is full.
- Frequent words become one token. Rare words and languages with little training text fall back to small pieces: Hausa and Swahili cost more tokens per word than English with the same tokeniser.
- Report token counts with the tokeniser, language and domain named. A high count is a cost, not a measure of difficulty.

Notes: You fine-tuned such a model in the DeepMind path. Tokens, perplexity and bits per byte are in optional module x3 for anyone who wants the full derivation. Petrov et al. 2023 measured up to 15 times more tokens for the same text across languages.

---
title: The residual stream is a running sum
subtitle: The pre-norm decoder block
layout: split

$$
H = X + \mathrm{Attention}(\mathrm{Norm}(X))
$$
$$
Y = H + \mathrm{MLP}(\mathrm{Norm}(H))
$$

- X has one row per token: shape (T, d)
- Attention moves information **between** positions. The MLP works on each position alone.
- Each sublayer reads a normalised copy and **adds** its result to the stream
- After the last block: one more Norm, then a d × V matrix gives the logits
- Day 13 stops between two blocks, reads this stream and writes a changed one back

![](figures/02_block.png)

Notes: Draw one horizontal line for the stream and hang the attention and MLP boxes under it, each with an arrow down and an arrow back up into a plus sign. Keep the drawing on the board; days 5 (LoRA) and 13 (steering) point at it.

---
title: Attention is a weighted average chosen by content
subtitle: One head, one sequence

$$
Q = XW_Q \qquad K = XW_K \qquad V = XW_V
$$
$$
A = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) \qquad O = AV
$$

- Row i of QKᵀ scores every key against query i
- The softmax runs along each row, so each row of A sums to 1
- Row i of O is an average of the value rows, weighted by row i of A
- M is the mask: 0 where attention is allowed, −∞ where it is forbidden

Notes: Say "query asks, key advertises, value is what gets copied". Then drop the metaphor and stay with the matrices.

---
title: Worked example: two tokens, scores and weights
layout: split

Take Q = K = [[2, 0], [1, 1]] and V = [[1, 0], [0, 2]], so d_k = 2.

| Step | Row 0 | Row 1 |
|---|---|---|
| QKᵀ | [4, 2] | [2, 2] |
| Divide by √2 | [2.83, 1.41] | [1.41, 1.41] |
| Softmax, no mask | [0.80, 0.20] | [0.50, 0.50] |

- Row 0: the scores differ by 1.41 and e^1.41 = 4.11, so the weights are 4.11/5.11 = 0.804 and 0.196
- Row 1 scores both keys the same, so it splits its weight evenly
- Lab section 1 checks every number

![](figures/02_worked.png)

Notes: Let the class compute the four dot products before showing the table. A common slip is to exponentiate the raw scores: e^4 against e^2 gives 0.88 and 0.12.

---
title: Worked example: the output, with and without the mask

| Step | Row 0 | Row 1 |
|---|---|---|
| O = AV, no mask | 0.80·[1, 0] + 0.20·[0, 2] = [0.80, 0.39] | [0.50, 1.00] |
| Scores + M, causal | [2.83, −∞] | [1.41, 1.41] |
| Softmax, causal | [1, 0] | [0.50, 0.50] |
| O = AV, causal | [1, 0] | [0.50, 1.00] |

- Each output row is a point between the value rows, pulled towards the keys it scored highly
- The mask changes row 0 only: position 0 may not see position 1. Row 1 is the last position and sees everything.
- Attention can only mix what the values hold. The MLP after it makes new features out of the mix.

Notes: Ask what row 0 would be if the mask were applied after the softmax by zeroing: [0.80, 0] and a row summing to 0.80. The mask goes in before the softmax.

---
title: The causal mask goes in before the softmax
layout: split

- Set forbidden scores to −∞, then take the softmax: the allowed weights sum to 1 on their own
- Row 0 is always [1, 0, 0, …]: the first token can attend only to itself
- Zeroing weights **after** the softmax leaves rows that sum to less than 1, and early rows shrink the most
- A padding mask hides keys that are padding tokens; it is a second mask, (B, 1, 1, T), and the loss must skip padded positions too
- Subtract the row maximum before exponentiating to avoid overflow

![](figures/02_attention.png)

Notes: The figure is the attention matrix of the lab's random block: six tokens, seed 42. A common bug is to apply the padding mask and forget the causal one, or the reverse. The lab's test builds both.

---
title: Two masks, two jobs

| | Causal mask | Padding mask |
|---|---|---|
| Hides | Keys after the query | Keys that are padding tokens |
| Shape | (T, T), the same for every sequence | (B, 1, 1, T), one per sequence |
| Why | Position t must not read tokens it will predict | Short sequences are padded to the batch length |

```
causal  = np.tril(np.ones((T, T), dtype=bool))       # (T, T)
not_pad = np.arange(T)[None, :] < lengths[:, None]   # (B, T)
allowed = causal & not_pad[:, None, None, :]         # (B, 1, T, T)
scores  = np.where(allowed, scores, -np.inf)
```

- An encoder keeps the padding mask and drops the causal one. That single change is Part 3.

Notes: The lab's test cell for multi_head_attention builds both masks. Also remove padded positions from the loss; the mask does not do that for you.

---
title: Why divide by the square root of the head width?
layout: split

- Suppose the entries of q and k are independent with mean 0 and variance 1
- Then q·k is a sum of d_k terms and has variance d_k
- Wide heads give large scores, and a softmax of large scores puts all its weight on one key
- A saturated softmax passes almost no gradient
- Dividing by √d_k brings the variance back to 1 at every width

![](figures/02_scaling.png)

Notes: The figure draws 500 random queries and 16 random keys at each width, seed 42. Without scaling the largest weight climbs from 0.43 at width 4 to 0.95 at width 1,024. With scaling it stays near 0.24.

---
title: Trace the shapes from token IDs to logits

| Step | Operation | Shape |
|---|---|---|
| Token IDs | | (B, T) |
| Embed | look up rows of a V × d table | (B, T, d) |
| Project | X W_Q, X W_K, X W_V | (B, T, d) each |
| Split heads | reshape, then swap two axes | (B, H, T, d/H) |
| Scores | Q Kᵀ / √(d/H), add mask | (B, H, T, T) |
| Mix | softmax, then A V | (B, H, T, d/H) |
| Merge heads | swap back, reshape, × W_O | (B, T, d) |
| MLP | d → d_ff → d | (B, T, d) |
| Logits | Norm, then × a d × V matrix | (B, T, V) |

- Heads are a reshape: the same three matrices cut into H slices. Memory for the scores grows with T².

Notes: Ask the class for each shape before revealing the row. With B = 2, T = 6, d = 8, H = 4 the scores are (2, 4, 6, 6), which is what the lab prints. You write the split-and-merge in the lab; assert the shape after every line.

---
title: Count the parameters of one block
subtitle: GPT-2 small: d = 768, d_ff = 3,072, biases everywhere
layout: split

- Attention: four d × d matrices and four biases, 4d² + 4d = **2,362,368**
- MLP: d × d_ff and d_ff × d with biases, **4,722,432**
- Two LayerNorms: 2 × 2d = **3,072**
- One block: **7,087,872**. Twelve blocks, the token and position tables and a final norm: 124,439,808, the "124M" of GPT-2 small.
- The number of heads does not appear. The MLP is two thirds of the block; day 5's LoRA usually adapts the smaller part.
- Read d, d_ff, layers and vocabulary from a model's `config.json` and you can count any model before you download it

![](figures/02_params.png)

Notes: 768² = 589,824. Llama-3.1-8B has d = 4,096, 32 query heads, 8 key-value heads and MLP width 14,336: one block is 218,112,000 and the model 8.03 billion. The optional x2 module counts it line by line.

---
title: Teacher forcing trains every position in one pass
subtitle: Inputs are the sequence. Targets are the sequence shifted by one.

| Position | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Input | `<bos>` | Darasa | linaanza | leo |
| The model may read | `<bos>` | `<bos>` Darasa | `<bos>` Darasa linaanza | all four |
| Target | Darasa | linaanza | leo | `<eos>` |

- The causal mask gives position t its prefix and nothing more
- So one forward pass yields T training examples, and none of them sees its answer
- The loss is the mean of −log p(target) over positions, with padding left out
- An untrained model should start near ln V. A first loss far below that means a leak.

Notes: "Darasa linaanza leo" is Swahili for the class starts today, shown as whole words for readability. In the lab the first loss is 2.77 against ln 12 = 2.48.

---
title: Generation adds one token at a time
layout: split

- Run the model on the prompt and take the logits at the **last** position
- Choose a token from them. Day 3 covers how: greedy, temperature, top-p.
- Append it and run again
- The keys and values of earlier positions do not change, because of the causal mask, so store them: the **key-value cache**
- Training is parallel over positions. Generation is a loop. That is why generating is slow.
- The causal-invariance test: change the tokens from position t on and the earlier logits must not move at all. It needs no weights and no labels.

![](figures/02_leak.png)

Notes: The figure is lab section 1: with the mask the largest change in earlier logits is exactly 0 at every cut; without it the early logits move by 0.08 to 0.44 in a random model. Run the test on every decoder you write or modify.

---
title: This block is the unit of everything that follows
subtitle: What changes from here on is the mask, the objective and the data

| Session | Same block, different... |
|---|---|
| Today, Part 3 | Mask and objective: encoder, decoder, encoder-decoder |
| Day 3 | Data and size: what the weights learn and what it costs |
| Days 4, 5 | What is added to the weights: a prompt, a few examples, a low-rank update |
| Day 6 | What the loss rewards: preferences, not just prediction |
| Days 8 to 10 | What goes in the stream: image patches, audio frames |
| Day 13 | Reading and editing the stream between blocks |

- Students who want the full derivation of the block, RNNs and attention: optional module x2. Tokens, n-grams and classifiers: module x3.

Notes: Say the two module names once more and move on. From here the deck assumes the block.

---
type: big
title: Check: by mistake your mask is all zeros. Training loss falls fast. How do you find out?

Notes: An additive mask of zeros blocks nothing, so every position reads its own target and the loss falls far below what the data allow. The loss curve looks like success. The invariance test fails at once. A second clue is generation: the model has learned to copy the next token, which is not there at inference, so samples are poor.

---
type: section
title: Part 2: Pretrain, then adapt
subtitle: Learn the language once, specialise many times

---
title: Computer vision did it first: ImageNet, then a few hundred flowers
subtitle: Transfer learning
layout: split

- A convolutional network such as ResNet is trained on ImageNet, millions of labelled photos
- The early layers learn edges, colours and textures. Every image task needs those.
- To classify flower species, keep the network and train it a little more on a few hundred photos per class
- The fine-tuned network beats one trained from scratch on the same few hundred photos
- The pretraining is expensive and done once. The fine-tuning is cheap and done many times.

![](figures/02_imagenet.png)

Notes: Ask: what is the ImageNet of text? The next two slides answer.

---
title: Teaching someone to cook jollof rice
subtitle: Why a model that already knows the basics learns a new task fast

| Person A: has never cooked | Person B: already cooks |
|---|---|
| Must first learn to boil water, cut onions, measure, control heat | Already chops, fries, follows a recipe, knows how flavours work |
| Then learn jollof on top of that | Needs only the recipe, the spices and the local style |
| Slow | Fast |

- Training a model from scratch on your task is teaching Person A. Transfer learning is hiring Person B.
- Pretraining is school: reading, writing, general knowledge. Fine-tuning is medical school: the specialism on top. Nobody relearns reading in medical school.

Notes: Both analogies are from the instructor's own deck. The 2017 Transformer was trained from scratch on sentence pairs; most languages have no such pairs, which is the gap the next slide closes.

---
title: Text has no ImageNet. It has a free label: the next word.
layout: split

- Unlabelled text is everywhere: Wikipedia, books, the web. Predicting the next word needs no annotator.
- A model that predicts the next word well has learned spelling, grammar and some facts. Those transfer.
- Text contains an enormous amount of knowledge. Pretraining on a lot of it is what gives language models their reach.
- The n-gram model did the same job by counting. A neural language model does it by learning to guess, and the guess carries over to tasks the counts never could.

![](figures/02_free_label.png)

Notes: Before 2018 most NLP systems were trained from scratch on each task's labels, and languages without labels were left out. The free label is what let the recipe reach every language with text.

---
title: ULMFiT: three stages, one objective twice
subtitle: Howard and Ruder, 2018
layout: split

![](figures/02_ulmfit.png)

| Stage | Objective | Data |
|---|---|---|
| 1 Pretrain | Predict the next word | General text, such as Wikipedia |
| 2 Continue pretraining | Predict the next word | Your domain or language |
| 3 Fine-tune | Predict the label | Your labelled examples, often a few hundred |

- Stages 1 and 2 are the same task on different text. Only stage 3 needs labels.
- ULMFiT used an LSTM. GPT and BERT, released months later in 2018, put the same recipe on the Transformer and set a new state of the art across the benchmarks.
- Stage 2 returns on day 3 as continued pretraining and on day 7 for African languages. Stage 3 is day 5.

Notes: The recipe is what mattered, not the architecture. Ask why it is called pretraining: the big run is the first stage, not the model's purpose, and "training" in NLP usage means the task stage.

---
title: Pretraining and fine-tuning, defined

| | Pretraining | Fine-tuning |
|---|---|---|
| Data | A large general corpus: books, Wikipedia, the web | A small task dataset: a few hundred to a few thousand labelled examples |
| Objective | Predict text from text | Predict the task's label or output |
| Learns | Grammar, vocabulary, how words relate, some facts | The task |
| Done | Once, by whoever can afford it | Many times, by anyone with a GPU |

- Calling both "training" hides which stage you mean. Say which.
- Nobody in this course pretrains a large model. Every team chooses one and adapts it.

Notes: From the instructor's deck, slides 19, 38 and 39. The choice of pretrained model is a choice of objective, data and size: Part 3 and day 3.

---
title: A word's vector should depend on its sentence
subtitle: ELMo (Peters et al., 2018): contextual representations

- Static embeddings gave every word one vector. "Cute" had the same vector in "a cute puppy", "a cute trick" and "a cute comment".
- Hear "goal" alone and you cannot tell a football goal from a life goal. Hear the sentence and you can.
- ELMo reads the whole sentence before deciding what each word means
- The same word gets a different vector in each sentence it appears in

Notes: Ask the class for a Hausa or Swahili word whose meaning changes with its neighbours. Module x3 covers word2vec and the static embeddings this replaces.

---
title: How ELMo builds a token's vector
subtitle: Two language models and a weighted sum
layout: split

- Step 1: a forward LSTM reads left to right. One hidden state per word.
- Step 2: a backward LSTM reads right to left. A second hidden state per word.
- Step 3: combine the two directions and the layers with learned weights. That is the word's vector.
- The input to both models is built from the characters of the word, so no word is out of vocabulary
- The Transformer models that followed keep the idea and drop the recurrence

![](figures/02_elmo.png)

Notes: ELMo is the bridge between static embeddings and BERT. It still reads one token at a time; Part 4's encoder reads all of them at once.

---
title: From pretrained vectors to pretrained models

| | Pretrained word vectors (2013 to 2017) | Pretrained models (2018 on) |
|---|---|---|
| What is reused | The first layer: one vector per word | Every layer, including the attention |
| The rest of the network | Random, trained on your labels | Already trained on text |
| Labels you need | Many | Few |
| Context | None: one vector per word | The whole sentence |

- Today everything is pretrained: the model arrives knowing most of what it needs about the language
- A language with little text still gets less of this, and that is day 7's problem

Notes: From the instructor's deck, slides 34 to 36. "This works unbelievably well" was the note on the original slide; the evidence is the benchmark jump of 2018.

---
type: section
title: Part 3: Three architectures
subtitle: One block, three masks, three objectives

---
title: Three architectures, three objectives

| Architecture | Attention | Trained to | Good at | Examples |
|---|---|---|---|---|
| Encoder | Both directions | Fill in masked tokens | Labels and vectors | BERT, XLM-R, AfroXLM-R |
| Decoder | Left to right only | Predict the next token | Generating text | GPT, Llama |
| Encoder-decoder | Encoder both ways, decoder left to right | Rebuild a corrupted text | Text from text: translation, summaries | T5, BART |

- All three are stacks of Part 1's block. The mask and the objective make the difference.
- Pick the one that matches what you need at the output: a label, a vector or a text

Notes: BERT is Devlin et al. 2018; T5 is Raffel et al. 2019; BART is Lewis et al. 2019. The Task 12 baseline is XLM-R plus ViT with concatenation, from the task card.

---
title: What position t may read, in each architecture
subtitle: "Darasa linaanza leo", three tokens

| Architecture | Position 1 (Darasa) reads | Position 2 (linaanza) reads | Position 3 (leo) reads |
|---|---|---|---|
| Encoder | all three | all three | all three |
| Decoder | Darasa | Darasa, linaanza | all three |
| Encoder-decoder | Encoder side: all three. Decoder side: its own prefix, plus every encoder state. | | |

- Same block, same weights shapes. The mask is a single line of code.
- The objective must fit the mask: what a position may read, it cannot be asked to predict

Notes: Draw the three 3×3 masks on the board side by side: all ones, lower triangle, and the two-block picture for the encoder-decoder.

---
title: An encoder cannot be trained to predict the next word
layout: split

- A language model predicts word t from words 1 to t − 1. The future must stay hidden.
- An encoder's attention runs both ways: every position sees every other position
- "I love `[next]` cake": if the model can see "cake" on the right, predicting it is no task. The answer leaks.
- So an encoder needs a different objective, one where the answer is hidden from both sides

![](figures/02_enc_dec_masks.png)

Notes: From the instructor's deck, slides 49 to 52. "Causal" means the present depends on the past only, as in physics. This answers the opening question.

---
title: Decoder: predict the next token, and only from the left
subtitle: GPT (Radford et al., 2018) and everything called an LLM since

- The causal mask hides every later position. Token t sees tokens 1 to t.
- That matches the chain rule, so the training text is its own label at every position
- Generation is the same computation one token at a time
- Prompting turns any task into a generation task: "Caption: ... Emotion:" and read the next token
- Day 3 is about these models: GPT-1 to GPT-3, Llama, the data, the scale

Notes: GPT, Claude, Llama, DeepSeek and Mistral are all decoders.

---
title: Encoder-decoder: read everything, then write
subtitle: T5 and BART
layout: split

- The encoder reads the input with attention in both directions. The decoder writes the output left to right, attending to the encoder's states.
- That second attention is Part 1's attention with queries from one sequence and keys from another: cross-attention
- Pretraining corrupts a text and asks for the original: T5 drops spans, BART shuffles and masks
- The shape fits translation, summarising and speech recognition: input and output are different texts of different lengths
- Two stacks cost more than one. Most large models today are decoders.

![](figures/02_enc_dec.png)

Notes: Day 11 returns to encoder-decoders for speech: Whisper is one over audio frames. mT5 is the multilingual T5.

---
title: When to use an encoder
subtitle: BERT, RoBERTa, XLM-R, AfroXLM-R

### Good for
- Classification: sentiment, hate speech, topic, emotion (Task 12, Task 9, AfriSenti)
- Tagging: named entities, parts of speech
- Vectors for similarity and retrieval; short extractive answers

### Not good for
- Writing text of any length, dialogue, translation
- Any task where the output is a sentence rather than a label

Notes: Full bidirectional context gives strong representations; the price is that it cannot generate.

---
title: When to use a decoder
subtitle: GPT, Llama, Mistral, Gemma, Qwen

### Good for
- Chat and dialogue, stories, code, step-by-step reasoning
- Instruction following, after the training of days 4 to 6
- Any task you can phrase as a prompt, including classification

### The cost
- Needs scale: a small decoder prompted zero-shot loses to a small fine-tuned encoder on labels
- Generation is slow: one forward pass per token

Notes: Task 7 and AfriGuard require a decoder; Task 6 scores free-text answers, so a decoder or a vision-language model built on one.

---
title: When to use an encoder-decoder
subtitle: T5, mT5, BART, the original Transformer

### Good for
- Translation, summarising, paraphrasing, simplification
- Data to text; generative question answering
- Any task where the input and output are different texts of different lengths

### The cost
- Two stacks: more weights and a more complex pretraining objective
- Fewer large open models than for decoders

Notes: Day 11's Whisper is an encoder-decoder over audio frames.

---
title: Which one for your task?

| You need at the output | Use | In this course |
|---|---|---|
| A label or a score for each text | Encoder with a classification head | Task 12 baseline: XLM-R on captions |
| A vector to compare or retrieve | Encoder, pooled | Retrieval in the optional module x1 |
| Free text, an answer, a refusal | Decoder, prompted or adapted | Task 7: Llama-3.1-8B. AfriGuard allows only generative models of at most 5B weights |
| Text from text | Encoder-decoder, or a decoder with a prompt | Translation, summaries |

- Tasks 9 and 12 are classification: an encoder is the cheap, strong start
- Task 6 and AfriGuard score generated text: a decoder, and day 3's decoding settings matter

Notes: The AfriGuard rule is on the task card: encoder-only models such as BERT, XLM-R and AfroXLMR are rejected. Task 7 ranks Llama-3.1-8B-Instruct and tiny-aya-global, both decoders.

---
type: big
title: Check: your task needs a yes or no answer in Swahili to a written question. Encoder or decoder, and why?

Notes: Either can work, and the answer depends on the output. If the system only has to choose yes or no, an encoder with a two-way head is cheaper and stronger at small size. If the output must be a written sentence, or the task forbids encoders as AfriGuard does, a decoder. Ask a Task 6 team: BERTScore F1 compares generated text, so they need a generator.

---
type: section
title: Part 4: BERT
subtitle: The encoder recipe, and the family it started

---
title: Why both directions help: fill the gap from either side

- "I love `[MASK]` cake": the left says a food is coming; the right says which kind. Together they narrow the answer.
- A left-to-right model answers from "I love" alone
- For a label task the whole sentence is already there. Reading it both ways costs nothing and gives a better vector per token.
- BERT, 2018, was the first encoder built from the Transformer block with this objective

Notes: From the instructor's deck, slides 46 to 48 and 53. Draw the sentence on the board with one token covered and ask the class to guess it from the left only, then from both sides.

---
title: BERT recipe 1: hide 15% of the tokens and predict them
subtitle: Masked language modelling
layout: split

- Pick 15% of the tokens in each sequence
- Of those: 80% become `[MASK]`, 10% a random token, 10% stay as they are
- The loss counts only the chosen positions. Both sides of each one are visible.
- "I went to the store" becomes "I went to the `[MASK]`", or "I pizza to the store", or stays as it is and must still be predicted

![](figures/02_mlm.png)

Notes: Devlin et al. 2018, section 3.1. The three examples are from the instructor's deck. The lab masks 15% of a sequence and compares the loss with the causal one.

---
title: Why 80, 10 and 10, and not 100% masks
layout: split

- `[MASK]` never appears at fine-tuning time. A model that only ever saw masks would meet a new input distribution when the masks disappear.
- The 10% random tokens teach the model that an unmasked token can be wrong, so it must read the context for every position, not only the masked ones
- The 10% unchanged tokens, still predicted, keep the representation of real tokens honest
- The objective is sometimes called denoising: recover the clean text from a corrupted copy. Denoising is a good general pretraining task.

![](figures/02_mask_counts.png)

Notes: Instructor's slide 55: self-supervised denoising. Ask what happens to the model's view of unmasked tokens if the random replacement is removed: it can trust them blindly.

---
title: BERT recipe 2: is sentence B the next sentence?
subtitle: Next-sentence prediction
layout: split

- Input: `[CLS]` sentence A `[SEP]` sentence B `[SEP]`
- Half the time B follows A in the corpus. Half the time B is a random sentence.
- The model predicts IsNext or NotNext from the `[CLS]` position
- "I enjoy reading books." then "I finished a novel yesterday." is IsNext. Then "The dog ran down the street." is NotNext.
- The aim: teach relations between sentences for question answering and inference

![](figures/02_nsp.png)

Notes: Instructor's slides 56 to 58. Two slides on, RoBERTa removes this objective and scores higher.

---
title: BERT recipe 3: the training run
subtitle: Devlin et al., 2018

| | BERT base | BERT large |
|---|---|---|
| Layers | 12 | 24 |
| Width | 768 | 1,024 |
| Weights | 110 million | 340 million |

- Data: BooksCorpus and English Wikipedia, 3.3 billion words, about 16 GB of text
- Trained on the two objectives together, then fine-tuned once per task with a small added layer
- BERT base has the same width as the GPT-2 block counted in Part 1

Notes: Sizes and the 3.3 billion words are from the BERT paper; the 16 GB figure is how the RoBERTa paper describes the same data.

---
title: Fine-tuning BERT: one small layer per task

| Task | What is read | Added layer |
|---|---|---|
| Sentence classification | The `[CLS]` vector | One linear layer to the labels |
| Sentence pair: inference, similarity | The `[CLS]` vector of A `[SEP]` B | One linear layer |
| Tagging: named entities | Every token's vector | One linear layer per token |
| Extractive question answering | Every token's vector | Two scores per token: start and end |

- All weights are updated, with a small learning rate, for a few passes over the labelled data
- The pretrained weights do almost all of the work. Day 5 shows how to update far fewer of them.

Notes: ULMFiT's stage 3 on a Transformer. The Task 12 text-only baseline is exactly row 1 with XLM-R.

---
title: BERT: evaluation, and what kind of model it is
layout: split

- At release it set the best score on eleven benchmarks: sentence classification, inference, question answering, tagging
- The gains were largest where sentence pairs matter: question answering and inference, the job next-sentence prediction was meant for
- It is a text **understanding** model: it reads and labels. It does not write.

![](figures/02_heads.png)

Notes: Instructor's slide 61. "BERT is a language model, so it can generate" is the commonest confusion of the day; it has no next-token distribution to sample from.

---
title: Encoders: strengths and limits

| Strengths | Limits |
|---|---|
| Rich bidirectional vectors for every token | No decoder: cannot write long text |
| Classification, named entities, similarity, extractive answers | The masked objective is not how text is produced |
| Small and cheap: base models fit one GPU | A gradient at only 15% of positions per pass |
| One added layer per task | `[MASK]` at pretraining, never at fine-tuning |

- For a label task in a language the encoder saw, it is still the cheap, strong baseline
- For any task whose output is text, use a decoder: day 3

Notes: Instructor's slides 65 and 66.

---
title: RoBERTa: drop a recipe step and train longer
subtitle: Liu et al., 2019

- Same architecture as BERT. Four changes to the recipe.
- Drop next-sentence prediction: scores went up, so the second objective was not needed
- Train longer, on more text (160 GB against 16), with larger batches
- Change the masks every pass rather than fixing them once: dynamic masking
- The lesson that carried over: the recipe and the data matter as much as the architecture

Notes: The 160 GB is from the RoBERTa paper. Ask which of the four changes a team with one GPU can copy: dynamic masking, and the lesson about data.

---
title: The BERT family

| Model | Change from BERT | Why it matters here |
|---|---|---|
| RoBERTa (2019) | Drops next-sentence prediction, trains longer on more text | Scored higher: the second objective was not needed |
| DistilBERT (2019) | Half the layers, trained to copy BERT's outputs | Fits a small GPU |
| XLM-R (2019) | Trained on 100 languages, from filtered Common Crawl | The Task 12 baseline encoder |
| AfriBERTa (2021) | Pretrained from scratch on African-language text only | Far less text than BERT, still useful |
| AfroXLM-R (2022) | XLM-R continued on 17 African languages | ULMFiT's stage 2, applied to languages |

- Each row changes one thing: the objective, the size, the languages or the data

Notes: The one-line descriptions are from the papers' abstracts: XLM-R trained on more than two terabytes of filtered CommonCrawl in 100 languages; AfroXLM-R continued it on 17 African languages and three others widely spoken in Africa. No scores from memory: day 7 compares the encoders on Task 12 languages.

---
title: Encoders that have seen African languages

### XLM-R (Conneau et al., 2019)
- A masked language model trained on one hundred languages from more than two terabytes of filtered CommonCrawl text

### AfroXLM-R (Alabi et al., 2022)
- XLM-R after more pretraining on text in 17 of the most-resourced African languages and three other languages widely spoken in Africa. ULMFiT's stage 2.

### AfriBERTa (Ogueji et al., 2021)
- An encoder pretrained from scratch on African-language text only, with far less text than BERT, still useful

- Check each model's language list for your language first. A language the encoder never saw is cut into many small pieces.

Notes: Facts are the ones in the day-7 materials and the papers' abstracts. Day 7 compares these encoders on Task 12 languages; nothing is scored from memory here.

---
title: The lab's numbers: what the right neighbour is worth
subtitle: Lab section 3, a bigram model on "the class opens today"
layout: split

| Context at a hidden position | Loss (nats) |
|---|---|
| Left neighbour only, as a causal model would have it | 1.343 |
| Both neighbours visible | 0.718 |

- Seeing the right neighbour almost halves the loss at the hidden positions
- That is what a bidirectional encoder buys, and why it gives better vectors for a label task
- The both-sides prediction is Bayes' rule on the bigram chain: p(x given left) times p(right given x), normalised

![](figures/02_lab_losses.png)

Notes: Numbers from notebook section 3, seed 42. Derive the both-sides rule on the board: the hidden character must explain both its left and right transitions.

---
title: The price: a gradient at 15% of the positions
subtitle: Causal versus masked, same sequence
layout: split

| Objective | Positions with a loss | Loss (nats) |
|---|---|---|
| Causal, left to right | All 22 | 1.062 |
| Masked, both sides visible | 3 of 21 | 0.718 |

- A causal pass trains every position of every sequence
- A masked pass trains 15% of them, so the encoder must see each text several times before every position has been a target
- The two losses are not comparable: different positions, different information. Compare each model on the task metric.

![](figures/02_passes.png)

Notes: Both numbers from notebook section 3. The lower masked loss does not make the encoder the better language model; it answers an easier question at fewer positions. The curve is 1 − 0.85ⁿ: the share of positions chosen at least once in n passes, if the masks are drawn afresh each pass as in RoBERTa's dynamic masking. After 5 passes 56%, after 14 passes 90%.

---
type: big
title: Check: a team fine-tunes BERT to write Swahili news summaries. What goes wrong, and what should they use?

Notes: BERT has no decoder and was never trained to produce the next token, so it cannot write a summary; at best they bolt a decoder on and train it from scratch on little data. Use an encoder-decoder (mT5) or a decoder prompted or fine-tuned for summarising, and check the model's language list for Swahili.

---
title: Where this leaves your team today

- Name the architecture of your task's baseline model: encoder, decoder or encoder-decoder, and its pretraining objective
- Find its tokeniser's language list and count tokens per word on a sample of your data
- Task 7 teams: your Llama weights request from day 1 should have cleared. Check.
- Tomorrow: where the weights of a decoder come from, what the text was, what it cost, and how logits become text
- Day 5: the organisers' baseline, run and scored with the official scorer

Notes: The exercise sheet's investigation asks for these three facts with sources. Teams without a GPU should pair now for the baseline run.

---
type: big
title: You have 200 million tokens of Swahili and one GPU for a day. Do you pretrain an encoder from scratch, or continue XLM-R?

Notes: Continue XLM-R. 200 million tokens is a tiny pretraining set; a multilingual encoder already has the shared structure and ULMFiT's stage 2 spends the tokens on moving it towards Swahili. That is how AfroXLM-R was made. Day 3 puts a number on the budget with 6ND.

---
title: Lab: 40 minutes

- Open `course/tutorials/02_pretraining_1.ipynb`. NumPy only, random weights.
- Section 1, together: one decoder block with every shape printed, the two-token example checked against the board, the causal-invariance test
- Section 2, together: the shifted loss, and why it starts near ln V
- Section 3, together: train a bigram model, mask 15% of a sentence, compare the loss from the left with the loss from both sides
- Section 4, in pairs: write two functions until the tests pass
  - `multi_head_attention` with a shape assertion on every tensor
  - `masked_lm_loss(logits, targets, mask)`
- Teams: find `config.json` for the model you plan to use and read off d, layers, heads and the vocabulary

---
title: Readings

### Before the next session (20 minutes)
- Devlin et al., 2019. BERT. Sections 1 and 3: the masked objective and the 80/10/10 recipe.

### The recipe
- Howard and Ruder, 2018. ULMFiT. The three stages.
- Peters et al., 2018. Deep Contextualized Word Representations. ELMo.
- Liu et al., 2019. RoBERTa. What happened without next-sentence prediction.

### The block
- Vaswani et al., 2017. Attention Is All You Need. Sections 3.1 to 3.3.
- Jurafsky and Martin, chapter 9 (the Transformer) and chapter 11 (masked language models). Links are in the lecture notes.

---
title: Exit ticket

Write three lines and hand them in.

- The architecture and pretraining objective of your task's baseline model
- The shape of the attention scores for B = 4, T = 10, H = 2
- One task from your own work for which an encoder is the wrong choice, and why

Quiz 2 opens the next session: six questions, ten minutes.
