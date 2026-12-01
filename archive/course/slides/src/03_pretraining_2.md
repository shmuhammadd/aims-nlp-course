type: title
title: Pretraining II: decoder LLMs, data, scale and decoding
subtitle: Day 3 · Week 1
footer: Shamsuddeen Hassan Muhammad and Idris Abdulmumin | AIMS 2026

---
type: big
title: One model, one prompt, two runs, two different answers. Which one is the model's answer?

Notes: Take answers for one minute. Neither is. The model gives a probability distribution over the next token, and a separate procedure turns it into text. Part 4 is about that procedure. Come back to this slide at the end.

---
title: Where today sits
subtitle: Yesterday: BERT and three architectures. Today: the decoder.

| Day | Question | Your task meets it when |
|---|---|---|
| 2 | What do encoders, decoders and encoder-decoders learn? | You pick an architecture for your output |
| **3** | **Where do a decoder's weights come from? How do logits become text?** | **You pick a pretrained model and a decoding setting** |
| 4 | How do prompting and instruction tuning make it useful? | You prompt the baseline |
| 5 | How do we adapt it cheaply? | You fine-tune the baseline with LoRA |

- Nobody pretrains a large model in this course. Every team **chooses** one.
- Tasks 6 and 7 and AfriGuard score generated text, so the decoding setting changes the score

Notes: Quiz 2 has just been sat. The choice of pretrained model is a choice of objective, data and size, which is Parts 1 to 3. The baseline is due on day 5.

---
type: section
title: Part 1: Decoder LLMs
subtitle: Predict the next token, and only from the left

---
title: A decoder predicts the next token from the tokens before it
subtitle: GPT, Claude, Llama, DeepSeek, Mistral: what most people mean by "LLM"
layout: split

- It takes a sequence of tokens and generates one output token at a time
- Each new token is appended to the input and the model runs again
- Left to right: causal, or autoregressive
- Training and use are the same computation. Training just checks every position at once.

![](figures/03_generate.png)

Notes: From your deck's slide 3. "Causal" means the present depends on the past only. Generation is a loop; training is one pass with a mask, which the next slide shows.

---
title: The causal mask makes the training text its own label
subtitle: Token t may attend to tokens 1 to t, and to nothing after
layout: split

- Token 1 sees only itself. Token 2 sees tokens 1 and 2. Token 3 sees tokens 1, 2 and 3.
- The mask is a lower triangle: every future position is blocked before the softmax
- So the target at position t is simply token t + 1 of the same text. No annotator is needed.
- This is the chain rule of day 2: p(w1 ... wT) is the product of p(wt given w1 ... wt−1)
- The model never sees the answer it is asked to predict

![](figures/03_causal_mask.png)

Notes: Your deck's slides 6 and 7. The figure is the 4 × 4 triangle for "Darasa linaanza leo saa"; each row's target is the next word. Ask what goes wrong if the mask is all ones: the model copies the next token and training loss collapses to zero with nothing learned.

---
title: What decoders are good at, and what they cost

### Strengths
- Long coherent text, dialogue, code, story continuation
- A simple objective that keeps working as models grow
- Any task can be phrased as a prompt, including classification

### Limits
- No right context, so weaker than an encoder of the same size on pure labelling until it is fine-tuned or prompted well
- Needs scale before it is strong. Generation costs one forward pass per token.

Notes: Your deck's slide 9. The "weaker on understanding" claim holds at equal size; a large decoder prompted well can beat a small encoder. Day 4 shows how far prompting goes.

---
title: GPT-1 to GPT-3: the same recipe, a thousand times larger

| Model | Year | Weights | What changed |
|---|---|---|---|
| GPT-1 | 2018 | 117 million | Pretrain a decoder, then fine-tune per task |
| GPT-2 | 2019 | 1.5 billion | Several tasks from a prompt, no fine-tuning |
| GPT-3 | 2020 | 175 billion | In-context learning: a few examples in the prompt |

- The architecture barely changed. Data and size grew.
- The model-size figure in Part 3 continues this table

Notes: Weights are from the three papers. GPT-1 was trained on BookCorpus; GPT-2 on WebText, pages linked from Reddit; GPT-3 on a filtered Common Crawl mix of about 300 billion tokens.

---
title: In-context learning: the weights do not change
subtitle: Brown et al., 2020
layout: split

- Write a few solved examples in the prompt, then the new input
- The model continues the pattern and answers. No gradient step is taken.
- Zero-shot: an instruction only. Few-shot: an instruction and k examples.
- GPT-3 showed it improves with model size. Small models barely do it.
- Day 4 builds on this: prompting, chain of thought, and why instruction tuning came next

![](figures/03_icl.png)

Notes: The figure's prompt is Hausa sentiment, written for the course: "I love this film", "The food was not tasty", "This phone is good", then the query "This book is interesting". Have a Hausa speaker check it before class. The term is from the GPT-3 paper. A caption-emotion prompt for Task 12 is the example to write on the board: three captions with their emotions, then the new caption and "Emotion:".

---
title: Closed models: reachable only through an API

| Model | Maker | What your deck notes |
|---|---|---|
| GPT-4, GPT-4o | OpenAI | The common "strong model" reference; tools through function calling; image input |
| Gemini | Google | Very long inputs in Pro 1.5, 1 to 10 million tokens; image and video input |
| Claude 3 | Anthropic | Context up to 200,000 tokens; image input |

- Weights, data and training details are not released
- Record the model name, version and date of every call. The same name can change behind the API.

Notes: Your deck's slides 76 to 79. These capabilities date fast; check the provider's page before quoting them in a paper.

---
title: Open families: the weights you can download

| Model | Maker | Weights | Data |
|---|---|---|---|
| Pythia | EleutherAI | 8 sizes, 70M to 12B, 154 checkpoints each | 300B tokens of The Pile |
| OLMo | AI2 | Open | 2.46T tokens of Dolma |
| Llama 2 | Meta | Open, Meta's licence | 2T tokens from "public sources" |
| Llama 3.1 | Meta | Open, Meta's licence | 15T multilingual tokens |
| Mistral, Mixtral | Mistral AI | Open | Not disclosed |
| Qwen | Alibaba | Open | 2 to 3T tokens, strong in English and Chinese |
| SmolLM | Hugging Face | 135M, 360M, 1.7B | Released mix |

Notes: All facts from your deck's slides 56 to 70. Mixtral has eight experts in each feed-forward layer. Qwen has a large vocabulary for multilingual text. Code models (StarCoder 2, CodeLlama, DeepSeek Coder) and maths models exist too; one line is enough.

---
title: They share one recipe
subtitle: Read any model card and you will find the same parts

- A decoder-only Transformer, as on day 2
- Rotary position embeddings (RoPE) and SwiGLU feed-forward layers
- RMSNorm or LayerNorm before each sublayer
- Context of 2,000 to 4,000 tokens in these versions; longer in later ones
- Learning rate around 3 × 10⁻⁴ for a 7B model, batches of 2 to 4 million tokens

Notes: From the "Arch" and "Train" lines of your deck's model slides. The point for students: the architecture is settled; the differences are data, size and post-training.

---
title: The causal objective rewards prediction, and only that

$$
L = -\frac{1}{N} \sum_{t} \log p_\theta(x_t \mid x_{<t})
$$

- N is the number of predicted tokens in the batch
- The model is paid for predicting its training text, with that text's gaps and errors
- A language with little text in the corpus contributes few terms to the sum
- Nothing in L mentions truth, instructions or safety. Days 4 to 6 add those.

Notes: This is the NLL of day 2 divided by N. Ask what happens to Hausa if it is 0.1% of the tokens: 0.1% of the gradient.

---
title: The gradient is prediction minus target
subtitle: The lab's model: one row of logits for each previous character
layout: split

$$
p_j = \mathrm{softmax}(W_{i,:})_j \qquad L = -\log p_y
$$
$$
\frac{\partial L}{\partial W_{i,j}} = p_j - 1[j = y]
$$

- i is the previous character, y the character that followed
- The target's logit is pushed up by 1 − p_y. Every other logit is pushed down by its own p_j.
- The row sums to zero: p sums to 1 and so does the one-hot target
- The same formula sits at the top of every language model. Backpropagation carries it down.

![](figures/03_gradient.png)

Notes: Derive it on the board: L = −z_y + log Σ exp(z_j), and the derivative of log-sum-exp is the softmax. The lab checks the formula against a finite difference. The figure is the row of the next slide: p = (0.5, 0.3, 0.2), target token 1.

---
title: Worked example, step 1: probabilities and gradient

One row has logits (ln 5, ln 3, ln 2). The next character was number 1. Learning rate 1.

| | Token 0 | Token 1 (target) | Token 2 |
|---|---|---|---|
| Logit | ln 5 = 1.609 | ln 3 = 1.099 | ln 2 = 0.693 |
| Probability p | 0.5 | 0.3 | 0.2 |
| Gradient p − target | 0.5 | −0.7 | 0.2 |

- Loss before the step: −ln 0.3 = 1.204
- The gradient row sums to 0.5 − 0.7 + 0.2 = 0

Notes: exp(ln 5) = 5, exp(ln 3) = 3, exp(ln 2) = 2, sum 10, so the probabilities are 0.5, 0.3, 0.2 by construction. Do this row on the board.

---
title: Worked example, step 2: new logits and new probabilities

Subtract the gradient from the logits, learning rate 1.

| | Token 0 | Token 1 (target) | Token 2 |
|---|---|---|---|
| New logit | 1.609 − 0.5 = 1.109 | 1.099 + 0.7 = 1.799 | 0.693 − 0.2 = 0.493 |
| exp | 3.03 | 6.04 | 1.64 |
| New probability | 0.283 | 0.564 | 0.153 |

- Loss after the step: −ln 0.564 = 0.573
- One example moved the target from 0.3 to 0.564. A thousand repeats would move it to nearly 1. That is memorisation.

Notes: The exponentials sum to 10.71. The last bullet sets up the held-out turn two slides on.

---
title: The loop: predict, subtract the target, step, check

```
for step in range(steps):
    p = softmax(W[x])                       # x: previous tokens
    p[np.arange(len(y)), y] -= 1            # prediction minus target
    grad = np.zeros_like(W)
    np.add.at(grad, x, p / len(y))          # sum over repeated contexts
    W -= lr * grad
    if step % every == 0:
        held = loss(W, dev_x, dev_y)        # no update on these
```

![](figures/03_train_loop.png)

Notes: np.add.at matters: with plain indexed assignment, pairs that share a previous character overwrite each other and only one gradient survives. Seed the initial weights and evaluate on documents the updates never touch.

---
title: Each document needs its own start and end
layout: split

- Shift inputs and targets by one, once, inside each document
- Give every document its own start and end symbol. A pair that runs across two documents teaches a transition no text contains.
- Two Swahili documents: "Darasa linaanza leo" and "Habari za asubuhi"
- Packed without boundaries, the model learns that "Habari" follows "leo"

![](figures/03_doc_boundary.png)

Notes: Notebook section 1 builds these document-bounded pairs. The two documents are written for the example; "Habari za asubuhi" is "good morning".

---
title: Training loss keeps falling. Held-out loss turns.
layout: split

- A small causal Transformer, 28,256 weights, trained on four sentences for 100 steps
- Training loss falls to 0.09
- Development loss is lowest at step 60, at 1.25, then rises to 1.41
- Keep the weights from the turn, not the last ones
- The checkpoint was chosen on development data, so report the final score on a test set

![](figures/03_curves.png)

Notes: The run is stored in course/validation/tiny_decoder_run.json and comes from extensions/train_tiny_decoder.py with seed 42. It is a toy corpus. In the lab the held-out loss goes from 2.42 at step 40 to 2.84 at step 400.

---
type: big
title: Check: a row's gradient is (0.2, 0.2, −0.4). Which token was the target, and what was its probability?

Notes: Token 2 was the target: it is the only negative entry. Its probability was 1 − 0.4 = 0.6, and the other two had 0.2 each. The row sums to zero, as it must.

---
type: section
title: Part 2: Data
subtitle: What goes in decides what comes out

---
title: Pretraining text comes from everywhere
layout: split

- Web pages, the largest share by far
- Books, Wikipedia, scientific papers, patents
- Code from public repositories
- Forum and question-and-answer sites
- More and more synthetic text written by other models

- The mix is a choice. Each source changes what the model knows and how it writes.
- GPT-3's mix, right: 60% filtered Common Crawl (Brown et al., 2020, Table 2.2)

![](figures/03_gpt3_mix.png)

Notes: Your deck's slide 22, "Pretraining can be massively diverse". The figure gives the weight of each source in GPT-3's training mix, from Table 2.2 of the paper; the shares add to 101% through rounding there.

---
title: Where the text comes from
subtitle: The corpora behind the open models

| Corpus | What it is |
|---|---|
| Common Crawl | A monthly web archive, 45.8% English. The raw material of the rest. |
| C4 | Common Crawl filtered and deduplicated, for T5 |
| BookCorpus | About 11,000 unpublished novels scraped from the web; GPT-1's data and half of BERT's |
| The Pile | 800 GB of mixed text and code, for Pythia |
| Dolma | 3 trillion tokens with a published filtering pipeline, for OLMo |
| FineWeb-Edu | Cleaned Common Crawl, keeping pages a classifier calls educational |

Notes: Your deck's slides 23 to 29 and 57 to 71. The Common Crawl English share is from the day-1 slide. BookCorpus: the paper reports 11,038 books.

---
title: BookCorpus: the books were never licensed

- Collected from a self-publishing website, free to read, not free to reuse
- Authors were not asked. Many books were copyrighted.
- It trained GPT-1 and, with Wikipedia, BERT
- Later audits found duplicates and books later removed by their authors
- The pattern repeats at every scale: data first, permission later

Notes: Your deck's slides 26 to 31 ("Fair use and concern", "Data is stolen everywhere"). The audit is Bandy and Vincent, 2021. Keep it factual: the point is provenance, not blame.

---
title: What raw web text looks like before filtering

```
Home | About | Contact | Login
Darasa linaanza leo saa tatu asubuhi.
Click here to subscribe! Click here to subscribe!
© 2024 All rights reserved. Privacy Policy
```

- Menus, buttons, cookie notices and copyright lines are most of a page
- The useful sentence is one line in four
- Every filter decides which line survives
- After extraction and deduplication, one line is left: `Darasa linaanza leo saa tatu asubuhi.`

Notes: An illustration written for the course, not a real page. Your deck's slide 32 shows a real data sample; use it if you prefer. The Swahili line says "the class starts today at nine in the morning".

---
title: Up close: how FineWeb was made
subtitle: More than 15 trillion tokens of English web text from Common Crawl
layout: split

- URL filtering
- Text extraction from HTML (Trafilatura)
- Language filter (fastText)
- Quality filtering
- MinHash deduplication
- Removing personal data

- FineWeb-Edu then keeps the pages an "educational" classifier scores high. The classifier learned from labels written by Llama-3-70B-Instruct.

![](figures/03_pipeline.png)

Notes: Your deck's slide 71, quoting the Hugging Face blog (Penedo et al., 2024). The figure puts what each step removes beside it; PII removal masks emails and IP addresses rather than dropping pages. Ask what an English-trained educational classifier does to a Hausa page: most likely it scores it low and drops it.

---
title: A mix you can count: SmolLM
subtitle: 135M to 1.7B weights, everything released

| Source | Tokens |
|---|---|
| Cosmopedia v2: synthetic textbooks and stories written by Mixtral | 28 billion |
| Python-Edu: educational code from The Stack | 4 billion |
| FineWeb-Edu, deduplicated | 220 billion |

- A small model trained on chosen text can beat a larger one trained on raw web text
- Synthetic text is now a pretraining source. It carries the writing model's habits.

Notes: Your deck's slide 70. Ask: whose textbooks did Mixtral imitate, and in which languages?

---
title: Every filter changes who is in the data

| Step | What it does | What it can break |
|---|---|---|
| Provenance and licence | Records where text came from and whether you may use it | Nothing. Skipping it breaks your paper. |
| Language identification | Routes text to a language | Short, code-switched or closely related text is mislabelled and lost |
| Quality filter | Drops text a classifier scores low | A filter tuned on English drops good text in other languages |
| Deduplication | Removes repeated documents | Near-duplicates survive exact matching |
| Contamination check | Removes evaluation items | Paraphrases and translations of test items survive |

Notes: Code-switching between Hausa and English, or Swahili and English, is ordinary on social media. A filter that keeps only confidently single-language text removes it. Lab section 5 runs an English-centred filter on six documents. Day 7 returns to this table.

---
title: Most of the web is English. What that means for Hausa.
layout: split

- Common Crawl is 45.8% English. Hausa, Yoruba and Swahili are each a small fraction of one per cent.
- A language's share of the tokens is its share of the gradient
- English-trained filters remove more of what little there is
- The model then spends more tokens on each Hausa word (day 2) and knows less about Hausa topics
- Count tokens per language and domain **before and after** each filter, and publish the table

![](figures/03_english_share.png)

Notes: The 45.8% figure is from the day-1 deck. The 0.1% bar is illustrative, not a measured share; at that width it cannot be seen. Do not quote a percentage for Hausa from memory; the Common Crawl statistics page lists languages by share and students can look it up for their own languages.

---
title: Contamination makes a model look better than it is

- If test documents are in the pretraining data, the model can score by recall
- A larger model can memorise more, so contamination can favour the larger of two models
- You cannot inspect the pretraining data of most models. You can still check:
  - whether the benchmark was public before the model's training cut-off
  - whether the model completes a test item from its first half
- Task 12 has a rule for this: annotations of the evaluation paintings from any other source, including the original ArtELingo release, may not be used

Notes: The Task 12 rule is on the task card. Lab section 5 counts shared character 8-grams between development and training text. Ask each team what the public sources of their task's evaluation items are.

---
title: The web is copyrighted. Training on it rests on fair use.

- Most text on the internet is copyrighted
- US fair use allows some uses: quoting a small amount, not harming the market, non-commercial purposes
- Model training today assumes fair use applies
- There are lawsuits, by authors, newspapers and image owners. The question is open.
- For you: read the licence of every dataset and model before you fine-tune or release

Notes: Your deck's slide 51. Fair use is a US doctrine; other countries differ. Do not give legal advice; give the habit of reading licences.

---
title: Licences, from most to least permissive

| Licence | What you may do |
|---|---|
| Public domain, CC0 | Anything |
| MIT, BSD | Very few restrictions |
| Apache, CC-BY | Use it; acknowledge the owner |
| GPL, CC-BY-SA | Acknowledge it and release derivatives under the same licence |
| CC-NC | No commercial use |
| Llama, OpenRAIL | The model's own conditions |
| No licence | All rights reserved; use only under fair use |

Notes: Your deck's slide 50. A dataset can carry one licence and the texts inside it others.

---
title: Why companies restrict access to their models

- Commercial: they want to earn money from the model
- Safety: a limited release can prevent some misuse
- Legal: training on copyrighted data is a grey area, and releasing the data invites a lawsuit
- The result: most strong models release weights or nothing, and rarely the data

Notes: Your deck's slide 52. Ask which of the three reasons applies to each model in the open-families table.

---
title: Open weights is not open data

| Model | Weights | Training data | Code and logs |
|---|---|---|---|
| Pythia | Open | The Pile, released | Released |
| OLMo | Open | Dolma, released | Released |
| SmolLM | Open | Released mix | Released |
| Llama 3.1 | Open, Meta's licence | Described only | Not released |
| Mistral | Open | Not disclosed | Not disclosed |
| GPT-4, Gemini, Claude | API only | Not disclosed | Not disclosed |

- Only released data can answer the contamination question. With closed data you can only test for it.

Notes: Pythia and OLMo are the fully open, reproducible models in your deck's bird's-eye view. They are the ones to use when a research question needs the data.

---
type: section
title: Part 3: Scale and cost
subtitle: What a run costs, and how to spend a budget

---
title: Compute: six operations per weight per token
layout: stack

$$
C \approx 6ND
$$

![](figures/03_compute.png)

- N = 100 million weights, D = 2 billion tokens: C = 1.2 × 10¹⁸. At a sustained 10 TFLOP/s that is 120,000 s, or 33.3 hours.

Notes: Two operations per weight for the forward pass and four for the backward pass. The estimate ignores attention over long contexts, embeddings, the optimiser and idle hardware. A device's peak rate is not its sustained rate.

---
title: GPT-3, estimated with the same formula
subtitle: Brown et al., 2020; your deck's slides 14 to 16
layout: split

- N = 175 billion weights, D = 300 billion tokens
- C = 6 × 1.75 × 10¹¹ × 3 × 10¹¹ = 3.15 × 10²³ operations
- At the worked example's 10 TFLOP/s: 3.15 × 10¹⁰ s, about 1,000 years on one device
- Spread over thousands of accelerators for weeks, at a cloud price in the millions of dollars
- Patterson et al. (2021) estimated its energy use and carbon footprint

![](figures/03_compute_models.png)

Notes: The figure computes 6ND for every run named in this part, from the sizes on these slides; the axis spans ten orders of magnitude. The GPT-3 paper reports about 3.14 × 10²³ training operations, so 6ND lands within 1%. Your deck's cost slides are images from Patterson et al.; show them here for the dollar and carbon figures. Day 5 returns to who can afford this.

---
title: What a real run costs
subtitle: The same formula at three scales

| Run | Weights N | Tokens D | 6ND |
|---|---|---|---|
| The worked example | 100 million | 2 billion | 1.2 × 10¹⁸ |
| Chinchilla | 70 billion | 1.4 trillion | 5.9 × 10²³ |
| Llama 3.1, 405B | 405 billion | 15 trillion | 3.6 × 10²⁵ |

- Llama 3.1's reported budget is 3.8 × 10²⁵ operations, almost 50 times Llama 2. The formula lands within 5%.
- Nobody in this course pretrains. Everyone chooses a model, and the choice is a choice of this budget.

Notes: The Llama 3.1 figures are from your deck's slide 64: 15T tokens, 3.8 × 10²⁵ FLOPs, "almost 50× Llama 2".

---
title: One GPU is not enough: training libraries
layout: split

- A 7B model's weights, gradients and optimiser state do not fit on one GPU
- Data parallelism: every GPU holds a copy and takes part of the batch
- Model parallelism: the layers or the matrices are split across GPUs
- **DeepSpeed** (Microsoft): splits optimiser state and gradients across GPUs; built into Hugging Face
- **Megatron-LM** (NVIDIA): splits each layer's matrices across GPUs

![](figures/03_parallelism.png)

Notes: Your deck's slides 41 to 43. The figure shows model parallelism two ways: tensor parallelism splits each matrix, pipeline parallelism gives each GPU a block of layers. The 32-layer split is an example. Students will not run these; they need to know why a model card says "trained on 2,048 GPUs" and what that buys.

---
title: Scaling laws: loss falls predictably with size and data
subtitle: Kaplan et al., 2020
layout: split

- Train many sizes on many amounts of data and plot the loss
- Each curve is a straight line on log axes: a power law
- So you can predict a larger run's loss before paying for it
- Sizes grew a thousandfold in two years because the prediction held
- The law predicts the loss of Part 1 and nothing else

![](figures/03_model_size.png)

Notes: The figure plots sizes named in this deck and yesterday's against their year, from each model's paper, on a log axis. Your deck's slide 45 puts it as: make the model bigger, give it more data and compute, and performance improves in a predictable way.
---
title: The question scaling laws answer
subtitle: Kaplan et al., 2020, equation 1.1
layout: split

- You have a fixed compute budget C
- You can spend it on more weights N or on more tokens D
- Which split gives the lowest loss?
- Kaplan et al. answered: mostly on weights
- Two years later Hoffmann et al. measured again and answered differently
- The figure: Kaplan's loss against weights, a straight line on log axes

![](figures/03_kaplan.png)

Notes: Your deck's slide 45 states the question this way. The figure draws L(N) = (N_c / N)^α with N_c = 8.8 × 10¹³ non-embedding weights and α = 0.076. Kaplan et al. measured up to about 1.5 billion weights; the dashed part is extrapolation, and the law must bend before the loss reaches the entropy of text. The next two slides give the corrected answer.

---
title: Chinchilla: a fixed budget buys weights or tokens
subtitle: Hoffmann et al., 2022
layout: split

$$
C = 6ND \quad \Rightarrow \quad D = \frac{C}{6N}
$$

- Fix the compute C. Every extra weight is paid for with fewer tokens.
- Hoffmann et al. trained 400 models and asked which split gives the lowest loss
- Their finding: grow weights and tokens in equal proportion, about 20 tokens per weight
- Earlier large models had used far fewer tokens per weight: too big, undertrained

![](figures/03_chinchilla.png)

Notes: The figure draws D = C / 6N for the Chinchilla budget and marks Gopher and Chinchilla on it. The 20-tokens rule was measured for one architecture and one kind of data; it is a finding, not a law.

---
title: Worked example: Gopher and Chinchilla, the same budget

| Model | Weights N | Tokens D | Tokens per weight | 6ND |
|---|---|---|---|---|
| Gopher | 280 billion | 300 billion | 1.1 | 5.0 × 10²³ |
| Chinchilla | 70 billion | 1.4 trillion | 20 | 5.9 × 10²³ |

- About the same compute. The smaller model, trained on more tokens, scored higher.
- A smaller model is also cheaper every time someone uses it

Notes: The 6ND column is computed here from the two published sizes. Ask why a company serving millions of users might train even further past 20 tokens per weight: inference cost.

---
title: For a low-resource language, the tokens run out first
layout: split

- At 20 tokens per weight, D tokens support a model of about D / 20 weights
- 200 million tokens of Swahili: about 10 million weights. Tiny.
- 15 trillion tokens of mostly English: Llama 3.1's scale
- So most African-language models start from a multilingual model and continue it
- The binding limit is text, not compute

![](figures/03_tokens_limit.png)

Notes: The 200 million figure is a round number for the exercise, not a measurement of Swahili on the web. Ask each team how much unlabelled text exists in their languages; day 7 shows how to find out.

---
title: Continued pretraining moves a model towards your text
layout: split

- Take a pretrained model and keep training it with the same objective on your domain or language
- It needs unlabelled text only, which a low-resource language may have when it lacks labels
- It can forget: scores on the original domains fall while the target score rises
- Report two numbers, one on the target and one on general text, before and after
- Estimate the cost with 6ND before you start. The exercise sheet does this for an 8-billion-weight model.

![](figures/03_continued.png)

Notes: Gururangan et al. 2020, Don't Stop Pretraining. This is ULMFiT's stage 2 from yesterday and the recipe behind AfroXLM-R. Day 5 covers cheaper adaptation with LoRA; day 7 covers language adaptation.

---
title: The Hugging Face ecosystem: where the pretrained models live

| Piece | What it gives you |
|---|---|
| The Hub | Weights, tokenisers and datasets by name, with a model card and a licence |
| `transformers` | Load a model and its tokeniser in two lines; `Trainer` for fine-tuning |
| `datasets` | Load and split data; AfriSenti is there |
| `peft` | LoRA adapters (day 5) |
| The NLP and LLM courses | Free, chapter by chapter, with notebooks |

- Read the model card before you load a model: languages, licence, training data
- Download weights before class. The room's network is the slowest part of every lab.

Notes: Your deck's slides 80 to 86. The Hub hosts over two million models. It also hosts the Task 12 baselines and the Llama weights that Task 7 teams requested on day 1.

---
type: big
title: Check: you have 8 GPU-hours and 200 million tokens of Swahili. Pretrain from scratch, or continue pretraining a multilingual model?

Notes: Continue pretraining. At 20 tokens per weight, 200 million tokens supports a 10-million-weight model from scratch, which is tiny. A multilingual model already has the shared structure. Check the budget: 6 × 270M × 200M = 3.2 × 10¹⁷ for XLM-R base, well under 8 GPU-hours at 10 TFLOP/s.

---
type: section
title: Part 4: Decoding
subtitle: From a distribution to a text

---
title: The model gives a distribution. Something else picks the token.
subtitle: After "Darasa linaanza" (Swahili: "the class starts")

| Next word | leo | kesho | sasa | hapa | tena |
|---|---|---|---|---|---|
| Meaning | today | tomorrow | now | here | again |
| Probability | 0.50 | 0.25 | 0.15 | 0.07 | 0.03 |

- Every decoding method reads this distribution and returns one word
- The probabilities are invented for the example. The lab uses the same five numbers.

Notes: All five continuations are grammatical Swahili. Entropy of this distribution is 1.83 bits.

---
title: Greedy or sampling: the first choice
layout: split

- **Greedy** takes the most probable token: leo, every time. Same input, same output.
- **Sampling** draws a token at random with these probabilities: leo half the time, tena 3 times in 100
- Greedy is repeatable and often dull. Sampling varies and sometimes goes wrong.
- Every other method reshapes the distribution and then samples from it
- In the tree, greedy ends at 0.200. Beam search, width 2, finds 0.225.

![](figures/03_decoding_tree.png)

Notes: The first step of the tree is the slide-before's distribution; the second-step probabilities are illustrative. Greedy commits to leo and ends at 0.50 × 0.40 = 0.200. Keeping two paths finds kesho asubuhi, 0.25 × 0.90 = 0.225. Sampling can walk any branch. Ask which a chatbot uses, and which a team should use to score a classification prompt: greedy, so that the score is repeatable.

---
title: Temperature sharpens or flattens
layout: split

$$
p_i(T) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

- Divide the logits by T before the softmax
- T < 1 sharpens. As T goes to 0 it becomes greedy.
- T = 1 is the model's own distribution
- T > 1 flattens, towards uniform
- The order of the tokens never changes

![](figures/03_temperature.png)

Notes: In terms of probabilities, p_i(T) is proportional to p_i raised to the power 1/T. So T = 0.5 squares and T = 2 takes square roots.

---
title: Worked example: T = 0.5 squares the probabilities

| | leo | kesho | sasa | hapa | tena | Sum |
|---|---|---|---|---|---|---|
| p | 0.50 | 0.25 | 0.15 | 0.07 | 0.03 | 1 |
| p² | 0.2500 | 0.0625 | 0.0225 | 0.0049 | 0.0009 | 0.3408 |
| p² / 0.3408 | 0.734 | 0.183 | 0.066 | 0.014 | 0.003 | 1 |

- The entropy falls from 1.83 to 1.15 bits
- leo rises from one draw in two to almost three in four
- tena falls from one draw in 33 to one in 330

Notes: Do the p² row on the board: square, add, divide. All numbers match notebook section 6.

---
title: Worked example: T = 2 takes square roots

| | leo | kesho | sasa | hapa | tena | Sum |
|---|---|---|---|---|---|---|
| p | 0.50 | 0.25 | 0.15 | 0.07 | 0.03 | 1 |
| √p | 0.707 | 0.500 | 0.387 | 0.265 | 0.173 | 2.032 |
| √p / 2.032 | 0.348 | 0.246 | 0.191 | 0.130 | 0.085 | 1 |

- The entropy rises from 1.83 to 2.17 bits
- tena is now drawn about 1 time in 12, up from 1 in 33
- The order is unchanged: leo is still first, tena still last

Notes: Notebook section 6. Ask what T = 2 does to a model that was already unsure: it makes a wrong rare word more likely still.

---
title: Top-k and top-p cut the tail
layout: split

- The tail holds many tokens with small probabilities. Together they are drawn often, and they are where text goes wrong.
- **Top-k**: keep the k most probable tokens, renormalise
  - k = 2 keeps leo and kesho: 0.667 and 0.333
- **Top-p** (nucleus): keep the smallest set whose probabilities sum to at least p, renormalise
  - p = 0.8 needs 0.50 + 0.25 + 0.15 = 0.90, three words: 0.556, 0.278, 0.167
- On a flat distribution of five words at 0.2, p = 0.8 keeps four. Top-p follows the model's confidence.

![](figures/03_truncation.png)

Notes: Nucleus sampling is from Holtzman et al. 2019. Their argument: the tail of the distribution is unreliable, and truncating it keeps diversity while removing most incoherent choices.

---
title: Beam search looks for the most probable whole string
subtitle: Lab section 7: decoding the trained character model

| Method | Output | Log-probability |
|---|---|---|
| Greedy | the lab lab lab lab lab lab … | −31.76, and no end in 40 characters |
| Greedy with repetition penalty 1.3 | the lab s clay | −11.21 |
| Beam search, width 3 | the lay | −5.20 |

- Beam search keeps the best few partial strings at each step. It prefers short outputs, so real systems divide by a function of the length.
- Greedy looped. Holtzman et al. (2019) found the same in large models: maximising probability gives bland, repetitive text.
- A repetition penalty breaks loops and also punishes names that should repeat

Notes: The bigram model is a toy with one character of memory. Use beam search when there is one right output, as in translation. The repetition penalty is from CTRL, Keskar et al. 2019.

---
title: Decoding settings are part of the configuration

```
generation:
  do_sample: false        # greedy
  temperature: 1.0
  top_p: 1.0
  top_k: 0
  num_beams: 1
  repetition_penalty: 1.0
  max_new_tokens: 64
  seed: 42
```

- Changing any line changes the outputs and the score, with the same weights
- With sampling on, one run is one draw. Report the mean over several seeds.
- Record these beside the model revision and the prompt. Libraries change their defaults.

Notes: The block is a sketch of what to record, not the syntax of a particular library. Many libraries load generation defaults from a file shipped with the model, so two models can decode differently with the same code.

---
type: big
title: Check: four tokens have probabilities 0.4, 0.3, 0.2 and 0.1. Which survive top-p with p = 0.75, and with what probabilities?

Notes: The cumulative mass is 0.4, 0.7, 0.9. Two tokens reach only 0.7, so three are needed: 0.4/0.9, 0.3/0.9, 0.2/0.9 = 0.444, 0.333, 0.222. The common mistake is to keep tokens with probability above 0.75, which keeps none.

---
type: big
title: Two teams test the same model on the same data. One uses greedy decoding, the other T = 1. Can you compare their scores?

Notes: No. The scores differ by the decoding method and by sampling noise, and you cannot tell those from a real difference without rerunning one under the other's settings. The T = 1 score is also one draw unless they averaged over seeds. This answers the opening question: a reported output is a model plus a decoding rule.

---
title: Lab: 40 minutes

- Open `course/tutorials/03_pretraining_2.ipynb`. NumPy only.
- Sections 1 to 4, together: train the bigram model, check the gradient, sample, halve the data and watch held-out loss
- Section 5: filter six documents and count what each language loses; check for contamination
- Sections 6 and 7: temperature and top-k on the five-word distribution; greedy and beam search
  - Work out the T = 0.5 row on paper first
- Section 8, in pairs: `top_p_filter(probs, p)` and `train_with_selection`, until the tests pass
- Teams: find the generation settings in your task's baseline code

---
title: Readings

### Before the next session (20 minutes)
- Brown et al., 2020. Language Models are Few-Shot Learners. Sections 1 and 2.

### Decoders and decoding
- Radford et al., 2019. GPT-2. Holtzman et al., 2019. Neural text degeneration, sections 1 to 3.

### Data and scale
- Hoffmann et al., 2022 (Chinchilla). Groeneveld et al., 2024 (OLMo). Penedo et al., 2024 (FineWeb).

Notes: Links are in the lecture notes, with Kaplan et al. 2020, Gururangan et al. 2020 and Patterson et al. 2021 under going deeper.

---
title: Exit ticket

Write three lines and hand them in.

- The held-out loss and step of the checkpoint you selected in the lab
- The decoding settings of your task's baseline, or "not found yet"
- One filter that could remove your language's text from a pretraining corpus

Quiz 3 opens the next session: six questions, ten minutes.
