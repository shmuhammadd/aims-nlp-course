# Lecture 03 — Pretraining II: decoder LLMs, data, scaling laws, open models and decoding

[Course home](../../README.md) · Week 1, day 3 · 120 minutes · [Slides](../slides/03_pretraining_2.pptx) · [Notebook](../tutorials/03_pretraining_2.ipynb) · [Exercises](../exercises/03_pretraining_2.md) · [Quiz](../quizzes/03_pretraining_2.md)

## Learning outcomes

- Explain how a decoder is trained on its own text through the causal mask, and trace GPT-1 to GPT-3 and in-context learning.
- Train a next-token model with a correctly shifted objective and a gradient you have checked, and select a checkpoint on held-out loss.
- Say how a pretraining corpus is built, how each filter changes who is in it, and why open weights are not open data.
- Estimate training compute with $6ND$, and use the Chinchilla finding to reason about a budget, including for a language with little text.
- Apply greedy decoding, temperature, top-k, top-p and beam search to a distribution, and record decoding settings as part of an experiment.

## Session plan

| Minutes | Activity |
|---|---|
| 0–10 | Quiz 2 (Pretraining I) |
| 10–25 | Slides 1–20: decoders and the causal mask, GPT-1 to GPT-3, in-context learning, closed and open families, the causal objective, the gradient on the board, the two-step worked example, the loop and document boundaries, the held-out turn; check question (20) |
| 25–35 | Slides 21–34: where pretraining text comes from, BookCorpus, raw web text, FineWeb and SmolLM, filters, the English share, contamination, fair use and licences, open weights against open data |
| 35–45 | Slides 35–47: $6ND$, GPT-3 by the formula, real runs, training libraries, Kaplan and Chinchilla, the Gopher budget, the low-resource limit, continued pretraining, Hugging Face; check question (47) |
| 45–60 | Slides 48–57: greedy and sampling, temperature at two settings, top-k and top-p, beam search, settings as configuration; check question (57) |
| 60–65 | Break |
| 65–105 | [Notebook 3](../tutorials/03_pretraining_2.ipynb): sections 1–7 together, section 8 in pairs |
| 105–115 | Slide 58: the two-teams question, then the practical questions in pairs |
| 115–120 | Slides 60–61 and the exit ticket: the checkpoint you selected, your baseline's decoding settings, one filter that could remove your language |

The deck is 61 slides for 50 minutes of teaching. Parts 2 and 3 carry many tables that can be read rather than taught; give decoding its full 15 minutes.

## Teaching notes

### A decoder is trained on its own text
A decoder takes a sequence of tokens and produces one output token at a time, appending each to the input. The causal mask lets token $t$ attend to tokens 1 to $t$ and to nothing after, so the target at every position is the next token of the same text and no annotator is needed. This is the chain rule from the course introduction: $p(x_{1:T})=\prod_t p(x_t\mid x_{<t})$. Training checks every position in one pass; generation runs the same computation as a loop.

Decoders write long, coherent text and can be prompted to do any task. Without right context they are weaker than an encoder of the same size on pure labelling until fine-tuned or prompted well, and they need scale before they are strong.

GPT-1 (2018, 117 million weights) pretrained a decoder and fine-tuned it per task. GPT-2 (2019, 1.5 billion) did several tasks from a prompt. GPT-3 (Brown et al., 2020, 175 billion) showed in-context learning: a few solved examples in the prompt, no gradient step, and the model continues the pattern, better as size grows. Day 4 builds on this. GPT-4, Gemini and Claude are closed and reachable only through an API; Pythia, OLMo, Llama, Mistral, Qwen and SmolLM release their weights. The open families share one recipe: a decoder-only Transformer with rotary position embeddings, SwiGLU layers and pre-norm. The differences are data, size and post-training.

### What the objective rewards
Causal pretraining minimises $L=-\frac1N\sum_t\log p_\theta(x_t\mid x_{<t})$. The model is rewarded for predicting its training text, including that text's omissions and errors. A language that is 0.1% of the tokens is 0.1% of the gradient. Nothing in $L$ mentions truth, instructions or safety; days 4 to 6 add those.

### A training derivation you can check
The notebook's model stores one logit vector $W_{i,:}$ for each preceding character $i$. Its prediction is $p_j=\mathrm{softmax}(W_{i,:})_j$. For target $y$, $\partial L/\partial W_{i,j}=p_j-\mathbf 1[j=y]$. Each gradient row sums to zero. This neural bigram model has no long-range context; its value is that the whole train-and-evaluate loop fits on one screen.

Initialise from a seed. Shift inputs and targets once, inside each document. Evaluate without updates on separate documents. Do not concatenate documents without boundary symbols: a pair that runs from the end of one document into the next teaches a transition no text contains.

Repeated passes drive training loss down while held-out loss rises. A measured 100-step run of a 28,256-weight causal Transformer on the course corpus is stored in [validation/tiny_decoder_run.json](../validation/tiny_decoder_run.json): training loss falls to 0.09, and development loss is lowest at step 60 (1.25) and rises to 1.41. Keep the checkpoint from the turn. That choice used the development set, so the final score comes from a test set.

### Where the text comes from, and who may use it
Pretraining text is mostly web pages, with books, Wikipedia, papers, code, forums and, more and more, synthetic text written by other models. Common Crawl is a monthly web archive and the raw material of most sets; the introduction deck put its English share at 45.8%. C4 is Common Crawl filtered for T5. BookCorpus is about 11,000 self-published novels collected without the authors' permission, and trained GPT-1 and half of BERT. The Pile is 800 GB of text and code for Pythia. Dolma is 3 trillion tokens with a published pipeline, for OLMo. FineWeb is more than 15 trillion tokens of English web text built by URL filtering, HTML extraction, a fastText language filter, quality filtering, MinHash deduplication and removal of personal data; FineWeb-Edu keeps the pages a classifier, trained on Llama-3-70B-Instruct's labels, calls educational. SmolLM trains on 28 billion tokens of synthetic textbooks, 4 billion of educational code and 220 billion of FineWeb-Edu.

Every filter changes who is represented. An English-trained quality classifier drops good text in other languages; language identification is weakest on short, mixed and closely related text, so Hausa-English code-switching is lost. Record token volume before and after each filter, for each language and domain. In the notebook an English-centred filter removes every Hausa and Swahili word from six documents and keeps the spam.

Most web text is copyrighted, and training on it rests on US fair use, which is being tested in court. Licences run from public domain and MIT through CC-BY, share-alike and non-commercial to model-specific licences such as Llama's. Companies restrict access for money, for safety and for legal liability over training data. Pythia and OLMo release weights, data, code and logs; Llama releases weights and describes its data; GPT-4, Gemini and Claude release nothing. Only released data can answer the contamination question.

### Contamination
Contamination means evaluation items appear in the training data. A contaminated model can score by recall, and a larger model can memorise more, so a scaling comparison on contaminated data can measure memory. Check whether the benchmark was public before the model's cut-off, and whether the model completes a test item from its first half. Task 12 forbids annotations of the evaluation paintings from any other source, including the original ArtELingo release.

### Scaling under constraints
A dense Transformer needs roughly $C\approx6ND$ operations to train, for $N$ weights and $D$ tokens. Attention over long contexts, embeddings, the optimiser and hardware overhead are left out. GPT-3 by the formula is $6\times1.75\times10^{11}\times3\times10^{11}=3.15\times10^{23}$, close to the paper's reported figure, and about a thousand years on one device at 10 TFLOP/s. Llama 3.1's 405B model on 15 trillion tokens gives $3.6\times10^{25}$ against a reported $3.8\times10^{25}$. Runs this size split the weights, gradients and optimiser state across thousands of GPUs with libraries such as DeepSpeed and Megatron-LM.

Kaplan et al. (2020) found that loss falls as a power law in size, data and compute, so a larger run's loss can be predicted. Hoffmann et al. (2022) measured again: at fixed compute, grow weights and tokens in equal proportion, about 20 tokens per weight. Chinchilla, 70 billion weights on 1.4 trillion tokens, beat Gopher, 280 billion on 300 billion, at about the same compute ($5.9\times10^{23}$ and $5.0\times10^{23}$). For a low-resource language the tokens run out first: 200 million tokens support a model of about 10 million weights. That is why African-language models usually continue a multilingual model (Gururangan et al., 2020), which needs only unlabelled text and can forget earlier abilities; compare target and general evaluations before and after.

### Decoding: from a distribution to a text
A model outputs a distribution over the next token. A decoding rule turns it into a token. Take five Swahili continuations of "Darasa linaanza" with invented probabilities: *leo* 0.50, *kesho* 0.25, *sasa* 0.15, *hapa* 0.07, *tena* 0.03.

- **Greedy** takes the most probable token every time: *leo*. **Sampling** draws at random with these probabilities.
- **Temperature** divides the logits by $T$, which raises each probability to the power $1/T$. $T<1$ sharpens, $T>1$ flattens, and the order never changes.
- **Top-k** keeps the $k$ most probable tokens and renormalises. With $k=2$: 0.667 and 0.333.
- **Top-p** (Holtzman et al., 2019) keeps the smallest set whose mass reaches $p$. With $p=0.8$: three words, 0.556, 0.278, 0.167. On a flat distribution the same $p$ keeps four.
- **Beam search** keeps the best few partial sequences and returns the finished one with the highest total log-probability. It prefers short outputs.

In the notebook greedy decoding loops on "the lab lab lab", and beam search returns "the lay" at log-probability −5.20, a string in none of the training sentences. High probability and good text are different things. Temperature, top-p, top-k, beam width, repetition penalty, maximum length and the seed all change the output of fixed weights: record them with the model revision and the prompt, and report a mean over seeds when sampling.

## Worked example

**Compute.** With $N=100$ million weights and $D=2$ billion tokens, $6ND=1.2\times10^{18}$ operations. At a sustained 10 TFLOP/s that is 120,000 seconds, or 33.3 hours, before the omitted costs.

**Decoding.**

| | leo | kesho | sasa | hapa | tena | Sum |
|---|---|---|---|---|---|---|
| $p$ | 0.50 | 0.25 | 0.15 | 0.07 | 0.03 | 1 |
| $p^2$ | 0.2500 | 0.0625 | 0.0225 | 0.0049 | 0.0009 | 0.3408 |
| $T=0.5$ | 0.734 | 0.183 | 0.066 | 0.014 | 0.003 | 1 |
| $T=2$ | 0.348 | 0.246 | 0.191 | 0.130 | 0.085 | 1 |
| Top-k, $k=2$ | 0.667 | 0.333 | 0 | 0 | 0 | 1 |
| Top-p, $p=0.8$ | 0.556 | 0.278 | 0.167 | 0 | 0 | 1 |

The entropy is 1.83 bits for the model's distribution, 1.15 at $T=0.5$, 2.17 at $T=2$, 0.92 for top-k and 1.42 for top-p.

## Guided tutorial

**Question:** Which checkpoint and which decoding rule would you report, and what did your data pipeline remove?

The notebook trains a character bigram model on four sentences with an explicit gradient, checks it by finite differences, estimates compute, retrains on two sentences to show held-out loss turning upward (2.42 at step 40, 2.84 at step 400), filters six documents with an English-centred rule and counts what each language loses, counts shared 8-grams between development and training text, reshapes the five-word distribution, and decodes the trained model with greedy search, a repetition penalty and beam search. Students write `top_p_filter` and `train_with_selection` against tests. All text is written for the course.

**Shared-task path:** each team finds the generation settings in its task's baseline code and records them on the exercise sheet.

**Real model:** `extensions/train_tiny_decoder.py` trains a small causal Transformer on the same corpus; the stored run above came from it. See the [extension guide](../extensions/README.md).

## Practical questions

1. Training perplexity keeps improving while the system gets worse at its task. Give two different reasons.
2. Some test documents also appear in the training data of the larger of two models. What happens to a scaling comparison?
3. A quality filter trained on English keeps 90% of English pages and 30% of Hausa pages. What does that do to a model trained on the result, and how would you show it?
4. Two teams report results for the same model on the same test set, one with greedy decoding and one with temperature 1.0. Can their numbers be compared?

## After class

Complete the [exercise sheet](../exercises/03_pretraining_2.md) in 45–60 minutes. Read sections 1 and 2 of Brown et al. (2020) before the next session (20 minutes). [Quiz 3](../quizzes/03_pretraining_2.md) opens day 4.

## Readings

**Required**
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (Brown et al., 2020). Sections 1 and 2: GPT-3 and in-context learning.

**Decoders and decoding**
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (Radford et al., 2019). GPT-2.
- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) (Holtzman et al., 2019). Sections 1–3: why maximising probability gives repetitive text, and nucleus sampling.

**Data and scale**
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (Hoffmann et al., 2022). The Chinchilla study; the abstract and the main figure.
- [OLMo](https://arxiv.org/abs/2402.00838) (Groeneveld et al., 2024). A fully open model with its data, code and logs.
- [The FineWeb Datasets](https://arxiv.org/abs/2406.17557) (Penedo et al., 2024). How a web corpus is filtered, step by step.

**Going deeper**
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (Kaplan et al., 2020).
- [Don't Stop Pretraining](https://arxiv.org/abs/2004.10964) (Gururangan et al., 2020). Continued pretraining on domain and task text.
- [Carbon Emissions and Large Neural Network Training](https://arxiv.org/abs/2104.10350) (Patterson et al., 2021). The energy and cost estimates for GPT-3.
- [Pythia](https://arxiv.org/abs/2304.01373) (Biderman et al., 2023). Eight sizes, 154 checkpoints each, for studying training.
- [CTRL](https://arxiv.org/abs/1909.05858) (Keskar et al., 2019). The repetition penalty.
