# Lecture 05 — Post-training II: fine-tuning, its cost, and parameter-efficient methods

[Course home](../../README.md) · Week 1, day 5 · 120 minutes · [Slides](../slides/05_posttraining_2.pptx) · [Notebook](../tutorials/05_posttraining_2.ipynb) · [Exercises](../exercises/05_posttraining_2.md) · [Quiz](../quizzes/05_posttraining_2.md)

## Learning outcomes

- Count what full fine-tuning holds in GPU memory, and say which parts LoRA and QLoRA remove.
- Name the three families of parameter-efficient fine-tuning and place adapters, prefix tuning, prompt tuning, BitFit, PaFI and LoRA in them.
- Derive and train a low-rank weight update, count its parameters and merge it into the base matrix.
- Quantise a weight matrix per tensor and per channel, and explain why one large channel breaks a shared scale.
- Choose between a prompt, an adapter and full fine-tuning for a given amount of data and compute.

## Session plan

| Minutes | Activity |
|---|---|
| 0–10 | Quiz 4 (post-training I: prompting and instruction tuning) |
| 10–25 | Slides 1–14: why fine-tune, the three strategies, what full fine-tuning holds in memory (7B worked on the board, slide 9), GPU prices, the GPT-3 cost, the compute gap; check question (14) |
| 25–45 | Slides 15–37: PEFT. The three families, adapters, prefix and prompt tuning, BitFit and PaFI, LoRA algebra on the board (29–31), the rank-2 toy, where to put adapters, merging, the comparison table (36); check question (37) |
| 45–58 | Slides 38–48: bits per weight, symmetric quantisation by hand (40), QLoRA, the 7B model three ways (43), what fits a T4, the KV cache; check question (48) |
| 58–63 | Break |
| 63–103 | [Notebook 5](../tutorials/05_posttraining_2.ipynb): sections 1–4 together, section 5 in pairs. Collect each team's baseline score while they work. |
| 103–113 | Slides 49–56: the decision table, routes into Tasks 12 and 9, AfriGuard's 5B cap, the comparison table, refusals after fine-tuning, the milestone, the closing question |
| 113–120 | Slides 57–59 and the exit ticket |

## Teaching notes

### Why fine-tune, and how
A pretrained model knows the language and not the task. Prompting (day 4) leaves the weights alone and pays in context tokens on every call. Fine-tuning pays once, in a training run.

There are three ways to use a pretrained encoder. The feature-based route keeps the model frozen and trains a separate classifier on its embeddings. The output-layer route adds a head and trains only that. The full route trains every weight. BERT's authors showed the output-layer route can come close to full fine-tuning on some tasks. In practice full fine-tuning wins, and it is the expensive route.

### What full fine-tuning costs
In 16-bit mixed precision with Adam, every trainable weight costs 16 bytes before activations: 2 for the weight, 2 for its gradient, 8 for Adam's two moments in 32 bits and 4 for a 32-bit master copy (Rajbhandari et al., 2019). A 7B model needs 112 GB. A 65B model needs about 1,040 GB, which matches the 1,000 to 1,400 GB the instructor's deck quoted. Activations come on top and grow with batch and sequence length.

GPU prices from the instructor's deck, February 2024: a T4 or K80 about $150, a V100 about $2,500, an A100 $8,000 to $16,000, an H100 about $44,000. The free Colab T4 has 15 GB usable.

GPT-3 had 175 billion weights trained on about 300 billion tokens (Brown et al., 2020). With $C\approx6ND$ from day 3 that is about $3\times10^{23}$ FLOPs: at a sustained 100 TFLOP/s per GPU, 3 × 10⁹ GPU-seconds, or a thousand GPUs for a month. Patterson et al. (2021) estimated its energy and carbon. Lehdonvirta, Wú and Hawkins (2024) mapped where the newest cloud GPUs are: mostly North America, Europe and East Asia, with few in Africa. Keep this part short. The point is that the methods of the day exist because compute is scarce and unevenly spread.

Full fine-tuning has four problems for a team: memory, time, a full copy of the model per task, and slow switching between tasks.

### Parameter-efficient fine-tuning
PEFT freezes the base and trains a small set of new or chosen parameters. Frozen weights need no gradients and no optimiser state, and each task stores only its small part.

| Family | What it does | Methods |
|---|---|---|
| Additive | Adds new modules and trains only them | Adapters, prefix tuning, prompt tuning |
| Selective | Updates a chosen subset of existing weights | BitFit, FISH mask, PaFI, ID3 |
| Re-parameterisation | Writes the weight update in a cheaper form | LoRA, AdaLoRA, DoRA, QLoRA |

**Adapters** (Houlsby et al., 2019) insert small bottleneck layers between the Transformer's layers: project down, apply a non-linearity, project up, and add the result to the input. On BERT-large, adapters with 3.6% extra parameters reached 99.6% of full fine-tuning's score. They add layers, so inference is a little slower.

**Prefix tuning** (Li and Liang, 2021) learns key and value vectors for every layer's attention: input of length $n$ becomes $[P;X]$ of length $n+m$. **Prompt tuning** (Lester et al., 2021) learns only input embeddings, under 0.1% of the model, and needs a large model to work well.

**BitFit** (Ben Zaken et al.) trains only the biases; Llama has none, so it does not apply there. **PaFI** (Liao et al.) trains the smallest K% of weights by magnitude, on the empirical finding that the large weights hold the general representation. **ID3** (Agarwal et al., 2025) picks the parts to tune by information gain. On GLUE with DeBERTa-V3, BitFit trails; PaFI and the FISH mask match full fine-tuning at 0.15% of the weights; ID3 does well even at a low budget.

### LoRA algebra
For a frozen matrix $W\in\mathbb R^{d_{in}\times d_{out}}$, write $W'=W+sAB$, with $A\in\mathbb R^{d_{in}\times r}$, $B\in\mathbb R^{r\times d_{out}}$ and $s=\alpha/r$. This course uses row-vector inputs, so $Y=X(W+sAB)$. Many libraries store the transposed weight; check before copying shapes.

Only $r(d_{in}+d_{out})$ numbers train. With $G=\partial L/\partial W'$, $\partial L/\partial A=sGB^\top$ and $\partial L/\partial B=sA^\top G$. With random $A$ and zero $B$, the starting model equals the base, the first gradient of $A$ is zero and that of $B$ is not. With both zero nothing trains. After training, $W+sAB$ merges into one matrix, so the served model has the base model's size and speed.

Hu et al. found most of the gain from adapting $W_Q$ and $W_V$. Common practice now adapts every linear layer in the block. On the results the instructor's deck showed: MonteCLoRA scores above AdaLoRA, which scores above LoRA, on GLUE with RoBERTa-base; full fine-tuning still edges most of them on accuracy at much higher cost.

### Memory and QLoRA
Weight memory is $Nb/8$ bytes: Llama-3.1-8B is 16.1 GB at 16 bits and 4.0 GB at 4 bits. Symmetric quantisation stores integers and a scale: $s=\max|W|/(2^{b-1}-1)$, $q=\mathrm{round}(W/s)$, $\hat W=sq$. Every error is at most $s/2$. One large channel sharing a scale with small ones sends the small ones to zero; one scale per channel fixes it.

QLoRA (Dettmers et al., 2023) stores the frozen base in 4-bit NF4 and trains 16-bit LoRA adapters, with gradients passing through the quantised weights. For a 7B model with a rank-16 adapter on all seven matrices of all 32 blocks (29,360,128 numbers, 0.42% of the model), the notebook gives 112 GB for full fine-tuning, 14.5 GB for LoRA on a 16-bit base and 4.0 GB for QLoRA, all before activations. Only QLoRA leaves room on a T4.

The KV cache for generation is $2BTLH_{kv}d_hs$ bytes: 0.5 GiB for Llama-3.1-8B at 4,096 tokens, 16 GiB at 131,072. Quantising the weights does not shrink it.

### Choosing for your task
Start with the cheapest route that beats your baseline on development data. The decision table on slide 50 gives rules of thumb by data, compute, storage and risk. Task 12 and Task 9 can each be attempted with an encoder, a prompt or an adapter. AfriGuard caps the model at 5 billion weights with no external safety component, so the adapter is the system: 10 GB at 16 bits, 2.5 GB at 4 bits.

### Safety after adaptation
Fine-tuning can remove refusals the base model had. Qi et al. (2023) found that fine-tuning aligned chat models on benign data weakened their safety behaviour. Run one fixed set of refusal checks on the base and adapted checkpoints and report counts for both. Day 6 explains why the refusals are shallow enough to lose. See the [safety thread](../SAFETY.md).

### Today's milestone
By tonight each team has run the organisers' baseline on the development data, scored it with the official scorer, and written the one-page note in [assignment 1](../assignments/week1.md).

## Worked example

A 7-billion-weight model, full fine-tuning in 16-bit mixed precision with Adam:

| Part | Bytes per weight | 7B model |
|---|---|---|
| Weights, 16-bit | 2 | 14 GB |
| Gradients | 2 | 14 GB |
| Adam moments, 32-bit | 8 | 56 GB |
| Master weights, 32-bit | 4 | 28 GB |
| **Total** | **16** | **112 GB** |

Now one 4096 × 4096 projection with a rank-8 LoRA adapter: the matrix has $4096^2=16{,}777{,}216$ weights and the adapter $8\times8192=65{,}536$, which is 0.39%. Freezing the matrix removes its gradient and optimiser state: 14 of its 16 bytes per weight. The base weight memory stays.

## Guided tutorial

**Question:** What does it cost to change a model's weights, and how much of that cost do LoRA and quantisation remove?

The notebook trains a rank-2 adapter on a frozen 12×8 matrix (held-out error 0.054 before, about $10^{-9}$ after) and asserts the base never changes. It counts the memory of full fine-tuning, LoRA and QLoRA for a 7B model, and the KV cache of Llama-3.1-8B. It quantises a 64×32 matrix with one large channel, per tensor and per channel, at 4 and 8 bits. Students then write `lora_param_count`, `merge_lora` and `quantise_rows` against tests. The data are synthetic and say nothing about a real model.

**Real-model extension:** `extensions/hf_lora.py` runs a small LoRA experiment with response-only labels. See the [extension guide](../extensions/README.md) for commands, hardware and validation status.

## Practical questions

1. Why initialise only one LoRA factor to zero?
2. LoRA cuts the trainable numbers by over 99%. Why does GPU memory not fall by the same share?
3. Your 4-bit model matches the 16-bit model on English development items. What must you measure before using it for Hausa?

## After class

Finish the baseline note for [assignment 1](../assignments/week1.md) tonight. Complete the [exercise sheet](../exercises/05_posttraining_2.md) in 45–60 minutes. Read sections 1 and 4.1 of the LoRA paper before the next session (20 minutes). [Quiz 5](../quizzes/05_posttraining_2.md) opens day 6.

## Readings

**Required**
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Hu et al., 2021). Sections 1 and 4.1: the update, its initialisation and the parameter count.

**Parameter-efficient methods**
- [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751) (Houlsby et al., 2019). Adapters.
- [Prefix-Tuning](https://arxiv.org/abs/2101.00190) (Li and Liang, 2021) and [The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/abs/2104.08691) (Lester et al., 2021).
- [BitFit](https://arxiv.org/abs/2106.10199) (Ben Zaken et al., 2022).
- [Scaling Down to Scale Up: A Guide to Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.15647) (Lialin et al., 2023). The survey behind the three families.

**Memory**
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (Dettmers et al., 2023). The abstract and section 3: what is quantised and what trains.
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) (Rajbhandari et al., 2019). Section 3 for the 16 bytes per weight.
- [PEFT quick tour](https://huggingface.co/docs/peft/quicktour). The library most teams will use.

**Safety**
- [Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!](https://arxiv.org/abs/2310.03693) (Qi et al., 2023). The abstract and the benign fine-tuning experiment.
