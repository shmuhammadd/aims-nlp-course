type: title
title: Post-training II: fine-tuning, its cost, and PEFT
subtitle: Day 5 · Week 1
footer: Shamsuddeen Hassan Muhammad and Idris Abdulmumin | AIMS 2026

---
type: big
title: You have 500 labelled Hausa captions and one free GPU. Do you prompt, train an adapter, or fine-tune everything?

Notes: Take a show of hands for each of the three. Do not resolve it. The decision table in Part 4 answers it, and the class votes again there.

---
title: Where today sits
subtitle: Today: what it costs to change the weights, and how to pay less

| Day | Lever | What changes | Cost |
|---|---|---|---|
| 4 | Prompt | Input tokens | Forward passes |
| 4 | Instruction tuning | Weights, on prompt-response pairs | A training run |
| **5** | **Full fine-tuning** | **Every weight** | **Memory for weights, gradients, optimiser state** |
| **5** | **PEFT: adapters, LoRA, QLoRA** | **A small set of new or chosen weights** | **A fraction of that** |
| 6 | Preference training | Weights, by comparisons | A training run and labels |

- Today ends with the week-1 milestone: your team has run the organisers' baseline and scored it
- Task 12 and Task 9 can each be attempted three ways: an encoder classifier, a prompt, or an adapter

Notes: The milestone note is due tonight with the week-1 portfolio: command, commit, score beside the published score, ten errors read.

---
type: section
title: Part 1: Fine-tuning
subtitle: Why we do it, and what it costs

---
title: Why fine-tune at all?

- A pretrained model knows the language. It does not know your task.
- Fine-tuning moves a general model towards a task or a domain: summarisation, sentiment, code, a medical corpus
- Prompting (day 4) leaves the weights alone and pays in context tokens on every call
- Fine-tuning pays once, in a training run, and then every call is cheap
- **Full fine-tuning** updates every weight on the task data. It is the strongest and the dearest option.

Notes: The instructor's own framing from last year: LLMs generalise well, but task performance still needs adaptation. Ask which of the five shared tasks a prompt alone could win. Probably none.

---
title: Three ways to use a pretrained encoder
layout: split

- **Feature-based**: nothing in the model trains. Its frozen embeddings feed a separate classifier, such as logistic regression.
- **Output layer only**: a new head, a small network on the embeddings, trains on top of frozen layers
- **All layers**: every weight trains, plus the head. The full model moves towards the task.
- BERT's authors showed the output-layer route can come close to full fine-tuning on some tasks
- In practice, updating all layers wins. That is the standard recipe, and the expensive one.

![](figures/05_strategies.png)

Notes: Raschka's three set-ups, which the old deck used with a DistilBERT movie-review example. The day-2 encoder slides said "fine-tune with a classification head": this is that head, trained alone or with everything under it.

---
title: Pretrain once, fine-tune per task
layout: split

- Train on one task: predict the next word, or the masked word, on general text
- Then train on another: your labels, starting from those weights
- The second run is short. The first run is the one nobody in this room repeats.
- Each fine-tuned task needs its own copy of the weights. Ten tasks, ten copies.

![](figures/05_storage.png)

Notes: This is the ULMFiT recipe from day 2 said again at the point where it starts to cost. The "ten copies" line is the deployment problem that PEFT solves.

---
title: Full fine-tuning: what sits in GPU memory

| Part | Bytes per weight | Why |
|---|---|---|
| Weights, 16-bit | 2 | The forward pass reads them |
| Gradients, 16-bit | 2 | One per weight |
| Optimiser state (Adam: two moments, 32-bit) | 8 | Two numbers per weight |
| 32-bit master copy of the weights | 4 | Mixed-precision training keeps one |
| **Total before activations** | **16** | |

- Activations come on top and grow with batch size and sequence length

Notes: The 16-bytes-per-weight rule is from Rajbhandari et al. 2019 (ZeRO), which the old deck cited for the 65B figure on the next slide. Ask the class to predict the 7B number before turning the page.

---
title: Worked example: a 7-billion-weight model

| Part | Bytes per weight | 7B model |
|---|---|---|
| Weights, 16-bit | 2 | 14 GB |
| Gradients | 2 | 14 GB |
| Adam moments | 8 | 56 GB |
| Master weights | 4 | 28 GB |
| **Total** | **16** | **112 GB** |

- One 80 GB GPU does not hold it. Activations are not yet counted.
- A 65B model at the same recipe: about 1,040 GB. The old deck's figure was 1,000 to 1,400 GB (Rajbhandari et al., 2019).

Notes: 7 × 10⁹ × 16 bytes = 112 × 10⁹ bytes. GB here means 10⁹ bytes. The notebook does this arithmetic in section 3.

---
title: What a GPU costs
subtitle: From the instructor's deck, prices read in February 2024

| GPU | Memory | Price | Where |
|---|---|---|---|
| T4 / K80 | 16 to 24 GB | about $150 | Google Colab, free tier |
| V100 | 32 GB | about $2,500 | Colab Pro |
| A100 | 40 or 80 GB | $8,000 to $16,000 | Colab, cloud |
| H100 | 80 GB | about $44,000 | Cloud |
| Laptop M-series | Shares system memory | about $2,000 | Your bag |

- The free T4 has 15 GB usable. Keep that number in your head all day.

Notes: Prices from the old deck (slide 13), not re-checked. The free Colab T4 reports 15 GB. The course rule from the efficiency material: keep 3 GB free on the T4.

---
title: The GPT-3 story, in the arithmetic of day 3

$$
C \approx 6ND = 6 \times 175 \times 10^{9} \times 300 \times 10^{9} \approx 3 \times 10^{23}\ \mathrm{FLOPs}
$$

- 175 billion weights, trained on about 300 billion tokens (Brown et al., 2020)
- At a sustained 100 TFLOP/s per GPU that is 3 × 10⁹ GPU-seconds: a thousand GPUs for a month
- Patterson et al. (2021) estimated the energy of that run in the megawatt-hours and the carbon in the hundreds of tonnes
- Nobody fine-tunes 175B weights on a free GPU. The question is what you can afford to move.

Notes: The old deck showed the estimate as three pictures (slides 14 to 16) citing arXiv 2104.10350 and 2005.14165. 3 × 10²³ / 10¹⁴ = 3 × 10⁹ GPU-seconds; 1,000 GPUs give 3 × 10⁶ s, about 35 days. Give the exact energy figures from Patterson's paper if you quote them; the deck's numbers were in images.

---
title: AI is science for the rich, not the poor

- Lehdonvirta, Wú and Hawkins (2024) mapped public cloud regions and the best GPU each one offers
- The newest accelerators cluster in North America, Europe and East Asia. Most of Africa has no region with them.
- A team here rents compute across an ocean, pays in dollars, and waits in queues
- The methods of today exist for this reason: train less, store less, run on what you have

Notes: Slide 17 of the old deck: "Compute North vs. Compute South", AIES 2024. Slide 18 followed with "less hungry for resource and less thirsty for water". Keep the point short; the class knows it.

---
title: Full fine-tuning: four problems

| Problem | What it means for a team |
|---|---|
| Memory | 16 bytes per weight before activations |
| Time | Every weight gets a gradient on every step |
| Storage | One full copy of the model per task |
| Deployment | Switching tasks means reloading a model |

- The alternatives aim at three things: efficiency, scalability, modularity

Notes: Old deck slide 19. Modularity is the one students underrate: an adapter is a file you can email.

---
type: big
title: Check: a 7B model in 16-bit weights is 14 GB. Why does full fine-tuning need about eight times that?

Notes: Weights 2, gradients 2, Adam moments 8, master copy 4: sixteen bytes per weight against two. Then activations. Follow up: which of those four rows disappear when the weights are frozen? Gradients, moments and master copy for the frozen weights.

---
type: section
title: Part 2: Parameter-efficient fine-tuning
subtitle: Train a little, keep the rest

---
title: PEFT: freeze the model, train a small part
layout: split

- The base weights stay frozen. A small set of new or chosen parameters trains.
- Less memory: no gradients or optimiser state for frozen weights
- Less storage: one base model, many small task files
- Personal and domain models on small hardware become possible

![](figures/05_peft_share.png)

Notes: Old deck slide 23. Ask what "small" means for a 7B model: a rank-16 LoRA on every block is about 29 million numbers, against 7 billion. The chart gathers the shares quoted later in this part; they come from different models, so compare orders of magnitude only.

---
title: Three families of PEFT
layout: split

- **Additive** methods add new modules and train only them
- **Selective** methods update a chosen subset of the existing weights
- **Re-parameterisation** writes the weight update in a cheaper form
- Additive and selective methods appeared first. Re-parameterisation took over from 2022, because it fits large decoders well.

![](figures/05_peft_tree.png)

Notes: Old deck slides 20 and 24. The rest of Part 2 takes one family at a time.

---
title: In-context learning is the zero-training option

- Feed input-target examples in the prompt. No weights change (day 4).
- Fast, flexible, no training run
- Prompt tokens eat the context window on every call
- The model learns nothing across sessions and cannot improve from its errors
- When a prompt is not enough, the cheapest next step is a small trained part

Notes: Old deck slides 21 and 22. This is the bridge from day 4: ICL is where every team starts, PEFT is where most end up.

---
title: Additive: adapters

- Insert small layers between the Transformer's layers (Houlsby et al., 2019)
- Only the adapters train. The base model is frozen.
- Task adapters plug in and out. Many tasks share one base.
- Cost: extra layers at inference, so a little more latency, and code that changes the model

Notes: Old deck slide 25. Ask: where exactly in the block would you put a small layer so that it can undo itself? Answer on the next slide: a bottleneck with a residual connection.

---
title: The adapter layer is a bottleneck with a residual
layout: split

- Project down to a small width, apply a non-linearity, project back up
- Add the result to the input, so an adapter that outputs zero changes nothing
- On BERT-large, adapters with 3.6% extra parameters reached 99.6% of full fine-tuning's score (Houlsby et al., 2019)

![](figures/05_adapter.png)

Notes: Old deck slide 26. The residual connection is why the start is safe: a near-zero up-projection gives the base model's behaviour at step 0, the same idea as LoRA's zero B later.

---
title: Additive: prefix tuning
layout: split

- Learn a prefix of key and value vectors for every layer's attention (Li and Liang, 2021)
- The learnt vector P is a soft prompt: input X of length n becomes [P; X] of length n + m
- P is trained for the task; the model's weights are not
- The prefix enters keys and values, not queries

![](figures/05_prefix_prompt.png)

Notes: Old deck slides 27 and 28. The picture sets prefix tuning beside prompt tuning, the next slide. m is typically tens of positions. Ask what this costs at inference: m extra positions in every attention, so a longer context on every call.

---
title: Additive: prompt tuning

- Learn a continuous prompt embedding prepended to the input (Lester et al., 2021)
- Only the prompt embeddings update, under 0.1% of the model
- Several tasks can share one batch, each row with its own prompt
- Weaker than prefix tuning when data is scarce, and weak on small models

Notes: Old deck slide 29. Lester et al.'s title says it: the power of scale. Prompt tuning catches up with fine-tuning only at large model sizes.

---
title: Selective: update some of the existing weights

| Kind | What trains | Granularity |
|---|---|---|
| Structured | Whole tensors: the attention weights, or the feed-forward weights | Coarse |
| Unstructured | A subset of scalars inside tensors, chosen by a rule | Fine |

- No new parameters, no new latency
- The question is which weights to choose

Notes: Old deck slide 30.

---
title: Selective: BitFit trains only the biases
layout: split

- Ben Zaken et al.: freeze every weight matrix and train the bias terms of each layer
- Biases are few but influential. The method is a few lines of code.
- It is tied to the architecture: Llama has no bias terms, so there is nothing to train

![](figures/05_bitfit.png)

Notes: Old deck slide 31, which showed BERT's encoder with the biases marked. Ask: on a model with no biases, what would the nearest equivalent be? Training the norm scales.

---
title: Selective: PaFI trains the smallest weights

- Liao et al.: rank the weights by magnitude, train the smallest K%, freeze the rest
- The mask is fixed before training and costs only a sort
- The intuition: large weights carry the general representation, so leave them alone
- The first guess is the opposite: important weights need updating. The authors show it is not so.

Notes: Old deck slide 32. The point for students: a selection rule is a hypothesis, and the paper tests it.

---
title: Selective: ID3 chooses where to tune by information gain

- Instead of deciding by hand which layers get an adapter, where to add one, or what rank to use
- ID3-PEFT (Agarwal et al., 2025) scores parts of the model by information gain on the target task and unmasks them step by step
- It picks the layers that reduce the task loss most

Notes: Old deck slides 33 and 34. The name borrows from the ID3 decision-tree algorithm.

---
title: How the selective methods compare

- On GLUE with DeBERTa-V3: BitFit trails full fine-tuning and the other selective methods
- At a higher budget K, PaFI and the FISH mask match full fine-tuning while training 0.15% of the weights
- ID3 does well even at a low budget, often above full fine-tuning and the other selective baselines
- On maths reasoning with large decoders, BitFit is hard to apply; PaFI and ID3 work with or without adapters

Notes: Old deck slides 35 and 36 (Chakraborty's results figures). Numbers beyond these statements were in images; quote the papers if you need them.

---
title: Re-parameterisation: write the update in a cheaper form

- Keep W. Learn the change to it in a form with few numbers.
- The common trick: a low-rank product. Replace W by W + AB.
- The family: LoRA, AdaLoRA, DoRA, QLoRA, MonteCLoRA

Notes: Old deck slide 37. The rest of Part 2 is LoRA in detail, because it is what every team will use.

---
title: LoRA adds a low-rank change to a frozen matrix
layout: split

$$
W' = W + sAB \qquad A:\ d_{in} \times r \qquad B:\ r \times d_{out} \qquad s = \alpha / r
$$

- W is frozen. Only A and B train.
- This course writes inputs as row vectors, so the layer computes Y = X(W + sAB)
- Many libraries store the transpose. Check shapes before you copy a formula.
- At the start A is random and B is zero, so W′ = W and the model's outputs are unchanged

![](figures/05_lora_shapes.png)

Notes: Hu et al. (2021) write the update as BA with column vectors. The algebra is the same. The picture draws the shapes to scale for d = 8, r = 2: 64 frozen numbers, 32 trained.

---
title: Worked example: count the parameters
layout: split

One 4096 × 4096 projection, rank 8.

$$
4096 \times 4096 = 16{,}777{,}216
$$

$$
r(d_{in} + d_{out}) = 8 \times 8192 = 65{,}536
$$

- The adapter is 0.39% of the matrix
- At 4 bytes each: 64 MB against 0.25 MB
- Doubling the rank doubles the count

![](figures/05_param_share.png)

Notes: 65,536 / 16,777,216 = 0.00390625. 16,777,216 × 4 bytes = 64 MiB; 65,536 × 4 bytes = 0.25 MiB. Biases and other adapted layers add to both.

---
title: Why B starts at zero and A does not

Write G for the gradient of the loss with respect to W′.

$$
\frac{\partial L}{\partial A} = s\,G\,B^\top \qquad\qquad \frac{\partial L}{\partial B} = s\,A^\top G
$$

- B = 0 makes the first gradient of A zero. A random A makes the first gradient of B non-zero.
- After one step B is non-zero, and A starts to move
- With both at zero, both gradients are zero and nothing ever trains
- The lab asserts both facts at step 0

Notes: Derive this on the board from Y = X(W + sAB) and mean squared error. The exercise sheet asks for the derivation with the X factors written out.

---
title: The adapter recovers a rank-2 change
subtitle: Lab: frozen 12 × 8 base, target is base plus a rank-2 matrix
layout: split

- Frozen base: held-out error 0.054
- Rank 2, 40 numbers: error falls to about 10⁻⁹
- Rank 1, 20 numbers: error stops at 0.015
- The base matrix is identical before and after, and the lab asserts it
- A linear toy. It shows the algebra, and says nothing about how much rank a language task needs.

![](figures/05_lora_fit.png)

Notes: The rank-1 curve is in the figure script and on the exercise sheet, not in the notebook. Rank 1 can fit only the larger of the two singular directions of the true change.

---
title: Where to put the adapters
layout: split

- Hu et al. adapted the attention projections: W_Q and W_V gave most of the gain in their experiments
- Common practice now adapts every linear layer in the block: the four attention matrices and the feed-forward ones
- More target matrices and a higher rank buy capacity and cost memory in proportion
- Rank 8 to 64 and α = 2r are common starting points. Your development set decides.

![](figures/05_targets.png)

Notes: The parameter count scales with the number of adapted matrices times r(d_in + d_out). Ask the class to count a rank-16 adapter on all seven matrices of one Llama block as homework; the sheet asks a smaller version.

---
title: What the results say

- On GLUE with RoBERTa-base: MonteCLoRA scores above AdaLoRA, which scores above LoRA
- Full fine-tuning still edges most re-parameterisation methods on accuracy, at a much higher training cost
- On Llama models, MonteCLoRA beats LoRA and DoRA on commonsense reasoning, GSM8K and HumanEval
- The gap between the best adapter and full fine-tuning is small; the gap in cost is not

Notes: Old deck slides 38 and 39 (Sengupta et al., TMLR 2025, the instructor's collaborators' method). The figures were images; the ordering statements are what the slides said.

---
title: Merge the adapter, or keep it apart
layout: split

- At inference you can store W + sAB once: **merged**, one matrix, the base model's speed
- Or keep A and B beside the shared base: **apart**, one extra small multiply per layer, and any request can pick its adapter
- Merging into a quantised base: dequantise, add, requantise. Score before and after. The rounding moves.
- Whatever you ship, the paper names: base model, precision, adapter rank, target matrices, merged or not

![](figures/05_merge.png)

Notes: The lab's `merge_lora` does the merge and asserts the outputs match. Ten tasks apart means one base in memory; ten tasks merged means ten models.

---
title: The PEFT methods side by side

| Method | Trains | Extra cost at inference | Merge into W? |
|---|---|---|---|
| Adapters | Small bottleneck layers | Extra layers in every block | No |
| Prefix tuning | Key and value vectors per layer | m extra positions in attention | No |
| Prompt tuning | Input embeddings, under 0.1% | m extra input tokens | No |
| BitFit | Bias terms | None | Already in place |
| LoRA | Two small factors per matrix | None once merged | Yes |

- LoRA wins on deployment: after merging, the served model is the base model's size and speed

Notes: Every row is from the earlier slides of this part. This table is why most teams in this course will use LoRA or QLoRA.

---
type: big
title: Check: a rank-16 adapter on a 768 × 3072 matrix. How many numbers train, and what share of the matrix is that?

Notes: 16 × (768 + 3072) = 61,440. The matrix has 2,359,296 entries, so 2.6%. Follow up: at what rank does the adapter stop being smaller than the matrix? r(d_in + d_out) = d_in d_out gives r = 768 × 3072 / 3840 = 614.4.

---
type: section
title: Part 3: Memory and QLoRA
subtitle: Bits per weight, and what fits on a free GPU

---
title: Weight memory is parameters × bits / 8
layout: split

$$
M_{\mathrm{weights}} = \frac{N\,b}{8}\ \mathrm{bytes}
$$

- Llama-3.1-8B, N = 8.03 billion: 32.1 GB at 32 bits, 16.1 GB at 16, 8.0 GB at 8, 4.0 GB at 4
- This is the ideal figure. Scales, metadata and layers left unquantised add to it.
- 1 billion weights at 4 bits is 500 MB

![](figures/05_bits.png)

Notes: 8.03 × 10⁹ × 16 / 8 = 16.06 × 10⁹ bytes. GB here is 10⁹ bytes; the cache slide uses GiB, 2³⁰ bytes. Say so once.

---
title: Symmetric quantisation: a scale and small integers

$$
s_c = \frac{\max|W_c|}{2^{b-1}-1} \qquad q = \mathrm{round}(W / s_c) \qquad \hat{W} = s_c\, q
$$

| | 0.52 | −1.4 | 0.71 |
|---|---|---|---|
| Divide by s = 1.4 / 7 = 0.2 | 2.6 | −7 | 3.55 |
| Round: the stored integers | 3 | −7 | 4 |
| Multiply by s | 0.6 | −1.4 | 0.8 |

- 4 bits: integers from −7 to 7. Every error is at most s / 2 = 0.1.
- 8 bits: integers from −127 to 127, and a step 18 times smaller
- A row of zeros would give s = 0. Set its scale to 1.

Notes: Board work before the table. c indexes the channel; one scale per channel is "per-channel". Errors here are 0.08, 0 and 0.09.

---
title: One large channel ruins a shared scale
layout: split

- Lab: a 64 × 32 matrix; one output channel is 30 times larger
- One scale for the matrix, 4 bits: every weight in the other 31 channels rounds to zero
- One scale per channel: weight error falls from 1.20 to 0.23
- At 8 bits: from 0.0205 to 0.0006
- Cost: one stored scale per channel
- Weight error is not task accuracy. Evaluate the outputs.

![](figures/05_quant.png)

Notes: Notebook section 4. In the hand example: share a scale with a channel whose largest weight is 30 and s = 4.29, so 0.52, −1.4 and 0.71 all round to 0. LLM.int8 found such outlier dimensions in real models.

---
title: QLoRA: a 4-bit base with 16-bit adapters
layout: split

- Store the frozen base in 4 bits per weight, in the NF4 format
- Keep the LoRA matrices at higher precision and train only those
- Gradients pass through the frozen 4-bit weights to reach the adapters (Dettmers et al., 2023)
- Compute runs in 16 bits: the 4-bit weights are dequantised block by block as they are used

### What QLoRA does not remove
- The forward pass still stores activations for every layer
- The base weights still sit in memory, at 4 bits
- Quantisation adds error. Measure the 4-bit base before you train on it.

![](figures/05_qlora.png)

Notes: The picture also shows QLoRA's paged optimiser: Adam state moves to CPU memory when the GPU runs short (Dettmers et al., 2023). NF4 spaces its 16 levels unevenly, for weights that are roughly normal. The idea of a few levels and a scale is the same as the symmetric case on the board.

---
title: Worked example: a 7B model three ways
layout: split

- **Full fine-tuning**, 16-bit mixed: 14 GB of weights, 98 GB of gradients, moments and master copy. About 112 GB.
- **LoRA**, 16-bit base, rank 16 on all blocks: 14 GB, plus 0.5 GB for 29 million adapter numbers and their state. 14.5 GB plus activations.
- **QLoRA**, 4-bit base: 3.5 GB, plus the same 0.5 GB. 4 GB plus activations.
- Only QLoRA fits a 15 GB T4 with room for activations
- The adapter is 0.42% of the model. The lab prints these rows from a function you can reuse.

![](figures/05_memory.png)

Notes: 7 × 10⁹ × 0.5 bytes = 3.5 GB. A rank-16 adapter on seven 4096-wide matrices per block, 32 blocks, is 32 × 7 × 16 × 8192 = 29,360,128 numbers. At 16 bytes each (16-bit weight, gradient, two Adam moments, master copy) that is 0.47 GB. Notebook section 3.

---
title: What fits a free Colab GPU or a laptop
subtitle: Course rule: keep 3 GB free on the T4 and 4 GB free on the laptop

| Model | 16-bit | 8-bit | 4-bit | T4, 15 GB | Laptop, 8 GB |
|---|---|---|---|---|---|
| SmolVLM-500M | 1.0 | 0.5 | 0.25 | Any | Any |
| Gemma 3 1B | 2.0 | 1.0 | 0.5 | Any | 16-bit or lower |
| Gemma 3 4B | 8.0 | 4.0 | 2.0 | 16-bit or lower | 4-bit |
| Llama-3.1-8B | 16.1 | 8.0 | 4.0 | 8-bit or 4-bit | No |
| Gemma 3 12B | 24.0 | 12.0 | 6.0 | 4-bit | No |

- Weights in GB, inference only. Training adds the adapter state and the activations.

Notes: From the notebook's table. The 3 GB and 4 GB allowances are our assumption: have teams change them for their own machine.

---
title: The KV cache: keys and values for every past token
layout: split

$$
M_{KV} = 2 \cdot B \cdot T \cdot L \cdot H_{kv} \cdot d_h \cdot s
$$

- B batch, T tokens, L layers, H_kv key/value heads of dimension d_h, s bytes per number. The 2 counts keys and values.
- Llama-3.1-8B at 4,096 tokens, batch 1, 16-bit: 2 · 4096 · 32 · 8 · 128 · 2 = 2²⁹ bytes = 0.5 GiB
- In common 4-bit set-ups the cache stays at 16 bits. Quantising the weights does not shrink it.

![](figures/05_kv_tokens.png)

Notes: Notebook section 3 prints the row for four context lengths. Do the powers of two on the board: 2 · 2¹² · 2⁵ · 2³ · 2⁷ · 2 = 2²⁹.

---
title: The cache grows with the context
layout: split

- Double the context, double the cache
- 16,384 tokens: 2 GiB
- The full 131,072-token context: 16 GiB, as large as the 16-bit weights
- Sharing 8 KV heads among 32 query heads cuts the cache by four
- Long prompts in fine-tuning data cost here too: cap the sequence length and write it down

![](figures/05_kv.png)

Notes: Notebook section 3. Task 7 prompts are single questions, so the cache is small there; Task 6 and long captions are where it bites.

---
title: Loading a 4-bit base for QLoRA is a few lines

```
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import torch

config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    quantization_config=config, device_map="auto")
```

- Then wrap it with a LoRA configuration from the PEFT library and train as usual
- A sketch: it has not been run in this course. It needs a GPU and access to the gated weights.
- Record the library versions with every result

Notes: Dettmers et al. 2023. Task 7 teams requested Llama access on day 1; check that it has arrived.

---
type: big
title: Check: QLoRA stores the base in 4 bits. Which of the four memory parts of full fine-tuning does that shrink, and which stay?

Notes: It shrinks the weights row, four times against 16-bit. Gradients, moments and master copy vanish for the frozen weights because LoRA froze them, not because of the 4 bits. Activations stay as they were. Follow up: so why not quantise the adapters too? Their gradients need precision; they are small anyway.

---
type: section
title: Part 4: Choosing for your task
subtitle: The cheapest route that beats your baseline

---
title: Prompt, LoRA or full fine-tune?
subtitle: Rules of thumb. Your development set decides.

| | Prompt | LoRA or QLoRA | Full fine-tune |
|---|---|---|---|
| Labelled examples | None to a few dozen | Hundreds to thousands | Thousands and more |
| Compute | Forward passes | One GPU, frozen base | Gradients and optimiser state for every weight |
| Stored per task | A text file | A few megabytes | A full copy of the model |
| Main risk | Score moves with wording and order | Overfits small data; can remove refusals | The same, and the model forgets more |

- Start with the cheapest column that beats your baseline

Notes: Vote again on the opening question. With 500 captions and a T4, a defensible plan is a prompt baseline first, then QLoRA on a small model or a fine-tuned encoder.

---
title: Three routes into Task 12 and Task 9

| Route | Task 12 subtask 1 | Task 9 subtask 1 |
|---|---|---|
| Encoder | XLM-R on captions: the organisers' text-only baseline, macro-F1 0.550 | A multilingual encoder with 14 sigmoid outputs |
| Prompt | Label list plus balanced demonstrations in the caption's language | Frame definitions plus demonstrations; parse a list |
| Adapter | Instruction pairs: caption → emotion word | Paragraph → list of frames |

- Task 12 has not yet published its guidance on LLMs and extra data. Check before you build on a prompted model.
- Task 9 is multi-label: a paragraph can carry no frame or several

Notes: Numbers and rules are from the course task cards, read on 16 November 2026. The Task 12 multimodal baseline is 0.535, below text-only. Day 7 covers the encoder route.

---
title: AfriGuard: at most 5 billion weights, generative only

- The task caps the model at 5B parameters and allows no external safety component
- A 5B model at 16 bits is 10 GB: it trains with QLoRA on a T4 and runs at 8 bits on one
- The adapter is the whole system. Its rank, data and training settings are the method section of your paper.
- Day 6 adds the preference step most refusal training uses

Notes: The 5B cap and the no-external-component rule are on the AfriGuard task card. 5 × 10⁹ × 2 bytes = 10 GB; at 4 bits, 2.5 GB.

---
title: The comparison your paper needs

| Row | What it shows |
|---|---|
| Majority class | The floor |
| Base model, zero-shot prompt | What you get for nothing |
| Few-shot prompt, order chosen on development data | What the cheap method reaches |
| Adapter | Your trained system |

- Same development and test split in every row
- Search the learning rate on development data, a few values
- Record trainable parameters, time, peak memory and the invalid-output rate
- A low loss on eight training examples shows the pipeline runs. It does not show the model generalises.

---
title: Fine-tuning can remove refusals

- Qi et al. (2023) fine-tuned aligned chat models and measured their safety behaviour afterwards
- Fine-tuning on benign data weakened it. The users did not intend that.
- Your adapter is a fine-tune

### The check for this course
- Fix one set of refusal checks before training
- Run it on the base checkpoint and on the adapted one
- Report counts for both, in every language you evaluate
- Keep prompt and response text out of the repository. Commit IDs and labels.

Notes: See the safety thread, SAFETY.md. Day 6 explains why the refusals are shallow enough to lose. Discussion prompt: which setting would you vary first, rank or learning rate, and why?

---
title: Today's milestone: the baseline note

- By tonight each team has run the organisers' baseline, or the simplest allowed system, on the development data
- Scored with the official scorer, beside the published score, with the split named
- The one-page note: command and commit, the two scores, your explanation of any gap, ten errors read and sorted, the one change for week 2
- A baseline below the published number is fine if the note says why. A baseline that was not run is not.

Notes: Assignment 1 in course/assignments/week1.md. Walk the room during the lab and ask each team which row of the comparison table they have.

---
type: big
title: Your few-shot prompt scores 0.61 and your adapter 0.63 on 200 development items. Which do you submit?

Notes: One item is half a point, so a 2-point gap is 4 items. Good answers ask for the spread over prompt orders and training seeds, the invalid-output rate, cost per prediction, and whether the task rules allow the prompted model. Day 12 gives the paired bootstrap for this comparison.

---
title: Lab: 40 minutes

- Open `course/tutorials/05_posttraining_2.ipynb`. NumPy only.
- Sections 1 to 4, together
  - Train a rank-2 adapter and check the base matrix is unchanged
  - Count the memory of full fine-tuning, LoRA and QLoRA for a 7B model, and the KV cache
  - Quantise a matrix per tensor and per channel, and watch one large channel break the shared scale
  - Predict each output before you run the cell
- Section 5, in pairs: write three functions until the tests pass
  - `lora_param_count` and `merge_lora`
  - `quantise_rows`, the per-row quantiser you would copy into a project
- While you work, I come round for each team's baseline score

---
title: Readings

### Before the next session (20 minutes)
- Hu et al., 2021. LoRA. Sections 1 and 4.1: the update and its initialisation.

### PEFT
- Houlsby et al., 2019. Adapters. Li and Liang, 2021. Prefix tuning. Lester et al., 2021. Prompt tuning.
- Ben Zaken et al., 2022. BitFit. Liao et al., 2023. PaFI. Agarwal et al., 2025. ID3.
- Lialin et al., 2023. Scaling Down to Scale Up: a guide to PEFT.

### Memory and its risks
- Dettmers et al., 2023. QLoRA. Sengupta et al., 2025. MonteCLoRA.
- Qi et al., 2023. Fine-tuning Aligned Language Models Compromises Safety.

Notes: Links are in the lecture notes.

---
title: Exit ticket

Write three lines and hand them in.

- One result you measured today, with its number
- The memory line of your plan: model, precision, weight memory, adapter rank
- The route your team will try first: encoder, prompt or adapter

Quiz 5 opens the next session: six questions, ten minutes.
