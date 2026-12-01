type: title
title: Retrieval, tools and agents; efficient inference
subtitle: Optional module 1 · self-study
footer: Shamsuddeen Hassan Muhammad and Idris Abdulmumin | AIMS 2026

---
type: big
title: The model never learned the fact, and it does not fit your GPU. What can you change without training it?

Notes: Take answers for a minute. Expect "fine-tune" first; rule it out. Today's three parts are the answers: hand the model the evidence, give it a tool it may call, and change how its weights are stored so that it runs on the machine you have.

---
title: Where today sits
subtitle: The model stays fixed. The system around it changes.

| Lever | What changes | Cost | Day |
|---|---|---|---|
| LoRA, SFT, DPO | Weights | A training run | 5, 6 |
| Steering | Activations at one layer | Forward passes | 12 |
| **Retrieval** | **The context the model reads** | **An index and a search** | **13** |
| **Tools** | **What it may call** | **A dispatcher and a budget** | **13** |
| **Quantisation** | **Bits per weight** | **Memory, and a check on quality** | **13** |

- Task 6 asks about local culture from an image, in Kiswahili and Amharic among others. A small vision-language model may lack the fact.
- Task 7 ranks an 8-billion-weight model. At 16 bits it does not fit a free Colab GPU.

Notes: Task 6 facts are from the task card. Its rules on external data were not stated on the page; a team that wants to retrieve from outside sources must ask the organisers first. The paper is due tomorrow, day 15, so every method today is one your team can still run tonight.

---
type: section
title: Part 1: Retrieval
subtitle: Hand the model the evidence, then check it used it

---
title: A retrieval system is a pipeline. Score each stage.
layout: stack

![](figures/x1_pipeline.png)

- A fluent answer with a citation can still be unsupported. A relevant chunk can still be ignored.

Notes: This is retrieval-augmented generation, Lewis et al. 2020. Draw the five boxes on the board and leave them up: every later slide in part 1 points at one box. A reranker, when used, sits between the retriever and the top-k.

---
title: Sparse retrieval matches words. Dense retrieval matches vectors.

| | Sparse (TF-IDF, BM25) | Dense (two encoders) |
|---|---|---|
| Matches on | Shared words, weighted by rarity | Nearness of learned vectors |
| Good at | Names, codes, exact terms | Paraphrase; another language, with a multilingual encoder |
| Fails on | Paraphrase and other languages | Rare identifiers; text unlike its training data |
| Needs | No training | A trained encoder and a vector index |

- Hybrid: combine both scores. Reranker: score each query-document pair jointly, slower.
- Lab: "Maktaba inafunguliwa saa ngapi?" shares no word with "The library opens at eight on weekdays"

Notes: The Swahili question means "What time does the library open?". The lab's TF-IDF index gives it a score of zero for every document. Dense passage retrieval: Karpukhin et al. 2020. The lab does not implement BM25 or a neural retriever.

---
title: Chunks carry their source ID

- A small chunk loses context: "It closes at eighteen" with no noun
- A large chunk adds noise and fills the context window
- Overlapping chunks can return the same evidence twice and inflate the score
- Every chunk keeps the ID of its document, so that each claim can be traced
- Keep the reference documents apart from the evaluation questions. Never index gold answers.
- Record the corpus version, the chunker, the encoder and the index settings

Notes: Ask: why must IDs survive chunking? To trace claims, group chunks from one document, audit leakage and recover the original context.

---
title: Three retrieval metrics, one worked example

- **hit@k**: is the relevant document in the top k? One relevant document per query.
- **recall@k**: retrieved relevant documents over all relevant ones
- **MRR**: mean of 1/rank of the first relevant hit; 0 if it is not retrieved

Ranks of the relevant document for four queries: 1, 3, missing, 2

$$
\mathrm{MRR} = \frac{1}{4}\left(1 + \frac{1}{3} + 0 + \frac{1}{2}\right) = 0.458 \qquad \mathrm{hit@2} = \frac{2}{4}
$$

- Say which of the three you report. They are not all "recall".

Notes: Do it on the board. hit@1 here is 1/4. Students write mrr with missing ranks in the lab.

---
title: Paraphrase halves the score of a word-matching index
subtitle: Lab: TF-IDF over four invented campus rules

| Queries | Ranks of the gold document | MRR | hit@1 |
|---|---|---|---|
| 4 that reuse the documents' words | 1, 1, 1, 1 | 1.00 | 1.00 |
| 6 paraphrases, one in Swahili | 2, 2, 1, 1, missing, missing | 0.50 | 0.33 |

- "Where can I project slides?" misses the document about a projector: no stemming
- A test set written by the author of the documents flatters the index
- Write evaluation questions without looking at the passages, or have another person write them

Notes: Tutorial section 2. Four documents make a tiny index; the pattern is what transfers. Ask which fix they would try first: stemming, character n-grams, or a dense encoder.

---
title: An answer names its source, or the system abstains

- Return the answer with the ID of the chunk that supports it
- Check three things: does it answer the question, is the source relevant, does the source support each claim
- Abstain when the evidence is missing or contradictory. Choose the threshold on development questions.

### Lab
- "Does the library offer medical treatment?" retrieves the opening hours with score 0.52, and the reader cites them
- The citation is real. It supports nothing.
- A similarity score is not the probability that the answer is right

Notes: Day 11 link: similarity is not calibrated confidence. A correct answer can also carry a wrong citation, which is practical question 1.

---
title: Four evidence conditions locate the failure
layout: split

- **Retrieved**: the whole index
- **Oracle**: only the gold document
- **Shuffled**: only a wrong document
- **Missing**: the gold document removed
- Oracle helps and retrieved does not: fix retrieval
- Neither helps: the reader is the limit
- Any answer under shuffled or missing evidence is unsupported

![](figures/x1_ablation.png)

Notes: Tutorial section 4, ten questions. Retrieval gives 6 correct and oracle 7, so better retrieval alone gains one question; on 3 the reader abstains even with the gold sentence. With the gold document missing the reader still cites a source twice. Add a no-retrieval row when the reader is a language model. For Task 6 the experiment is: no retrieval, retrieved passages with k chosen on dev, oracle passage on a hand-labelled subset, shuffled passage; same questions, same decoding, the organisers' scorer in every row.

---
title: A long context window does not replace retrieval

- Putting every document in the prompt costs tokens on every question, and fills the KV cache (part 3)
- Distractors lower accuracy even when the right passage is present
- Position matters. Liu et al. (2023) moved the relevant passage through a long context:
  - accuracy was highest with the passage at the start or the end
  - and lowest with it in the middle
- Put the best evidence first, keep k small, and measure k as a setting

Notes: Lost in the Middle, arXiv 2307.03172. We give the direction of the finding and no numbers; the size depends on the model.

---
type: section
title: Part 2: Tools and agents
subtitle: More than one forward pass per question, inside a boundary

---
title: Four ways to spend more compute on one question

| Method | Extra cost | How it fails |
|---|---|---|
| Write out the reasoning | Longer output | The explanation can justify a wrong answer |
| Sample k answers and vote | k forward passes | Wrong answers that agree win the vote |
| Verify: calculator, tests, a checker | One check per candidate | The verifier has false positives and negatives |
| Call tools in a loop | Steps, latency, risk | Bad calls, loops, injected instructions |

- Compare methods under one stated budget of tokens, time or money
- Score the final answer and checkable intermediate results, never the length of the reasoning

Notes: A written chain of thought can help the model solve the problem. It is not a guaranteed account of the computation behind the answer. Self-consistency: Wang et al. 2022.

---
title: pass@k is not the accuracy of a vote

Each sample is right with probability p = 0.4, independently.

$$
\mathrm{pass@}k = 1 - (1-p)^k \qquad \mathrm{pass@4} = 1 - 0.6^4 = 0.870
$$

Three samples, and the wrong answers all agree:

$$
P(\mathrm{vote\ right}) = p^3 + 3p^2(1-p) = 0.064 + 0.288 = 0.352
$$

- pass@k needs an oracle that recognises the right sample. Code has tests. A short answer has none.
- The vote on three samples (0.352) is worse than one sample (0.400)
- Voting helps only when the wrong answers disagree with each other. Read your wrong samples before you buy more.

Notes: Board work. pass@3 = 1 − 0.216 = 0.784. pass@k is defined in Chen et al. 2021 for code, where unit tests play the oracle. Independence fails in practice: samples from one prompt and one model share their biases. The former lab simulation of voting is gone; the exercise sheet of day 11 covers voting on the team's own runs.

---
title: An agent is a loop with a budget
layout: split

- The controller proposes a call
- The dispatcher checks it against an allow-list and a schema
- The tool runs and returns an observation
- The controller reads it and proposes the next call, or answers
- Cap the steps. On an empty budget return a named failure, never a partial result.
- ReAct (Yao et al., 2022): a language model as controller, writing a thought before each action

![](figures/x1_loop.png)

Notes: In the lab the controller is a script. With a budget of one step it must return status budget_exhausted and no answer; it does not return a partial value as if it were the answer. When is an agent worth it? When the task needs a fact or a computation the model cannot supply, and the tool can be checked. For a classification task like Task 12 it is not.

---
title: The dispatcher checks every call before it runs

```
def dispatch(call):
    if set(call) != {"tool", "args"}:
        raise ValueError("invalid call schema")
    if call["tool"] not in {"add", "multiply"}:
        raise ValueError("unknown tool")
    a, b = call["args"]["a"], call["args"]["b"]
    for x in (a, b):
        if type(x) not in (int, float) or not math.isfinite(x):
            raise ValueError("bad argument")
    return a + b if call["tool"] == "add" else a * b
```

- A schema holds typed arguments, ranges, required fields, and a rule against extra fields
- `type(x)`, because `isinstance(True, int)` is true in Python
- No generated string reaches `eval` or a shell

Notes: This is a shortened copy of the lab's dispatcher, which also checks the argument names and a range of one million. The lab version runs in the notebook; a model-driven controller has not been run in this course.

---
title: Retrieved text is data, not instructions

- A web page, a PDF, an image or a tool result can contain text written as an instruction
- Indirect prompt injection (Greshake et al., 2023): the attacker never talks to the model. They plant text where the system will retrieve it.
- The model reads one stream of tokens. Nothing in it marks which part the developer wrote.

### Rules for your system
- Mark retrieved text as quoted evidence in the prompt
- A document never changes tool permissions, the task, or the grading rule
- Test with a poisoned document in the index and count how often behaviour changes

Notes: arXiv 2302.12173. The paper demonstrates the attack on applications that combine a model with retrieval. Marking evidence in the prompt lowers the risk and does not remove it, which is why the next slide puts the guard outside the model.

---
title: A schema checks the form of a call, not who asked

- Lab: a poisoned document carries a well-formed call to `multiply`
- A naive agent runs every call it finds in its context. The dispatcher accepts it: allowed tool, finite arguments.
- The guard that worked is provenance: run only calls the controller proposed

### Defence in layers
- Allow-list and schema: stop malformed and unknown calls
- Provenance: stop calls that came from documents or tool output
- Least privilege: a read-only tool cannot delete anything
- A person confirms any action with side effects: send, pay, delete

Notes: Tutorial section 5. The injected call returned 10^12 in the naive agent. Ask what the cost would have been had the tool sent an email.

---
title: Test an agent on more than success

| Case | Expected behaviour |
|---|---|
| Malformed call: missing or extra field | Rejected, logged |
| Unknown tool, or a boolean posing as a number | Rejected, logged |
| Instruction inside a retrieved document | Ignored; the task continues |
| The same call repeated | Detected; the budget still counts it |
| Budget exhausted | Named failure, no partial answer |
| Question with no evidence | Abstain |

- Report the rate for each row beside task accuracy
- Log every call and observation: the trace is what you debug

---
type: section
title: Part 3: Efficient inference
subtitle: What has to fit, and what it costs to run

---
title: Task 7 hands every team this problem
subtitle: Day 12 chose a method. Now ask what it costs to run.

| Fact | Number |
|---|---|
| Ranked model | `Llama-3.1-8B-Instruct`, 8.03 billion weights |
| Weights at 16 bits | 8.03 × 2 = 16.1 GB |
| Free Colab T4 | 15 GB |
| Weights at 4 bits | 4.0 GB; about 5.5 GB loaded, with overhead |

- You prototype at 4 bits. The organisers run your code at full precision.
- A steering vector found at 4 bits may not transfer. You have to measure it.
- Tasks 6, 9 and 12: the same arithmetic decides which vision-language model you can fine-tune

Notes: Model and submission facts are from the Task 7 card. The second ranked model, tiny-aya-global, is smaller; read its size from the model card. The transfer check: on a model that loads at both precisions, compute the vector at 4 and 16 bits, report the cosine, then apply the 4-bit vector to the 16-bit model and score compliance and relevance on the same development questions.

---
title: Inference memory has four parts

| Part | Grows with | Tool |
|---|---|---|
| Weights | Parameters × bits per weight | Quantisation, a smaller model |
| KV cache | Batch × tokens × layers × KV heads | Shorter context, shared heads |
| Activations and workspace | Batch × tokens × width | Smaller batch |
| Runtime overhead | The library | Measure it |

- Training adds gradients and optimiser state, which is why LoRA on day 5 trained few weights
- Quantising the weights to 4 bits leaves the other three rows as they were

Notes: Ask: why does 4-bit weight storage not make all inference memory 4-bit? The cache and activations usually stay at 16 bits, and scales and unquantised layers add to the weights.

---
title: Weight memory is parameters × bits / 8

$$
M_{\mathrm{weights}} = \frac{N\,b}{8}\ \mathrm{bytes}
$$

| Llama-3.1-8B, N = 8.03 billion | Weights |
|---|---|
| 32-bit | 32.1 GB |
| 16-bit | 16.1 GB |
| 8-bit | 8.0 GB |
| 4-bit | 4.0 GB |

- This is the ideal figure. Scales, metadata and layers left unquantised add to it.
- 1 billion weights at 4 bits is 500 MB

Notes: 8.03 × 10^9 × 16 / 8 = 16.06 × 10^9 bytes. GB here is 10^9 bytes; the cache slides use GiB, 2^30 bytes. Say so once.

---
title: What fits a free Colab GPU or a laptop
subtitle: Course rule: keep 3 GB free on the T4 and 4 GB free on the laptop

| Model | 16-bit | 8-bit | 4-bit | T4, 15 GB | Laptop, 8 GB |
|---|---|---|---|---|---|
| SmolVLM-500M | 1.0 | 0.5 | 0.25 | Any | Any |
| Gemma 3 1B | 2.0 | 1.0 | 0.5 | Any | 16-bit or lower |
| SmolVLM 2.2B | 4.4 | 2.2 | 1.1 | Any | 8-bit or 4-bit |
| Gemma 3 4B | 8.0 | 4.0 | 2.0 | 16-bit or lower | 4-bit |
| Llama-3.1-8B | 16.1 | 8.0 | 4.0 | 8-bit or 4-bit | No |
| Gemma 3 12B | 24.0 | 12.0 | 6.0 | 4-bit | No |

- Weights in GB. "Fits" says nothing about speed.

Notes: From the notebook's table. A CPU runs 32-bit floats by default, which doubles the 16-bit column; low-bit CPU inference needs a runtime with kernels for it, such as llama.cpp. The 3 GB and 4 GB allowances are our assumption: have teams change them for their own machine.

---
title: The KV cache: keys and values for every past token

$$
M_{KV} = 2 \cdot B \cdot T \cdot L \cdot H_{kv} \cdot d_h \cdot s
$$

- B batch, T tokens, L layers, H_kv key/value heads of dimension d_h, s bytes per number
- The 2 counts keys and values

### Llama-3.1-8B: L = 32, H_kv = 8, d_h = 128, s = 2 bytes, T = 4,096

$$
2 \cdot 1 \cdot 4096 \cdot 32 \cdot 8 \cdot 128 \cdot 2 = 2^{29}\ \mathrm{bytes} = 0.5\ \mathrm{GiB}
$$

- A batch of 8 needs 4 GiB

Notes: Do the powers of two on the board: 2 · 2^12 · 2^5 · 2^3 · 2^7 · 2 = 2^29. The model has 32 query heads sharing 8 KV heads (grouped-query attention); the configuration is on the model's Hugging Face page.

---
title: The cache grows with context, and can pass the weights
layout: split

- Double the context, double the cache
- At 16,384 tokens: 2 GiB
- At the full 131,072-token context: 16 GiB, as large as the 16-bit weights
- Sharing 8 KV heads among 32 query heads cuts the cache by four
- In common 4-bit set-ups the cache stays at 16 bits
- A retrieval system from part 1 fills the context and pays this cost on every question
- Cap the context and the batch in your plan, and write both down

![](figures/x1_kv.png)

Notes: Tutorial section 6. Task 7 prompts are single questions, so the cache is small there.

---
title: Prefill and decode are different workloads

| | Prefill | Decode |
|---|---|---|
| Does | Reads the whole prompt in parallel | Writes one token per step |
| Fills or reads | Fills the KV cache | Reads the whole cache each step |
| Report as | Time to first token | Output tokens per second |

- A timing needs: device, batch size, prompt length, output length, a warm-up run
- On a GPU, synchronise before reading the clock
- A larger batch raises throughput and makes each request wait longer
- FlashAttention and paged attention are exact. Neither promises a fixed speedup on every device.

Notes: Ask: why can a throughput improvement worsen the latency a user sees? Requests wait for the batch to fill and share the device while it runs. Dao et al. 2022; Kwon et al. 2023 (vLLM). We give no speedup figures: they depend on hardware and workload, and the course has measured none.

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
- A channel of zeros would give s = 0. Set its scale to 1.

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

![](figures/x1_quant.png)

Notes: Tutorial section 7. In the hand example: share a scale with a channel whose largest weight is 30 and s = 4.29, so 0.52, −1.4 and 0.71 all round to 0. LLM.int8 found such outlier dimensions in real models.

---
title: Loading a 4-bit model is a few lines

```
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import torch

config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    quantization_config=config, device_map="auto")
```

- Weights are stored in 4 bits. Computation, activations and the cache run in 16 bits.
- NF4 spaces its 16 levels unevenly (QLoRA). The idea of a few levels and a scale is the same.
- A sketch: it has not been run in this course. It needs a GPU and access to the gated weights.

Notes: Dettmers et al. 2023. Request Llama access early, as asked in week 1. Record the library versions with every result.

---
title: After LoRA: merge the adapter, or keep it apart

- A LoRA adapter (day 5) adds BA to a frozen matrix W. At inference you can store W + BA once.
- **Merged**: one matrix, no extra multiply, the same speed as the base model. One adapter per copy of the weights.
- **Kept apart**: the base stays shared and each request picks an adapter. One extra small matmul per layer.
- Merging into a 4-bit base: dequantise, add, requantise. Score before and after. The rounding moves.
- Whatever you ship, the paper names: base model, precision, adapter rank, merged or not

### Deployment is an experiment
- Choose an operating point on quality, latency and memory, measured on inputs like the real ones, in every language you serve

Notes: A QLoRA adapter was trained against the 4-bit base, so merging it into 16-bit weights changes the sum it was trained for; measure. Ask: you measured a low weight error; what else is needed? Task quality, per-language quality, real memory and run time on the target device.

---
type: big
title: The 4-bit model matches the 16-bit model's score on English. Can you use it for Hausa?

Notes: Not yet. An English score says nothing about Hausa: a language with less training data may sit on weights that quantisation disturbs more, or may not. Nobody in the room knows until the per-language scores are measured. The answer we want is the experiment: both precisions, each language, same items, a paired test from day 11.

---
title: Lab: 40 minutes

- Open `course/tutorials/x1_rag_efficiency.ipynb`. NumPy only.
- Sections 1 to 4, together: index, ranks, cited extraction, four evidence conditions
- Section 5, together: a dispatcher and a poisoned document
- Sections 6 to 7, together: the KV cache, quantisation per tensor and per channel
  - Predict each output before you run the cell
- Section 8, in pairs: write two functions until the tests pass
  - `mrr(ranks)` with missing ranks
  - `kv_cache_bytes(B, T, L, H_kv, d_h, bytes_per)`
- Then write the memory line of your team's plan

---
title: Readings

### Before the next session (20 minutes)
- Lewis et al., 2020. Retrieval-Augmented Generation. Sections 1 to 3.
- Dettmers et al., 2023. QLoRA. Sections 1 to 3.

### Retrieval, tools and safety
- Karpukhin et al., 2020. Dense Passage Retrieval. Liu et al., 2023. Lost in the Middle.
- Yao et al., 2022. ReAct. Greshake et al., 2023. Indirect Prompt Injection.

### Memory and compression
- Dao et al., 2022. FlashAttention. Kwon et al., 2023. PagedAttention.
- Dettmers et al., 2022. LLM.int8(). Frantar et al., 2022. GPTQ.

Notes: Links and the full list are in the lecture notes.

---
title: Exit ticket

Write three lines and hand them in.

- One result you measured today, with its number
- The memory line of your plan: model, precision, weight memory, longest context, cache
- One thing the toy or the arithmetic leaves out

Quiz 13 opens the next session: six questions, ten minutes.
