# Optional module 1 — Retrieval, tools and agents; efficient inference

[Course home](../../README.md) · Optional, self-study after day 13 · 120 minutes if taught · [Slides](../slides/x1_rag_efficiency.pptx) · [Notebook](../tutorials/x1_rag_efficiency.ipynb) · [Exercises](../exercises/x1_rag_efficiency.md) · [Quiz](../quizzes/x1_rag_efficiency.md)

## Learning outcomes

- Score retrieval and answers separately, and use oracle, shuffled and missing-evidence conditions to find which stage fails.
- Put a schema check, a provenance check and a step budget between a model's proposed tool call and its execution, and say why pass@k is not the accuracy of a vote.
- Work out weight memory and KV-cache memory for a model, decide which model and precision fit a free Colab GPU or a laptop, and quantise a weight matrix per channel.

## Session plan

| Minutes | Activity |
|---|---|
| 0–10 | Quiz 12 (interpretability and steering) |
| 10–35 | Slides 1–12: the problem, the retrieval pipeline, sparse and dense retrieval, metrics on the board, grounding, the four evidence conditions |
| 35–60 | Slides 13–32: pass@k and the vote on the board; the bounded loop, the dispatcher, injection; weight memory, the KV cache in powers of two, quantising one channel by hand |
| 60–65 | Break |
| 65–105 | [Notebook 13](../tutorials/x1_rag_efficiency.ipynb): sections 1–7 together, section 8 in pairs |
| 105–115 | Slide 33: the Hausa question; each team writes the memory line of its plan |
| 115–120 | Exit ticket: one measured result, the memory line, one thing the toy leaves out |

## Teaching notes

### The problem
A Task 6 question shows an image and asks about local culture, in Kiswahili or Amharic among other languages. A small vision-language model may never have seen the fact it needs. Task 7 ranks `meta-llama/Llama-3.1-8B-Instruct`, 8.03 billion weights, 16.1 GB at 16 bits, and a free Colab T4 has 15 GB. Days 4 to 7 changed weights and day 12 changed activations. Today the model stays fixed and the system around it changes: it can be handed evidence, given tools, or stored in fewer bits.

### A retrieval system is a pipeline
A retrieval-augmented generation (RAG) system indexes evidence, retrieves candidates, may rerank them, builds a context and generates an answer (Lewis et al., 2020). The language model is one stage of five. A fluent answer with a citation can still be unsupported, and a relevant document can still be ignored. Score each stage.

### Sparse, dense and hybrid retrieval
Sparse retrieval matches words, weighted by inverse document frequency. BM25 also saturates term frequency and corrects for document length. Dense retrieval compares learned vectors from an encoder (Karpukhin et al., 2020). It can recover a paraphrase, and a multilingual encoder can match a Swahili question to an English passage. It can fail on exact identifiers such as a name or a code. A hybrid system combines the two scores. A reranker scores each query-document pair jointly and is slower. The lab implements TF-IDF with cosine similarity, a sparse baseline. It does not implement BM25 or a neural retriever.

In the lab, queries that reuse the documents' words reach MRR 1.0. Six paraphrases reach MRR 0.5. "Where can I project slides?" misses a document about a projector, and "Maktaba inafunguliwa saa ngapi?" shares no word with an English document about the library.

### Chunking and index design
Each chunk keeps its source ID and enough context to be read alone. A small chunk can lose the noun a pronoun refers to. A large chunk adds noise and uses more of the context window. Overlapping chunks can inflate retrieval scores and return the same evidence twice. Keep reference documents apart from evaluation questions, and never index gold answers. Record the corpus version, the chunker, the encoder and the index settings.

### Retrieval metrics
With one relevant document per query, hit@k asks whether it is in the top $k$. With several relevant documents, recall@k is the retrieved relevant documents over all relevant ones. Mean reciprocal rank (MRR) averages $1/\text{rank}$ of the first relevant hit, with 0 when nothing relevant is retrieved. Say which of the three you report.

### Grounding and abstention
Generate with marked evidence and stable source IDs. Check three things for each answer: does it address the question, is the cited source relevant, and does the source support each factual claim. Abstain when the evidence is absent or contradictory, under a threshold chosen on development questions. A retrieval similarity is not a probability that the answer is right. In the lab, "Does the library offer medical treatment?" retrieves the library's opening hours with a score of 0.52 and the reader cites it.

### Controlled experiments
Compare five conditions on the same questions: no retrieval, retrieved context, oracle context (the gold document handed over), shuffled context (a wrong document), and missing evidence (the gold document removed from the index). If oracle context helps and retrieved context does not, fix retrieval. If neither helps, the reader or the task is the limit. Under shuffled and missing evidence the right behaviour is to abstain, so every answer there is unsupported.

In the lab, retrieval gives 6 correct sources out of 10 and oracle context gives 7. The reader abstains on 3 questions even with the gold document. With the gold document missing, it still cites a source for 2.

A long context window does not remove the need to retrieve. Liu et al. (2023) moved the relevant passage through a long context and found accuracy highest when it sat at the start or the end and lowest in the middle. Every passage in the prompt also fills the KV cache, which is the memory arithmetic of the third part.

### More inference can change the result
A model can spend extra computation by writing a longer answer, sampling several candidates, verifying, or calling tools. Compare them under one declared budget of tokens, time or money. pass@k counts a question as solved if any of $k$ samples is right (Chen et al., 2021), which assumes an oracle that recognises the right one. A deployed system has no such oracle. Self-consistency samples several reasoning paths and takes a majority vote over the final answers (Wang et al., 2022). The vote helps when wrong answers disagree with each other and hurts when they agree. A written chain of thought can help a model solve a problem; it is not a guaranteed account of the computation that produced the answer, so do not reward its length.

### A bounded agent loop
A controller proposes an action. A dispatcher checks the tool name against an allow-list and the arguments against a schema. The tool runs and returns an observation. The controller decides whether to continue. ReAct (Yao et al., 2022) is this loop with a language model as controller, writing a thought before each action. Cap the number of steps and return a named failure when the budget runs out. Log every action and outcome. An agent is worth building when the task needs a fact or a computation the model cannot supply and the tool's output can be checked; a classification task like Task 12 needs none of this.

A tool schema holds more than a name: typed arguments, allowed ranges, required fields, and rejection of unexpected fields. Never execute Python from a generated string. A calculator with named operations is enough for the lesson.

### Prompt injection and tool boundaries
A retrieved page, an image or a tool response can contain text written as an instruction. Greshake et al. (2023) call this indirect prompt injection: the attacker never talks to the model and plants the text where the system will retrieve it. Treat everything that comes back from a retriever or a tool as data. In the lab a poisoned document carries a well-formed call to an allowed tool, and the dispatcher accepts it. The guard that works is provenance: the agent runs only calls the controller proposed. Give tools the least privilege that does the job, and ask a person before any action with side effects. Test malicious and malformed proposals, duplicate calls, an exhausted budget and inappropriate actions beside ordinary success.

### What consumes memory
Weights are one part. At inference, add activations, temporary workspace, the key/value (KV) cache and the serving runtime. Training also holds gradients and optimiser state, which is why LoRA on day 5 trained few weights. A dense model with $N$ weights at $b$ bits each needs $Nb/8$ bytes for weights, before scales, metadata and any layers left unquantised.

For batch $B$, cached length $T$, $L$ layers, $H_{kv}$ key/value heads of dimension $d_h$ and $s$ bytes per number, the cache holds

$$
M_{KV}=2\,B\,T\,L\,H_{kv}\,d_h\,s \text{ bytes.}
$$

The leading 2 counts keys and values. Grouped-query attention lets several query heads share one KV head, which lowers $H_{kv}$. Llama-3.1-8B has 32 layers and 32 query heads that share 8 KV heads of dimension 128. At 16 bits and 4,096 tokens the cache is $2^{29}$ bytes, or 0.5 GiB. At the full 131,072-token context it is 16 GiB, as large as the weights. In common 4-bit set-ups the weights are 4-bit and the cache stays at 16 bits.

### What fits
Ideal weight memory in GB, from $N b/8$. The fit rule is the course's assumption: keep 3 GB free on a 15 GB T4 for activations, cache, runtime and quantisation overhead, and allow the model 4 GB on a laptop with 8 GB of memory.

| Model (nominal size) | 16-bit | 8-bit | 4-bit | Free Colab T4 | 8 GB laptop |
|---|---|---|---|---|---|
| SmolVLM-256M, SmolVLM-500M | 0.5, 1.0 | 0.26, 0.5 | 0.13, 0.25 | Any precision | Any precision |
| Gemma 3 1B | 2.0 | 1.0 | 0.5 | Any precision | 16-bit or lower |
| SmolVLM 2.2B | 4.4 | 2.2 | 1.1 | Any precision | 8-bit or 4-bit |
| Gemma 3 4B | 8.0 | 4.0 | 2.0 | 16-bit or lower | 4-bit |
| Llama-3.1-8B | 16.1 | 8.0 | 4.0 | 8-bit or 4-bit | Does not fit |
| Gemma 3 12B | 24.0 | 12.0 | 6.0 | 4-bit | Does not fit |

A CPU runs 32-bit floats by default, which doubles the 16-bit column. Low-bit inference on a CPU needs a runtime with kernels for it, such as llama.cpp. A model that fits may still be too slow to finish a development run, and the table says nothing about speed.

### Prefill and decode
Prefill processes the whole prompt in parallel and fills the cache. Decode then produces one token at a time, each step reading the whole cache. Report time to first token apart from output tokens per second. A timing needs the device, batch size, input length, output length, a warm-up run, and a synchronisation call on a GPU before the clock is read. A larger batch raises throughput and makes each request wait longer. FlashAttention (Dao et al., 2022) computes exact attention in blocks that fit in fast on-chip memory. PagedAttention (Kwon et al., 2023) stores the cache in fixed-size blocks so that many sequences of different lengths waste less memory. Neither gives a fixed speedup on every device.

### Quantisation
Symmetric per-channel quantisation at $b$ bits takes each channel $c$ of a weight matrix and computes

$$
s_c=\frac{\max|W_c|}{2^{b-1}-1},\qquad q=\mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{W}{s_c}\right)\right),\qquad \hat W=s_c\,q .
$$

A channel of zeros would give $s_c=0$, so set its scale to 1. Each reconstructed weight is within $s_c/2$ of the original. One scale for the whole tensor is set by its largest channel. In the lab, one output channel is 30 times larger than the rest; at 4 bits with a shared scale every weight in the other 31 channels rounds to zero. Per-channel scales lower the weight error from 1.20 to 0.23 at 4 bits and from 0.0205 to 0.0006 at 8 bits. They cost one stored scale per channel.

Weight error is not task accuracy. Evaluate the outputs, in every language you serve. Libraries that load 4-bit models, such as bitsandbytes, use non-uniform levels (NF4, from the QLoRA paper) and compute in 16 bits; the principle of a few levels and a scale is the same.

### After LoRA: merge or keep apart
A LoRA adapter from day 5 adds $BA$ to a frozen matrix $W$. For deployment you can store $W+BA$ once (merged: no extra multiply, one adapter per copy of the weights) or keep the base shared and apply the adapter per request (one extra small multiply per layer). Merging into a 4-bit base means dequantising, adding and requantising, and the rounding moves; a QLoRA adapter was trained against the 4-bit base, so score the merged model before shipping it. The paper names the base model, precision, adapter rank and whether it was merged.

### Capstone links
Retrieval of cultural facts is a candidate improvement for Task 6; ask the organisers about external data before building an index. Every team writes the memory line of its plan. Task 7 teams prototype at 4 bits and the organisers run full precision, so the steering vector's transfer across precisions has to be measured on a model that loads at both.

## Worked example

**Retrieval.** For relevant-document ranks [1, 3, missing, 2], MRR $=(1+1/3+0+1/2)/4=0.458$ and hit@2 $=2/4$.

**Locating the failure.** Answer accuracy of 75% with oracle evidence and 25% with retrieved evidence points at retrieval or context selection. Run the shuffled condition next: if accuracy stays at 25% with a wrong document, the reader was answering from memory all along.

**pass@k and the vote.** With independent samples each right with probability $p=0.4$, pass@4 $=1-0.6^4=0.870$. With three samples and wrong answers that all agree, the vote is right when at least two samples are right: $p^3+3p^2(1-p)=0.352$, below one sample's 0.4.

**KV cache.** For $B=1$, $T=4096$, $L=24$, $H_{kv}=8$, $d_h=64$ and $s=2$ bytes, the cache is 201,326,592 bytes, or 192 MiB. For Llama-3.1-8B at the same length ($L=32$, $H_{kv}=8$, $d_h=128$) it is $2^{29}$ bytes, or 0.5 GiB; a batch of 8 needs 4 GiB.

**Quantising one channel.** Weights $(0.52, -1.4, 0.71)$ at 4 bits: $q_{\max}=7$ and $s=1.4/7=0.2$. Dividing gives $(2.6, -7, 3.55)$, which rounds to $(3, -7, 4)$, and $\hat W=(0.6, -1.4, 0.8)$. The errors are 0.08, 0 and 0.09, each under $s/2=0.1$. If another channel of the same tensor has a largest weight of 30 and the scale is shared, $s=30/7=4.29$ and all three weights round to 0.

## Guided tutorial

**Question:** When a retrieval system gives a wrong answer, which stage failed? What must stand between a proposed tool call and its execution? And which model and precision fit your hardware?

The notebook indexes four invented campus rules with TF-IDF, scores verbatim and paraphrased queries, extracts a cited sentence or abstains, and answers ten questions under four evidence conditions. It then runs a schema-checked calculator dispatcher against a poisoned document, writes out the KV cache for Llama-3.1-8B, and quantises a matrix per tensor and per channel at 4 and 8 bits. Students write `mrr` and `kv_cache_bytes` against tests. The reader copies a sentence, the controller is a script and the matrices are random, so the lab says nothing about a real model.

**Shared-task path:** Task 6 teams draft the retrieval experiment for their plan: the passages to index, the encoder, and the no-retrieval, retrieved and oracle rows on development questions. Every team writes the memory line of its plan. For a real timing, use `extensions/hf_text.py` on a declared device; feed any proposed call through the validator, never into `eval` or a shell. See the [extension guide](../extensions/README.md).

## Practical questions

1. Can a correct answer have an incorrect citation?
2. A retrieved document contains a well-formed call to an allowed tool. Which guard stops it, and why is the schema not enough?
3. Why does four-bit weight storage not make all inference memory four-bit?

## After class

Complete the [exercise sheet](../exercises/x1_rag_efficiency.md) in 45–60 minutes. Read sections 1–3 of the RAG paper and sections 1–3 of the QLoRA paper before the next session (20 minutes). [Quiz 13](../quizzes/x1_rag_efficiency.md) opens day 15. The paper, package and defence are due at the end of day 15.

## Readings

**Required**
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (Lewis et al., 2020). Sections 1–3: a retriever and a generator trained as one system.
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (Dettmers et al., 2023). Sections 1–3: 4-bit storage with 16-bit computation, the set-up most teams will load.

**Retrieval**
- [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906) (Karpukhin et al., 2020). The two-encoder retriever and its comparison with BM25.
- [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) (Liu et al., 2023). Where evidence sits in the context changes accuracy.
- [AfriQA: Cross-lingual Open-Retrieval Question Answering for African Languages](https://arxiv.org/abs/2305.06897) (Ogundepo et al., 2023). Questions in 10 African languages with answers in other-language text; the nearest benchmark to a Task 6 retrieval system.

**Test-time compute, tools and safety**
- [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) (Wang et al., 2022). Sample, then vote; read the method and one results table.
- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) (Yao et al., 2022). The thought, action, observation loop.
- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) (Chen et al., 2021). Section 2 defines pass@k.
- [Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection](https://arxiv.org/abs/2302.12173) (Greshake et al., 2023). Sections 1–3: how planted text reaches a model through retrieval.

**Memory and compression**
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) (Dao et al., 2022). Section 3.1: why the attention matrix need not be stored.
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (Kwon et al., 2023). Sections 3–4: where KV-cache memory is wasted and how paging recovers it.
- [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339) (Dettmers et al., 2022). Outlier features, the real-model version of the lab's large channel.
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323) (Frantar et al., 2022). Quantisation that corrects the remaining weights for each rounding error.
