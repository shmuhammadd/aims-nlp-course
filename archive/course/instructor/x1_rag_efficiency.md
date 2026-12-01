# Lecture 13 — instructor guide

Keep this file private if the cohort can see the repository. Change the numbers in quiz questions 5 and 6 and exercise 1 before reusing them for marks.

This session merges the former retrieval-and-agents session and the former efficiency session. It carries three parts in 50 minutes of slides, so keep to the four board calculations (MRR, pass@k against the vote, the KV cache, one quantised channel) and move the rest to the lab.

## Teaching the session

- Draw the five-box pipeline on the board at the start and leave it up. Point at a box for every slide in part 1.
- Do MRR for ranks 1, 3, missing, 2 on the board. Ask what a missing rank contributes before writing the 0.
- Do pass@4 and the three-sample vote side by side, with $p=0.4$. The class expects voting to help. Let the 0.352 surprise them.
- Ask the class to predict the "missing" bar of the evidence figure before showing it. Most predict ten abstentions; the lab gives eight and two wrong citations.
- Common confusion: a citation is taken as proof of support. The medical-treatment query breaks that.
- Common confusion: a schema check is taken as a security boundary. Section 5 of the lab shows a valid injected call passing it.
- Open part 3 with 16.1 GB against 15 GB. Do the Llama KV-cache product in powers of two: $2\cdot2^{12}\cdot2^{5}\cdot2^{3}\cdot2^{7}\cdot2=2^{29}$ bytes.
- Quantise $(0.52, -1.4, 0.71)$ by hand before showing the table. Then ask what happens if the scale is set by a weight of 30 elsewhere in the tensor.
- Say once that GB means $10^9$ bytes on the weight slides and GiB means $2^{30}$ bytes on the cache slides.
- Common confusion: a 4-bit model is assumed to use a quarter of all memory. Only the weights shrink.
- The dispatcher slide and the 4-bit loading slide are sketches; no model-driven agent and no 4-bit model has been run in this course. The 5.5 GB figure for a loaded 4-bit Llama-3.1-8B is a working estimate; ask the first team that loads it to report the measured peak.
- Task 6 teams must confirm the rules on external data with the organisers before building an index. Say this twice.
- The paper is due tomorrow. Keep the last ten minutes for each team to write its memory line; that line goes straight into the paper's system section.

## Practical questions

**1.** Yes. Correctness and support are separate: the answer can be right from the model's memory while the cited passage says nothing about it.

**2.** Provenance: the agent runs only calls the controller proposed. The schema checks the form of a call (tool name, argument names, types, ranges) and cannot tell who asked for it; a well-formed injected call passes it.

**3.** The KV cache and activations usually stay at 16 bits, and scales, metadata, unquantised layers and the runtime's workspace are added to the weights.

## Notebook

Solutions for the two stub cells are in [solutions/x1_rag_efficiency.py](solutions/x1_rag_efficiency.py). `python scripts/run_notebooks.py --only x1_rag_efficiency` runs the notebook with those solutions in place of the stubs.

Reference outputs (seed 42): top two for the first query are D2 at 0.62 and D1 at 0.11. Verbatim queries: ranks 1, 1, 1, 1, MRR 1.0. Paraphrases: ranks 2, 2, 1, 1, missing, missing; MRR 0.5, hit@1 0.33, hit@2 0.67. The medical-treatment query returns D1 at 0.52. Evidence conditions as (correct, abstained, wrong source): retrieved (6, 2, 2), oracle (7, 3, 0), shuffled (0, 10, 0), missing (0, 8, 2). The dispatcher returns 56 and rejects the three bad calls; the naive agent returns 10¹² from the injected call and the guarded agent returns `[12, 'ignored: call found in document']`; `validate_call` accepts 2 and rejects 6. KV cache: 192 MiB for the 24-layer example; Llama-3.1-8B 0.125, 0.5, 2 and 16 GiB at 1,024, 4,096, 16,384 and 131,072 tokens. Weight error at 4 bits: 1.198 per tensor, 0.232 per channel; at 8 bits: 0.0205 and 0.00061. Output error: 78.5, 15.4, 1.33, 0.036. Share rounded to zero outside channel 0 at 4 bits per tensor: 1.0. Row-wise matrix `V`: mean squared error 2.2997 at 4 bits and 0.0070 at 8 bits. Your-turn A prints MRR 0.5 on the paraphrase queries; B prints 4.0 GiB for Llama-3.1-8B at batch 8.

## Exercise sheet

**Exercise 1.** a. MRR $=(0.5+1+0.25+0+0.333)/5=0.417$; hit@1 $=1/5=0.2$; hit@3 $=3/5=0.6$. b. Cache: $2\times2\times8192\times32\times4\times128\times2=1{,}073{,}741{,}824$ bytes $=1$ GiB. Quantisation: $q_{\max}=7$, $s=2.1/7=0.3$; dividing gives $(3.33, -1.17, 7)$, integers $(3, -1, 7)$, reconstruction $(0.9, -0.3, 2.1)$; errors 0.10, 0.05 and 0, and the largest, 0.10, is under $s/2=0.15$. One point per part.

**Exercise 2.** a. With `#word#` padding and the same TF-IDF weighting, the reference run gives paraphrase ranks 4, 1, 1, 1, 1, missing: MRR 0.708 and hit@1 0.667, up from 0.5 and 0.333. "project" now matches "projector". The Swahili question still shares no trigram with the gold document, and the first paraphrase drops from rank 2 to rank 4; ask students to print which trigrams matched. Accept other numbers from a different padding choice if the code supports them. b. For the lab's matrix, 2,048 integers pack into 1,024 bytes; with 32 float32 scales (128 bytes) the total is 1,152. A reference packing: `u = (q + 8).astype(np.uint8).ravel(); packed = (u[0::2] << 4) | u[1::2]`. Full marks need the round-trip assertion, the byte counts and a stated rule for an odd count, such as padding with one zero and trimming on unpack.

**Exercise 3.** Check the arithmetic against the model card and configuration the team cites. A good answer separates the estimate from any measured peak, counts retrieved passages in the input length where the system retrieves, and does not report a timing without device, batch, lengths and warm-up. Teams that cannot load the model lose no marks if they say so.

Marking anchors. Derivation (2): one point per part, with working. Implementation (4): working code 2, tests 1, reproducible run 1. Investigation (4): controlled design 1, measured results or a fully specified protocol 1, explanation 1, limitation 1. Give no marks for numbers that do not appear in an output or a shown calculation.

## Quiz 13 key

1. B. 2. B. 3. C. 4. C.

5. a. MRR $=(1+0+0.5+0.25+1)/5=0.55$. b. hit@1 $=2/5=0.4$; hit@2 $=3/5=0.6$. c. Any one of: two copies of the relevant chunk can fill the top k, so recall@k counted over chunks rises while no new evidence is returned; duplicates push other relevant documents below k; a score counted per chunk now counts the same document twice.

6. a. $2\times4\times2048\times16\times4\times64\times2=2^{27}$ bytes $=128$ MiB. One point for the set-up with the leading 2 and the 2 bytes, one for the result. b. $s=2.1/7=0.3$; dividing gives $(2, -7, 3.33)$, so the integers are $(2, -7, 3)$.
