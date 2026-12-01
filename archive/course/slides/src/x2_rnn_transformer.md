type: title
title: From RNNs and attention to the Transformer
subtitle: Optional module 2 · self-study
footer: Shamsuddeen Hassan Muhammad and Idris Abdulmumin | AIMS 2026

---
type: big
title: You change the last word of a sentence. Which of the model's predictions are allowed to move?

Notes: Take answers for one minute. The answer is only the prediction made at the last position. Every earlier prediction must stay the same to the last decimal. By the end of today students can test this in four lines.

---
title: Where today sits
subtitle: Yesterday, vectors for words. Today, what reads a sequence of them.

| Day | What we do | What it uses from today |
|---|---|---|
| 2 | Language models, tokens, classification, word vectors | |
| **3** | **RNNs, attention, the decoder block** | |
| 4 | Pretraining and decoding | The shifted loss, the parameter count N |
| 5 | LoRA | The attention matrices that LoRA adapts |
| 12 | Steering (Task 7) | The residual stream, read and edited between layers |
| 13 | Efficiency | The key-value cache and grouped-query attention |

- Three stops: a network that reads one token at a time, attention that looks back at every token, and the block that keeps only attention

Notes: Quiz 2 has just been sat. Keep this slide to one minute.

---
type: section
title: Part 1: Sequences before attention
subtitle: A memory that reads one token at a time

---
title: Sequence modelling: an ordered input, one output or many
subtitle: Four tasks, one shape of problem

| Task | Input | Output |
|---|---|---|
| Sentiment (Task 12 captions) | A sequence of words | One label |
| Part-of-speech tagging | A sequence of words | One label per word |
| Speech recognition (day 10) | A sequence of audio frames | A sequence of words |
| Translation | A sentence in Swahili | A sentence in English |

- The input has an order and a length that changes from example to example
- The output can be one label, one label per position, or a new sequence
- Every model in this course maps a sequence to one of these three

Notes: Last year's deck showed four panels for the same point. Name which of the three outputs each shared task needs: Task 12 and Task 9 one label per text, Task 6 a short answer sequence, Task 7 a whole reply.

---
title: A bag of words forgets the order
subtitle: Yesterday's classifier counts words. Both sentences count the same.

| Hausa | Gloss | Bag of words |
|---|---|---|
| Audu ya ga Musa | Audu saw Musa | {Audu, ya, ga, Musa} |
| Musa ya ga Audu | Musa saw Audu | {Audu, ya, ga, Musa} |

- Who saw whom lives in the **order**, and a bag of words has none
- An n-gram keeps order for n tokens and forgets everything before them
- A sentence can tie word 1 to word 40: the subject and its verb, a name and a later pronoun

Notes: Hausa is subject–verb–object, like English, so swapping the two names swaps who did the seeing. Instructor: confirm the gloss with a Hausa speaker before class if you change the example. A Swahili pair works too: Juma alimpiga Ali and Ali alimpiga Juma.

---
title: Three things a sequence model must do

| Requirement | Why | Where the bag of words and the n-gram fail |
|---|---|---|
| Take any length | Sentences run from 1 word to 1,000 | A fixed input size cannot |
| Keep long-range links | A verb agrees with a subject 40 words back | An n-gram sees n tokens |
| Know the order | Audu saw Musa is not Musa saw Audu | Counts have no order |

- Meaning is not the sum of the words: "not bad" is not "not" plus "bad"
- The same weights must serve every length, or the model has a size per length

Notes: These are the design criteria from last year's deck, in the same order. Keep them on the board; the RNN meets the first and third, and fails the second in practice.

---
title: A feed-forward network takes a fixed-size input
subtitle: Yesterday's classifier had one weight per word. Order never entered.

- A feed-forward network multiplies one input vector by one matrix: the input size is fixed when the matrix is
- Pad every sentence to 1,000 words and most of the input is zeros. Cut every sentence to 20 words and the rest is lost.
- Concatenate word vectors and the weight for "word 7" learns nothing about "word 8"
- A 1-D convolution reads a window of n words and slides it along: order inside the window, nothing beyond it
- We need a network whose size does not depend on T and that carries something from token to token

Notes: Last year spent six slides on 1-D CNNs for text. Mention them in one breath: a learned n-gram detector, good for classification, no memory beyond the window.

---
title: A recurrent network carries a state from token to token
subtitle: The same W, U and b at every step

$$
h_t = \tanh(W h_{t-1} + U x_t + b) \qquad y_t = \mathrm{softmax}(W_y h_t)
$$

- x_t is the vector of token t, from an embedding table like yesterday's
- h_t is the **state**: everything the network remembers after reading tokens 1 to t
- h_0 is a vector of zeros. The weights are shared across time, so the model has one size whatever T is.
- y_t can predict the next token, a label per token, or the label of the whole sequence from h_T
- Reading is a loop: step t cannot start before step t − 1 is done

Notes: Draw the unrolled graph on the board: a row of x boxes below, h circles in a line with arrows left to right, y boxes above. Point at every arrow labelled W and say it is the same matrix each time.

---
title: The recurrent network in six lines

```
h = zeros(d)                         # h_0: nothing read yet
for x in tokens:                     # one step per token, in order
    h = tanh(W @ h + U @ x + b)      # the same W, U, b every step
    y = softmax(Wy @ h)              # a prediction at every step
# h now summarises the whole sequence
```

- The loop runs T times. The weights W, U, b, W_y never change inside it.
- A network of fixed size reads a sequence of any length
- Notebook section 1 is this loop with d = 3 and six tokens
- Unrolled over T tokens it is a T-layer network with the weights tied: a 40-word sentence is 40 layers deep

Notes: Ask what happens if you reverse the token order: a different h at the end, because the state depends on the order the loop saw.

---
title: Worked example, step 1: read the first token

Take W = 0.5·I, U = I, b = 0, h_0 = (0, 0). The first token is x_1 = (1, 0).

| Quantity | Working | Value |
|---|---|---|
| W h_0 | 0.5 · (0, 0) | (0, 0) |
| U x_1 | (1, 0) | (1, 0) |
| Sum | (0, 0) + (1, 0) | (1, 0) |
| h_1 = tanh(sum) | (tanh 1, tanh 0) | (0.762, 0) |

- The state now holds the first token, squashed by tanh

Notes: Do it on the board. tanh(1) = 0.762. Ask what h_1 would be with W = 2·I: the same, because h_0 is zero.

---
title: Worked example, step 2: read the second token

The second token is x_2 = (0, 1).

| Quantity | Working | Value |
|---|---|---|
| W h_1 | 0.5 · (0.762, 0) | (0.381, 0) |
| U x_2 | (0, 1) | (0, 1) |
| Sum | (0.381, 0) + (0, 1) | (0.381, 1) |
| h_2 = tanh(sum) | (tanh 0.381, tanh 1) | (0.363, 0.762) |

- h_2 still carries x_1 in its first coordinate, scaled down by W and squashed by tanh
- The second coordinate holds the new token

Notes: tanh(0.381) = 0.363. The point is that the old state is multiplied by W every step.

---
title: Worked example, step 3: the memory fades

A third token carries nothing: x_3 = (0, 0).

| Quantity | Working | Value |
|---|---|---|
| W h_2 | 0.5 · (0.363, 0.762) | (0.181, 0.381) |
| U x_3 | (0, 0) | (0, 0) |
| h_3 = tanh(sum) | (tanh 0.181, tanh 0.381) | (0.179, 0.364) |

- The trace of x_1 went 1 → 0.762 → 0.363 → 0.179: halved by W, then squashed by tanh
- After 10 empty steps it is below 0.001. The network has forgotten token 1.
- A W with entries above 1 does the opposite: the state grows until tanh saturates at ±1

Notes: Each step multiplies by W and passes through tanh, which has slope below 1 away from zero. Ten more steps with W = 0.5·I divide by at least 1,024.

---
title: Backpropagation through time: the gradient is a product

$$
\frac{\partial h_T}{\partial h_1} = \prod_{t=2}^{T} \mathrm{diag}(1 - h_t^2)\, W
$$

- Training unrolls the loop and runs backpropagation through the T layers
- The gradient that reaches token 1 from the loss at token T is a product of T − 1 factors
- Each factor is a tanh slope, at most 1, times W. Its norm is below ‖W‖.
- A product of 39 numbers below 1 is tiny. A product of 39 numbers above 1 is huge.

Notes: Write the product for T = 3 on the board using the states from the worked example: diag(1 − h_3²) W · diag(1 − h_2²) W.

---
title: Vanishing and exploding: three sizes of W
layout: split

- ‖W‖ = 0.5: the product shrinks fast. Token 1 cannot affect the loss at token 40 (**vanishing**).
- ‖W‖ = 1.0: it still shrinks, because tanh slopes are below 1
- ‖W‖ = 1.8: it blows up and training diverges (**exploding**)
- Gradient clipping fixes exploding. Nothing simple fixes vanishing.

![](figures/x2_rnn_gradient.png)

Notes: The figure chains the Jacobians of a 3-dimensional tanh RNN, seed 7, for three scales of W. Notebook section 1 prints the same product for 6 tokens: 0.68, 0.35, 0.21, 0.13, 0.07.

---
title: Forty tokens later, the gradient is gone
layout: split

- The notebook's RNN (width 3, ‖W‖ below 1) continued for 40 tokens
- The gradient from token 1 falls below 10⁻⁵ before token 20
- A subject at word 1 cannot teach the verb at word 40 anything
- In practice, plain RNNs learned links of a few tokens and no more

![](figures/x2_rnn_40.png)

Notes: The figure uses the notebook's W and U (seed 7) and 34 more random tokens drawn by the figures script. The exact value depends on the tokens; the slope does not.

---
title: Bidirectional RNN: read left to right and right to left
subtitle: For labels per token, the words after a word matter too

- One RNN reads tokens 1 to T, another reads T to 1
- The representation of token t is the pair of states, one from each direction
- For tagging and classification this helped: "bank" is read with both the words before and after it
- It cannot predict the next token: the backward pass has already seen it
- BiLSTM taggers were the standard for named entities before 2018, and day 4's encoders inherit the idea

Notes: One slide, because encoders on day 4 do the same with attention in both directions. Day 2's warning applies: a model that has seen the future cannot be scored as a language model.

---
title: LSTM: a second state that is updated by addition
subtitle: Hochreiter and Schmidhuber, 1997

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \qquad h_t = o_t \odot \tanh(c_t)
$$

- The **cell** c_t is a vector that passes from step to step along an addition, not a matrix product
- c̃_t is a candidate value computed from (h_(t−1), x_t) with tanh, as in the plain RNN
- h_t is still the output state, read from the cell through the output gate
- Along the addition, a value and its gradient can survive many steps

Notes: Do not derive the gates. The one idea to keep is that addition along the cell is what lets the gradient survive, and the residual stream in Part 2 uses the same trick.

---
title: LSTM: three gates in [0, 1] decide what to keep

| Gate | Sigmoid of (h_(t−1), x_t) | Multiplies | Near 1 means |
|---|---|---|---|
| Forget f_t | W_f | the old cell c_(t−1) | keep what is stored |
| Input i_t | W_i | the candidate c̃_t | write the new value |
| Output o_t | W_o | tanh(c_t) | show the cell in h_t |

- Four weight matrices in place of one, each the size of the plain RNN's W and U together
- With f_t near 1 and i_t near 0 the cell carries a value unchanged across many steps
- The gates are learned: the network decides per step what to forget and what to write

Notes: The GRU (Cho et al., 2014) merges the gates into two and drops the separate cell. Same idea, fewer parameters.

---
title: What the LSTM fixed, and what it did not

- Fixed: links across tens of tokens. Translation, tagging and speech models all used LSTMs from 2014 to 2017.
- Fixed: exploding gradients along the cell, because addition does not multiply norms
- Not fixed: the loop. Step t still waits for step t − 1, so training cannot use the whole sequence at once.
- Not fixed: one state vector carries everything. A long input still has to fit in it.
- The next three slides show where that second limit bites: translation

Notes: Jurafsky and Martin chapter 8 covers both the LSTM and this list. The sequential loop is the reason GPUs sat half idle on RNN training.

---
type: big
title: Check: why can an LSTM carry token 1 to token 40 when a plain RNN cannot?

Notes: Because the cell is updated by addition with a forget gate near 1, the value and its gradient pass along without being multiplied by W and a tanh slope at every step. In the plain RNN the gradient is a product of 39 such factors.

---
title: Encoder-decoder: read a sentence, then write one
subtitle: Sutskever et al., 2014. Machine translation as two RNNs.

- The **encoder** reads the source sentence and ends with one state vector h_T
- The **decoder** starts from that vector and emits the target one token at a time, feeding each token back in
- Train on parallel text: pairs of sentences that mean the same thing in two languages
- The loss is the next-token loss of day 2, on the target side, given the source
- Translation quality fell as sentences got longer

Notes: Draw two chains of circles, the first ending in a thick arrow into the second. The decoder is a language model conditioned on the encoder's last state.

---
title: 2014: translation became one neural network
subtitle: Sixty years in three rows

| Era | How translation worked | Limit |
|---|---|---|
| 1950s rule-based | Word substitution and hand-written rules | Every rule written by a person |
| 1990s statistical | Count phrase pairs in parallel text, combine with a language model | Many separate parts, tuned apart |
| 2014 neural | One encoder-decoder trained end to end on parallel text | Needs a lot of parallel text |

- Two papers: Sutskever et al. (2014) showed one network could do it; Bahdanau et al. (2015) added attention
- Neural translation was the first large success of deep learning in NLP

Notes: Last year's history slides, compressed. The 1950s systems ran on machines weaker than a school calculator and were funded for military use.

---
title: Parallel text is the fuel, and African languages have little
subtitle: What day 7 builds, and why

- A **parallel corpus** is text in two languages with each sentence aligned to its translation
- Most parallel text for African languages comes from the religious domain: JW300 covers about 100 African languages from one website
- MAFAND-MT (Adelani et al., 2022) built news-domain parallel data for 16 African languages by paying translators
- Masakhane's community shares data and models at `github.com/masakhane-io`
- With little parallel text, a model learns the domain it saw: a Bible-trained translator struggles with news

Notes: Facts from last year's deck and the day-7 materials. Day 7 covers building such data and measuring annotator agreement.

---
title: The bottleneck: a whole sentence in one vector

- A 40-word Swahili sentence has to fit in one vector of a few hundred numbers
- Every target word reads the same summary, whether it needs word 3 or word 38
- Short sentences fit. At 50, 100 or 200 words the summary loses what the decoder needs.
- Bahdanau et al. (2015) measured it: BLEU fell steadily with source length for the plain encoder-decoder
- Last year's question: how much of a novel can you compress into one page?

Notes: Draw the thick arrow between the two chains and label it "everything". The next slide replaces it with one arrow per source word.

---
title: Attention: look back at every encoder state
subtitle: Bahdanau et al., 2015

$$
e_{j} = \mathrm{score}(q, k_j) \qquad a_{j} = \frac{\exp e_j}{\sum_i \exp e_i} \qquad c = \sum_{j} a_j v_j
$$

- The decoder state is the **query** q. Each encoder state is a **key** k_j and a **value** v_j.
- The weights a_j sum to 1. The context c is a weighted average of the encoder states.
- A different average for every target word: the bottleneck is gone
- The score can be a dot product. Scale it, and it is the attention of Part 2.

Notes: Notebook section 2: one query against five encoder states gives weights 0.08, 0.10, 0.34, 0.29, 0.20. Say query, key, value here once; Part 2 uses them as matrices.

---
title: The weights draw an alignment between the two sentences
layout: split

- Each row is one target word being written. Each column is one source word.
- "class" leans on "Darasa", "starts" on "linaanza", "today" on "leo"
- Swahili puts subject, tense and verb in one word, so "starts" and "the class" share a source word
- The picture is read off a trained model's weights. These weights are invented to show the shape.

![](figures/x2_alignment.png)

Notes: The figure is illustrative: the weights were typed in, not learned. "Darasa linaanza leo" is day 2's sentence, the class starts today. Instructor: have a Swahili speaker confirm the word-by-word gloss if you change the sentence.

---
title: Writing the target: greedy or beam
subtitle: The decoder gives a distribution at each step. Something has to pick.

- **Greedy**: take the most probable token, append it, repeat
- **Beam search**: keep the k best partial sentences at every step and extend each; return the best complete one
- Greedy can commit early to a word that leads nowhere; beam search with k = 5 was standard for translation
- Both stop at an end-of-sentence token
- Day 4 adds sampling: temperature, top-k, top-p, and why a chatbot does not use beam search

Notes: One slide. The point students need today is that the model gives probabilities and the decoding rule is a separate choice.

---
title: BLEU: the metric translation papers report
subtitle: Papineni et al., 2002

| | Text |
|---|---|
| Reference | the cat is on the mat |
| System | the cat sits on the mat |

- Count the system's n-grams that appear in the reference: 5 of 6 unigrams, 3 of 5 bigrams, and so on
- BLEU combines the precisions for n = 1 to 4 and penalises outputs shorter than the reference
- It rewards overlap, not meaning: "sits" for "is" costs the same as any wrong word
- For African languages with free word order and rich morphology, BLEU punishes correct variants. Day 11 shows learned metrics.

Notes: Unigrams: the, cat, sits, on, the, mat; "sits" is missing, so 5 of 6. Bigrams: the cat, cat sits, sits on, on the, the mat; two contain "sits", so 3 of 5. Day 11 covers chrF and COMET.

---
title: The road to the Transformer

| Step | Idea | What it fixed |
|---|---|---|
| 1 RNN | A state carried along the sequence | Variable length, order |
| 2 LSTM and GRU | Gates and an additive cell | Vanishing gradients, within limits |
| 3 Encoder-decoder | Read, then write | Sequence to sequence |
| 4 Attention | A weighted look at every source state | The bottleneck |
| 5 Self-attention | Every position attends to every position | The loop over time |
| 6 Transformer | Stacked self-attention and MLP blocks | Depth without recurrence |

Notes: The timeline from last year's deck, in six rows. Steps 1 to 4 are behind us. Steps 5 and 6 are the rest of today.

---
title: Keep attention, drop the recurrence
subtitle: Vaswani et al., 2017

| | RNN | Transformer |
|---|---|---|
| Reaches token 1 from token 40 | Through 39 state updates | In one attention step |
| Computes all positions | One after another | At the same time, as a matrix product |
| Knows the order | From the loop | From a position signal added to the input |
| Parameters per step | Shared | Shared, plus one block per layer |

- Attention from a sequence to itself: every position is a query and every position is a key
- The rest of today is one such block, counted and tested

Notes: The RNN's loop over time becomes a loop over layers. Training is parallel over positions; generation still runs one token at a time, which Part 4 returns to.

---
type: big
title: Check: attention removed the bottleneck. Which cost did it not remove from the RNN decoder?

Notes: The loop. The decoder with attention still produces one token per step and each step waits for the last; training still runs the encoder and decoder one token at a time. Self-attention removes the loop from training. Generation stays a loop even in the Transformer.

---
type: section
title: Part 2: The block
subtitle: A running sum, and one way to mix positions

---
title: The residual stream is a running sum
subtitle: The pre-norm decoder block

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
- Day 12 stops between two blocks, reads this stream and writes a changed one back

Notes: Draw one horizontal line for the stream and hang the attention and MLP boxes under it, each with an arrow down and an arrow back up into a plus sign. Keep the drawing on the board for day 12. Point out that the LSTM cell and this stream both survive by addition.

---
title: Norm controls the scale of what each sublayer reads
subtitle: LayerNorm and RMSNorm, applied to each row of the stream

$$
\mathrm{LayerNorm}(x) = g \cdot \frac{x - \mathrm{mean}(x)}{\sqrt{\mathrm{var}(x) + \epsilon}} + b
\qquad
\mathrm{RMSNorm}(x) = g \cdot \frac{x}{\sqrt{\mathrm{mean}(x^2) + \epsilon}}
$$

- LayerNorm subtracts the mean and divides by the standard deviation: 2d parameters
- RMSNorm only divides by the root mean square: d parameters, one less pass over the vector
- **Pre-norm** puts the Norm inside the branch, so the stream itself is never rescaled
- The 2017 Transformer normalised after the addition. Deep stacks train more easily with pre-norm.

Notes: Xiong et al. 2020 analyse why post-norm needs learning-rate warm-up and pre-norm does not. RMSNorm is Zhang and Sennrich 2019. Llama models use RMSNorm.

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
title: Worked example, step 1: scores and scaling

Take Q = K = [[2, 0], [1, 1]] and V = [[1, 0], [0, 2]], so d_k = 2.

| Step | Row 0 | Row 1 |
|---|---|---|
| QKᵀ | [4, 2] | [2, 2] |
| Divide by √2 | [2.83, 1.41] | [1.41, 1.41] |

- Row 0 is query 0 scored against keys 0 and 1: 2·2 + 0·0 = 4, then 2·1 + 0·1 = 2
- Row 1 scores both keys the same: query 1 is equally close to both
- The scale √d_k = 1.414 keeps the scores from growing with the head width

Notes: Do it on the board. Let the class compute the four dot products before showing the table.

---
title: Worked example, step 2: softmax without a mask

| Step | Row 0 | Row 1 |
|---|---|---|
| Scaled scores | [2.83, 1.41] | [1.41, 1.41] |
| Softmax | [0.80, 0.20] | [0.50, 0.50] |

- Row 0: the scores differ by 1.414, and e^1.414 = 4.11, so the weights are 4.11/5.11 = 0.804 and 0.196
- Row 1: equal scores give equal weights
- Each row sums to 1. That is the softmax along the row.

Notes: Students often exponentiate the raw scores: e^4 against e^2 gives 0.88 and 0.12. Point out that the scaling changes the weights, not only their size.

---
title: Worked example, step 3: the output is an average of the values

| Step | Row 0 | Row 1 |
|---|---|---|
| Weights | [0.80, 0.20] | [0.50, 0.50] |
| O = AV | 0.80·[1, 0] + 0.20·[0, 2] = [0.80, 0.39] | 0.50·[1, 0] + 0.50·[0, 2] = [0.50, 1.00] |

- Each output row is a point between the value rows, pulled towards the keys it scored highly
- No output row is a new vector: attention can only mix what the values hold
- The MLP after attention is what makes new features out of the mix

Notes: Draw the two value points and the two outputs on a 2-D sketch: both outputs lie on the segment between them.

---
title: Worked example, step 4: the causal mask

| Step | Row 0 | Row 1 |
|---|---|---|
| Scaled scores + M | [2.83, −∞] | [1.41, 1.41] |
| Softmax | [1, 0] | [0.50, 0.50] |
| Output | [1, 0] | [0.50, 1.00] |

- The mask changes row 0 only: position 0 may not see position 1
- Row 1 is the last position and may see everything, so its row is unchanged
- Notebook section 3 checks every number of the four steps

Notes: Ask what row 0 would be if the mask were applied after the softmax by zeroing: [0.80, 0] and a row summing to 0.80. That is the next-but-one slide.

---
title: Why divide by the square root of the head width?
layout: split

- Suppose the entries of q and k are independent with mean 0 and variance 1
- Then q·k is a sum of d_k terms and has variance d_k
- Wide heads give large scores, and a softmax of large scores puts all its weight on one key
- A saturated softmax passes almost no gradient
- Dividing by √d_k brings the variance back to 1 at every width

![](figures/x2_scaling.png)

Notes: The figure draws 500 random queries and 16 random keys at each width, seed 42. Without scaling the largest weight climbs from 0.43 at width 4 to 0.95 at width 1,024. With scaling it stays near 0.24.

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

- Also remove padded positions from the loss. The mask does not do that for you.

Notes: A common bug is to use the padding mask and forget the causal one, or the reverse. The lab's test cell builds both.

---
title: The mask goes in before the softmax
layout: split

- Set forbidden scores to −∞, then take the softmax
- The allowed weights then sum to 1 on their own
- Zeroing weights **after** the softmax leaves rows that sum to less than 1
  - early rows shrink the most, so the output scale depends on position
- Row 0 is always [1, 0, 0, …]: the first token can attend only to itself
- Subtract the row maximum before exponentiating to avoid overflow

![](figures/x2_attention.png)

Notes: The figure is the attention matrix from notebook section 4: random weights, seed 42, six tokens. With the 2×2 example, zeroing after the softmax leaves row 0 summing to 0.80.

---
type: big
title: Check: row 0 of every causal attention matrix is [1, 0, 0, …]. Why, whatever the weights?

Notes: Position 0 may attend only to itself. All other scores in its row are −∞, so the softmax over the row has one finite entry and gives it weight 1. The weights W_Q and W_K cannot change that. So the first token's attention output is always its own value row.

---
type: section
title: Part 3: Shapes and counts
subtitle: B sequences, T tokens, width d, H heads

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

- Memory for the scores grows with T². Everything else grows with T.

Notes: Ask the class for each shape before revealing the row. With B = 2, T = 6, d = 8, H = 4 the scores are (2, 4, 6, 6), which is what the lab prints.

---
title: Heads are a reshape
subtitle: No new kind of layer: the same three matrices, cut into H slices

```
B, T, d = x.shape
dh = d // H                                    # head width
# split: (B, T, d) -> (B, T, H, dh) -> (B, H, T, dh)
q = (x @ Wq).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
# ... same for k and v; scores and softmax per head ...
# merge: (B, H, T, dh) -> (B, T, H, dh) -> (B, T, d)
out = mixed.transpose(0, 2, 1, 3).reshape(B, T, d) @ Wo
```

- Each head has its own attention pattern over the same tokens
- The scale is the head width d/H, not d
- You write the middle in the lab. Assert the shape after every line.

Notes: Swap the axes before merging. A reshape straight from (B, H, T, dh) to (B, T, d) runs without error and mixes heads with positions. Insist on the shape comments.

---
title: Count the parameters, part 1: attention
subtitle: GPT-2 small: d = 768, biases everywhere

| Matrix | Shape | Parameters |
|---|---|---|
| W_Q, W_K, W_V | three of d × d | 3 × 589,824 = 1,769,472 |
| W_O | d × d | 589,824 |
| Four biases | 4 × d | 3,072 |
| **Attention** | 4d² + 4d | **2,362,368** |

- The number of heads does not appear. Heads cut the same matrices into slices.
- 768² = 589,824. Write it once on the board and reuse it.

Notes: Students expect H to multiply something. It does not: 12 heads of width 64 are the same 768 columns.

---
title: Count the parameters, part 2: the MLP and the norms
subtitle: d_ff = 3,072, four times d

| Part | Shape | Parameters |
|---|---|---|
| First matrix and bias | d × d_ff, d_ff | 2,359,296 + 3,072 |
| Second matrix and bias | d_ff × d, d | 2,359,296 + 768 |
| **MLP** | 2·d·d_ff + d_ff + d | **4,722,432** |
| Two LayerNorms | 2 × 2d | **3,072** |

- The MLP is two matrices of 768 × 3,072. Each is as large as the four attention matrices together.
- The norms are a rounding error: 3,072 of 7 million

Notes: 768 × 3,072 = 2,359,296, twice. The 4× ratio between d_ff and d is a convention from the 2017 paper that most models kept.

---
title: Count the parameters, part 3: one block, then twelve
layout: split

- Attention 2,362,368 + MLP 4,722,432 + norms 3,072 = **7,087,872** per block
- 12 blocks: 85,054,464
- The MLP is two thirds of a block. LoRA on day 5 usually adapts the smaller part.
- The lab's second exercise is this count as a function: `block_params` must return 7,087,872

![](figures/x2_params.png)

Notes: The figure is the three numbers above as bars. The share holds for every model with d_ff = 4d and single-head-width key-value matrices; Llama's share is different, next slide but one.

---
title: Count the parameters, part 4: the embeddings and the total

| Part | Shape | Parameters |
|---|---|---|
| 12 blocks | | 85,054,464 |
| Token table | 50,257 × 768 | 38,597,376 |
| Position table | 1,024 × 768 | 786,432 |
| Final LayerNorm | 2 × 768 | 1,536 |
| **Total** | | **124,439,808** |

- The "124M" of GPT-2 small
- The output layer reuses the token table, so it adds nothing
- Read d, d_ff, layers and vocabulary from a model's `config.json` and you can count any model before you download it

Notes: Teams do this for their own model in the lab's last item.

---
title: Three changes in today's decoders, and a Llama block counted
subtitle: Llama-3.1-8B: d = 4,096, 32 query heads, 8 key-value heads, MLP 14,336

| Change | What it replaces | In one Llama block |
|---|---|---|
| RMSNorm for LayerNorm | 2d norm parameters | 2 × 4,096 = 8,192 |
| SwiGLU MLP, three matrices | ReLU MLP, two matrices | 3 × 4,096 × 14,336 = 176,160,768 |
| Grouped-query attention | One key-value head per query head | W_K, W_V: 2 × 4,096 × 1,024 = 8,388,608; W_Q, W_O: 33,554,432 |

- One block: 218,112,000. 32 blocks plus two 128,256 × 4,096 embedding tables: **8.03 billion**.
- The MLP is four fifths of a Llama block. Task 7 teams load this model on day 12.

Notes: SwiGLU computes (Swish(xW1) ⊙ xW3) W2 (Shazeer 2020). Grouped-query attention is Ainslie et al. 2023: 8 key-value heads of width 128 make W_K and W_V 4,096 × 1,024. The input and output embedding tables are separate in this model. Day 13 returns to the key-value cache.

---
title: Position: add a vector, or rotate the query and key
layout: split

- Attention without position treats the input as a set: shuffle the tokens and the outputs shuffle with them
- **Absolute**: add a learned vector for position t to the embedding. Positions beyond the table do not exist.
- **RoPE**: rotate each pair of coordinates of q and k by an angle proportional to the position
  - the score then depends on the distance m − n
  - no parameters, applied in every layer
- RoPE does not promise good behaviour at lengths the model never trained on

![](figures/x2_rope.png)

Notes: The figure uses one random query and key of width 64, seed 42, with the query at positions 40, 100 and 400. The three curves lie on top of each other. Notebook section 7 prints the same fact for width 8.

---
type: section
title: Part 4: Train and test
subtitle: Every position at once, and a test that needs no data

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

Notes: "Darasa linaanza leo" is day 2's Swahili sentence, the class starts today, shown here as whole words for readability. In the lab the first loss is 2.77 against ln 12 = 2.48.

---
title: Generation adds one token at a time

- Run the model on the prompt and take the logits at the **last** position
- Choose a token from them. Day 4 covers how: greedy, temperature, top-p.
- Append it and run again
- The keys and values of earlier positions do not change, because of the causal mask
  - so store them: the **key-value cache**
  - each new token then costs one position of computation, not T
- Training is parallel over positions. Generation is a loop. That is why generating is slow.

Notes: The cache holds two tensors per layer of shape (B, kv heads, T, d/H). Grouped-query attention cuts it by the ratio of query heads to key-value heads: 4 times for Llama-3.1-8B.

---
title: The causal-invariance test
layout: split

```
logits = model(seq)
alt = seq.copy()
alt[cut:] = other_tokens
logits_alt = model(alt)
assert np.allclose(logits[:cut],
                   logits_alt[:cut])
```

- Change the tokens from position `cut` on. Earlier logits must not move at all.
- Needs no trained weights and no labels
- Run it for every `cut`, and again after any change to the attention code

![](figures/x2_leak.png)

Notes: Notebook sections 5 and 6. With the mask the largest change is exactly 0 at every cut. Without it the early logits move by 0.08 to 0.44 in this random model.

---
title: An attention map is a picture, not an explanation

- A large weight says a position was averaged in. It does not say what was copied or whether later layers used it.
- The MLP and every later layer can undo or ignore what one head moved
- To show that a model **uses** something, change it and watch the output
- That is day 12: find a direction in the residual stream, add to it or remove it, and measure the answer
- The stream you will edit there is the X and H of today's first equation

Notes: Day 12 makes the same point about probes. Keep the two-line block equation on the board and point at it.

---
type: big
title: By mistake your mask is all zeros. Training loss falls fast. How do you find out?

Notes: An additive mask of zeros blocks nothing, so every position reads its own target and the loss falls far below what the data allow. The loss curve looks like success. The invariance test fails at once. A second clue is generation: the model has learned to copy the next token, which is not there at inference, so samples are poor.

---
title: Lab: 40 minutes

- Open `course/tutorials/x2_rnn_transformer.ipynb`. NumPy only, random weights.
- Sections 1 to 7, together: an RNN step by step and its shrinking gradient, attention over encoder states, two-token attention, one block, the invariance test, the shifted loss, RoPE
  - Do section 3 on paper before you run it
- Section 8, in pairs: write two functions until the tests pass
  - `multi_head_attention` with a shape assertion on every tensor
  - `block_params`, which must return 7,087,872 for a GPT-2 small block
- Teams: find `config.json` for the model you plan to use and read off d, layers, heads and MLP width

---
title: Readings

### Before the next session (20 minutes)
- Vaswani et al., 2017. Attention Is All You Need. Sections 3.1 to 3.3.

### Sequences before attention
- Jurafsky and Martin. Speech and Language Processing, chapters 8 (RNNs and LSTMs) and 9 (the Transformer).
- Sutskever et al., 2014 (sequence to sequence) and Bahdanau et al., 2015 (attention).

### The modern block
- Su et al., 2021 (RoPE); Zhang and Sennrich, 2019 (RMSNorm); Ainslie et al., 2023 (GQA); Touvron et al., 2023 (LLaMA).

### Going deeper
- Xiong et al., 2020 (pre-norm); Shazeer, 2020 (GLU variants). Links are in the lecture notes.

Notes: Links are in the lecture notes.

---
title: Exit ticket

Write three lines and hand them in.

- The shape of the attention scores for B = 4, T = 10, H = 2
- One bug the invariance test catches, and one it does not
- The width and layer count of the model your team plans to use

Quiz 3 opens the next session: six questions, ten minutes.
