type: title
title: Language models, tokens, text classification and word vectors
subtitle: Optional module 3 · self-study
footer: Shamsuddeen Hassan Muhammad and Idris Abdulmumin | AIMS 2026

---
type: big
title: AIMS South Africa is located in ___. How did you know?

Notes: Take answers for one minute. Everyone says Cape Town or Muizenberg. Nobody says Lagos. Ask how they knew: they have seen the phrase before. A language model does the same thing with counts. That is Part 1.

---
title: Today
subtitle: Yesterday was the course. Today: the first model and the first classifier.

| Minutes | Activity |
|---|---|
| 0–20 | Reading quiz on the two African NLP papers |
| 20–65 | Language models · tokens · measure honestly · text classification · word vectors |
| 65–70 | Break |
| 70–110 | Lab: count n-grams, run BPE, fit a baseline, train a classifier, score it |
| 110–120 | Discussion and exit ticket |

- Day 3 replaces counts with a network. Day 4 pretrains it. Day 5 adapts it, and your baseline is due.
- Team addendum on your task card is due tomorrow

Notes: The reading quiz is course/slides/Quiz/reading_quiz_africanlp.md, 20 minutes, closed book. Collect it before the slides start. Five parts in 45 minutes: keep the worked examples at board pace and do not read the bullets.

---
type: section
title: Part 1: Language models
subtitle: Predict the next word by counting

---
title: A language model predicts the next word
subtitle: One distribution over the vocabulary, every position

- "I am going to the ___": market, mosque, lab. Each gets a probability.
- Multiply the probabilities along a sentence and the model scores the whole sentence
- "all of a sudden I notice three guys standing on the sidewalk" beats the same words shuffled, because it follows English word order
- Spelling, speech recognition, translation and autocomplete all use that score to pick the best candidate
- Every model this course meets, from a bigram to Llama, is a next-word predictor

Notes: Say "word" today and "token" after Part 1. The last point is the thread of the course: the architecture changes, the task does not.

---
title: The chain rule makes the sentence probability exact
subtitle: Nothing is lost yet. The model only has to supply each factor.

$$
p(w_1, w_2, \ldots, w_n) = \prod_{t=1}^{n} p(w_t \mid w_1, \ldots, w_{t-1})
$$

- p(the class starts today) = p(the) · p(class | the) · p(starts | the class) · p(today | the class starts)
- Each factor is a next-word prediction given everything before it
- A three-word history recurs in a corpus. A twenty-word history is unique in any corpus, however large.

Notes: Write the four factors on the board. Ask how many times the class expects to find "the class starts" in a billion words, then ask about a 20-word history.

---
title: The Markov assumption: keep only the last few words
subtitle: Unigram, bigram, trigram

| Model | Assumption | Example factor |
|---|---|---|
| Unigram | Each word is independent of its history | p(today) |
| Bigram | The next word depends on one previous word | p(today given starts) |
| Trigram | The next word depends on two previous words | p(today given class starts) |

- Short histories recur, so they can be counted
- The assumption is wrong: in "the computer which I had just put into the room on the fifth floor crashed", the verb agrees with a noun twelve words back. Day 3 removes the window.

Notes: The sentence is from Jurafsky and Martin. Ask what a bigram model would predict after "floor".

---
title: Estimate by counting: the maximum-likelihood estimate
subtitle: The fraction of times the history was followed by this word

$$
p(w_t \mid w_{t-1}) = \frac{c(w_{t-1}, w_t)}{c(w_{t-1})}
$$

- c(w₋₁, w) is the count of the pair in the training corpus. c(w₋₁) is the count of the first word.
- This is the whole learning algorithm: count and divide. No gradient, no iteration.
- Build the corpus from text like the text you will score. Counts from English news say little about Hausa tweets.

Notes: Students who trained a network in the DeepMind path should notice that there is no gradient. "Maximum likelihood" because this estimate gives the training corpus the highest probability of any bigram model.

---
title: Worked example: a corpus of three sentences
subtitle: The same three the notebook uses as training documents

```
<s> the class starts today </s>
<s> the lab starts today </s>
<s> the class ends soon </s>
```

- <s> and </s> mark the start and the end, so the first word and the stop are predicted too. They count as words: V = 9.
- Give the class two minutes: count c(the) and c(the, class)

Notes: Do the counting on the board before showing the next slide. Students often forget to count the two symbols and get the wrong smoothed denominator later.

---
title: Worked example: the counts
subtitle: Count every word, then every adjacent pair

| Word | Count | Pair | Count |
|---|---|---|---|
| <s> | 3 | <s> the | 3 |
| the | 3 | the class | 2 |
| class | 2 | the lab | 1 |
| starts | 2 | class starts | 1 |
| today | 2 | class ends | 1 |
| lab, ends, soon, </s> | 1, 1, 1, 3 | starts today | 2 |

- Ten distinct pairs in all. Six of them occur once.

Notes: The other pairs are lab starts, today </s>, ends soon and soon </s>, each once except today </s>, which is 2.

---
title: Worked example: from one probability to a whole sentence
subtitle: Divide the pair count by the history count, then multiply along the chain

- p(class | the) = c(the, class) / c(the) = 2/3, and p(lab | the) = 1/3. The row for "the" sums to 1.
- p(the class starts today) = p(the | <s>) · p(class | the) · p(starts | class) · p(today | starts) · p(</s> | today)
- = 1 · 2/3 · 1/2 · 1 · 1 = **1/3**
- The corpus has three sentences and this is one of them: the model gives it a third of all its probability
- A factor of 1 means the corpus never showed an alternative. It does not mean none exists.

Notes: Check: the three training sentences get 1/3 each, which sum to one. The bigram model has memorised the corpus. That is maximum likelihood on a corpus this small.

---
title: A zero count makes a whole sentence impossible
subtitle: One unseen pair and the product is zero

- Score "the lab ends soon". Every word is in the vocabulary.
- The pair "lab ends" never occurs, so p(ends | lab) = 0 / 1 = 0
- The chain multiplies, so the whole sentence gets probability 0, and its log is −∞
- Any held-out text of real length contains a pair the training corpus never showed

Notes: Ask for the chain: 1 · 1/3 · 0 · 1 · 1. One zero kills it. This is why maximum likelihood alone is never used.

---
title: Add-α smoothing: give every pair a small count
subtitle: Laplace smoothing when α = 1

$$
p(w_t \mid w_{t-1}) = \frac{c(w_{t-1}, w_t) + \alpha}{c(w_{t-1}) + \alpha V}
$$

- Add α to every pair count, seen or not
- Add αV to the denominator, so each row still sums to 1 over the V words
- With α = 1 and V = 9: p(ends | lab) = (0 + 1) / (1 + 9) = 1/10

Notes: V = 9 counts the seven words plus the two boundary symbols. Have the class verify that the row for "lab" sums to one: (1+1)/10 for "starts" and 1/10 for each of the other eight words.

---
title: Worked example: the smoothed sentence
subtitle: "the lab ends soon" with α = 1

| Factor | Counts | Smoothed |
|---|---|---|
| p(the given <s>) | (3 + 1) / (3 + 9) | 1/3 |
| p(lab given the) | (1 + 1) / (3 + 9) | 1/6 |
| p(ends given lab) | (0 + 1) / (1 + 9) | 1/10 |
| p(soon given ends) | (1 + 1) / (1 + 9) | 1/5 |
| p(</s> given soon) | (1 + 1) / (1 + 9) | 1/5 |

- Product: 1/3 · 1/6 · 1/10 · 1/5 · 1/5 = **1/4500**
- The training sentence drops from 1/3 to 0.0011: smoothing took probability from seen pairs to pay for unseen ones. α = 1 gives too much away; choose α on development data (Part 3).

Notes: The notebook computes both and asserts 1/4500. The second number is 1/3 · 3/12 · 2/11 · 3/11 · 3/11; the notebook prints 0.001127.

---
title: Perplexity: how surprised the model is on text it never saw
subtitle: Work in logs; report the geometric mean of 1/p

$$
\mathrm{PPL} = p(w_1 \ldots w_N)^{-1/N} = \exp\!\left(-\frac{1}{N}\sum_{t=1}^{N}\log p(w_t \mid w_{<t})\right)
$$

- A 20-word sentence multiplies 21 small numbers and underflows. Logs turn the product into a sum: log(1/3) = −1.10 nats = −1.58 bits.
- Perplexity is the size of a fair die: a uniform model over 9 symbols has perplexity 9
- Our smoothed sentence: 4500^(1/5) = 5.4. The model was as unsure as a 5.4-sided die at each step.
- Lower is better, on held-out text only. The real test is extrinsic: put the model in a speller or a translator and score that.

Notes: Say the die sentence twice. For your shared task the organisers' metric is the extrinsic measure. Use their scorer and no other.

---
type: big
title: Check: what probability does the bigram model give "the lab starts today"? First without smoothing, then say which factor smoothing changes most.

Notes: Without smoothing: 1 · 1/3 · 1 · 1 · 1 = 1/3. With α = 1 every factor changes; the biggest fall is p(starts | lab), from 1 to 2/10, because its history was seen once.

---
title: Where counting stops
subtitle: Three limits that the rest of the week answers

- **Sparsity.** A 50,000-word vocabulary has 2.5 billion possible bigrams. Most never occur, so most estimates are smoothing. Bigger corpora do not fix this: language has a long tail.
- **No generalisation.** "The lab starts today" teaches nothing about "the lecture begins today". The model does not know that lab and lecture are alike. Part 5 gives words vectors so that they can be.
- **A fixed window.** Nothing twelve words back can affect the prediction. Day 3 gives the model the whole history.
- The counts still win in one place: they are the cheapest baseline you will ever fit. Report one beside every result.

Notes: Keep this short. It is the hand-off to Part 5 and to day 3.

---
type: section
title: Part 2: Tokens
subtitle: What the model counts, and what that costs

---
title: Every model predicts tokens, and someone chose what a token is
subtitle: The notation for the rest of the course

$$
p(x_{1:T}) = \prod_{t=1}^{T} p(x_t \mid x_{<t})
$$

- x is a sequence of **tokens**: words in Part 1, characters in the lab, learned pieces in every modern model
- The chain rule and the loss are the same whatever the unit. The number of factors T is not.
- A low next-token loss does not make a model factual or useful. The task metric is a separate measurement.
- Start a project by naming five things: the user, the input, the output, the unit you score, and what an error costs

Notes: Ask one student to name the five things for Task 12 subtask 1: a museum visitor, a painting and a caption, one of eight emotions, one annotation, a wrong emotion label.

---
title: The same string has four lengths

| Text | Words | Code points | UTF-8 bytes |
|---|---|---|---|
| The class starts today. | 4 | 23 | 23 |
| Darasi ya fara yau. (Hausa) | 4 | 19 | 19 |
| Darasa linaanza leo. (Swahili) | 3 | 20 | 20 |
| ƙasa (Hausa, "country") | 1 | 4 | 5 |
| Ẹ káàárọ̀ (Yoruba, "good morning") | 2 | 9 | 17 |
| ሰላም (Amharic, "hello") | 1 | 3 | 9 |

- Swahili packs "the class starts" into two words. A word count penalises nobody and compares nothing.
- State the unit every time you report a length or a cost

Notes: The first three rows say "the class starts today". Ask which unit a byte-level model pays for the Amharic greeting: 9 positions for 3 letters.

---
title: One letter can be two code points. Tone marks are letters.
layout: split

- "é" can be one code point (U+00E9) or "e" plus a combining accent (U+0301). They look the same and compare as different strings.
- **NFC** normalisation joins them where a joined form exists
- Yoruba ọ̀ has no single code point. NFC leaves it as ọ plus a grave mark, so "Ẹ káàárọ̀" stays at 9 code points.
- Careless normalisation strips the marks, and tone marks carry meaning in Yoruba
- Normalise once, before you split the data, and say which form you used

![](figures/x3_bytes.png)

Notes: Amharic letters take 3 bytes each in UTF-8. Hausa in the standard Latin alphabet takes 1 byte a letter except the hooked letters ɓ, ɗ, ƙ, which take 2. Day 1's reading quiz covered the FLORES Yoruba audit: 12.4% of tone marks wrong. The pipeline can add to that error.

---
title: BPE merges the most frequent pair, again and again
subtitle: Byte-pair encoding (Sennrich et al., 2015)

```
symbols = one per character
repeat until the vocabulary is full:
    count every adjacent pair of symbols in the training words
    merge the most frequent pair into one new symbol
    record the merge
```

- To tokenise new text, replay the recorded merges in order. Frequent words end up as one token; rare words fall back to pieces.
- The merges come from the training text. Text unlike it gets few merges.

Notes: Byte-level BPE, as in GPT-2, starts from the 256 byte values, so no string is out of vocabulary. Coverage is not the same as efficiency. Unigram tokenisation (Kudo, 2018) prunes a large vocabulary instead of merging; SentencePiece implements both.

---
title: Worked example: count the pairs
subtitle: Four Swahili verbs: ninasoma, anasema, unalala, tunakula

| Pair | Count | Pair | Count |
|---|---|---|---|
| (n, a) | 4 | (a, s) | 2 |
| (l, a) | 3 | (m, a) | 2 |
| (a, l) | 2 | (u, n) | 2 |

- 30 symbols in the four words, one per letter
- (n, a) occurs once in every verb: it is the present-tense marker -na-
- BPE found it by counting, as the bigram model found "the class"

Notes: Do this on the board. The verbs mean I am reading, she is saying, you are sleeping, we are eating. The six counts are the notebook's section 2 output.

---
title: Worked example: two merges, then a tie
subtitle: Each merge removes one symbol per occurrence

| Step | Top pair counts | Corpus after merging the top pair | Symbols |
|---|---|---|---|
| 0 | | n i n a s o m a · a n a s e m a · u n a l a l a · t u n a k u l a | 30 |
| 1 | (n,a) 4, (l,a) 3 | n i na s o m a · a na s e m a · u na l a l a · t u na k u l a | 26 |
| 2 | (l,a) 3, others 2 | n i na s o m a · a na s e m a · u na la la · t u na k u la | 23 |
| 3 | three pairs tie at 2 | you need a rule | |

- Step 3 is a tie between (m,a), (na,s) and (u,na). The lab takes the pair that sorts first.
- Two tokenisers with different tie rules give different pieces for the same text. Say which rule you used.

Notes: 30 − 4 = 26, then 26 − 3 = 23. "la" is half of lala and the end of kula: BPE follows frequency and has no notion of morphology.

---
title: A tokeniser trained on English spells Hausa out
subtitle: Lab result: merges learned on three English sentences
layout: stack

![](figures/x3_bpe_cost.png)

- After 20 merges: English 6 tokens for 14 letters, Hausa 13 for 15, Swahili 16 for 17

Notes: Toy numbers from the notebook's last section, three training sentences. They show the mechanism and not its size. The only merge that helps Hausa and Swahili is a-r, learned from "starts".

---
title: Why African languages cost more tokens
subtitle: Petrov et al., 2023, measured production tokenisers

- The same text in different languages can differ up to **15 times** in token count
- The gap remains for tokenisers trained to be multilingual
- Character and byte models also differ, by over 4 times for some language pairs

### Three causes you can check on your own data
- Little training text in the language, so few of its words earned merges
- Scripts outside ASCII: 2 bytes a letter for ɓ, ɗ, ƙ; 3 for Ge'ez
- Long words: Swahili and isiZulu put subject, tense and verb in one word

### What it costs
- More money per request, more latency, less text in the context window

Notes: The three findings are from the paper's abstract. Do not quote a ratio for Hausa or Swahili from memory: measure it on your task data with the tokeniser of the model you will use.

---
title: Three numbers from one sum
subtitle: Natural logarithms unless we say bits

$$
\mathrm{NLL} = -\sum_{t=1}^{T} \log p(x_t \mid x_{<t})
$$
$$
\mathrm{PPL} = \exp(\mathrm{NLL}/T) \qquad \mathrm{bits\ per\ byte} = \frac{\mathrm{NLL}}{\log 2 \cdot \mathrm{bytes}}
$$

- NLL is a total. It grows with the length of the text.
- Perplexity divides by the number of tokens T. Change the tokeniser and T changes.
- Bits per byte divides by the bytes of the original text. No tokeniser can change that.

Notes: This is the Part 1 perplexity written for tokens. The same model with word tokens and with character tokens gives two perplexities and one bits-per-byte.

---
title: Worked example: three tokens, twelve bytes
subtitle: Held-out token probabilities 0.5, 0.25 and 0.25

| Quantity | Working | Value |
|---|---|---|
| NLL in nats | ln 2 + ln 4 + ln 4 = 5 ln 2 | 3.466 |
| NLL in bits | 1 + 2 + 2 | 5 |
| Perplexity | exp(3.466 / 3), the geometric mean of 2, 4 and 4 | 3.175 |
| Bits per byte | 5 / 12 | 0.417 |

- Cut the same text into 6 tokens with the same total: perplexity becomes exp(3.466 / 6) = 1.78. Bits per byte stays 0.417.
- Lab: one character bigram, 33.17 nats. Per character prediction: perplexity 6.31. Per word: 3,994. Bits per byte: 2.03 either way.
- Compare language models across tokenisers in bits per byte, or on the task metric

Notes: Do the table on the board, then ask what happens to each row when the token count doubles and the total stays the same. A lower token perplexity after re-tokenising is not a better model.

---
type: big
title: Check: a byte-level tokeniser has no unknown words. Does that make Amharic as cheap as English?

Notes: No. Coverage is not cost. Each Ge'ez letter is 3 bytes, so a byte model spends three positions per letter before any merge, and merges learned on English text do not join them.

---
type: section
title: Part 3: Measure honestly
subtitle: What number, on what data, against what?

---
title: Split by whatever makes two rows alike
subtitle: Two rows from the same source are not independent

| Data | Keep together in one split |
|---|---|
| News paragraphs (Task 9) | The article |
| Captions of paintings (Task 12) | The painting |
| Questions about images (Task 6) | The image |
| Tweets | The author |
| Speech clips | The speaker |

- Order of work: remove duplicates, then split, then fit anything that learns from data
- A vocabulary, a normaliser and a threshold all learn from data. Fit them on training rows only.
- Use the organisers' split when they give one. Check it for repeats yourself.

Notes: Task 12 has 173,745 annotations of 1,658 paintings, so each painting appears about 100 times. A random split by row puts every painting in both training and validation.

---
title: A leak improves the number and not the model
layout: split

- The bigram model beats the unigram, which beats uniform: 6.31, 14.49, 17
- Add the development document to the counts and perplexity falls to 4.75
- Nothing about the method changed
- Leaks in real projects are quieter:
  - the same tweet, retweeted, in both splits
  - a tokeniser or vocabulary fitted on all the data
  - a learning rate chosen on test accuracy

![](figures/x3_ladder.png)

Notes: Notebook section 3, alpha 0.5. The development document is 17 characters, so this is an illustration. Diagnostic question 4 asked why choosing a learning rate on test accuracy spoils the test estimate.

---
title: Choose on development data, report on test once
layout: split

- Smoothing strength α is a setting, like a learning rate
- Development text with nothing new: the smallest α wins
- Development text with two unseen transitions: α = 0.1 wins, and 0.01 is worse
- The α you pick was fitted to the development set. Its score there flatters you.
- Open the test set after the method is frozen
- Task 7 enforces this: two test submissions and one final per track

![](figures/x3_smoothing.png)

Notes: Notebook section 3. At alpha 0.01 the perplexities are 2.90 and 6.10; at 0.1 they are 3.76 and 5.44.

---
title: Your number needs a number beside it
subtitle: The baselines your paper will report

| Baseline | What it tells you |
|---|---|
| Majority class or uniform | The floor. Is the metric hiding class imbalance? |
| A cheap model: unigram, bag of words | How much the easy signal gives |
| The organisers' baseline, reproduced | That your pipeline and scorer are right |
| Your system with one part removed | That the part you added does the work |

- Task 12, subtask 1: the organisers' multimodal baseline scores macro-F1 0.535. Their text-only baseline scores 0.550.
- Adding the image made that baseline worse. A table without the text-only row would hide it.

Notes: Both baseline figures are from the Task 12 card. A score of 0.54 sits between the two baselines, which is the only way to say whether it is good.

---
type: section
title: Part 4: Text classification
subtitle: One label, or several, for each text

---
title: Text classification is everywhere

| Where | The question a model answers | Labels |
|---|---|---|
| Your inbox | Is this spam? | spam, not spam |
| A social platform | Is this post harmful? | hate, abuse, neither |
| A shop | Is this review positive? | positive, negative, neutral |
| A news site | What is this article about? | politics, sport, health, … |
| A multilingual feed | Which language is this? | Hausa, Yoruba, Igbo, English, … |

- Each row is the same job: a text goes in, a label from a fixed set comes out
- Four of your five shared tasks score a classifier

Notes: Ask for one more example from the room before moving on. Task 7 is the exception: it scores generated text.

---
title: Three kinds of classification, and what each fixes
subtitle: The kind sets the output layer, the loss and the metric

| Kind | Output | Example in this course | Output layer | Usual metric |
|---|---|---|---|---|
| Binary | One of two labels | AfriGuard: refuse this prompt, or answer it | One sigmoid and a threshold | F1 on the positive class |
| Multiclass | One of K labels | Task 12 subtask 1: one of eight emotions | Softmax over K | Macro-F1 or accuracy |
| Multilabel | A subset of K labels | Task 9: any of 14 frames for a paragraph | K sigmoids, K thresholds | Micro-F1 or macro-F1 |

- Check the task rules before you choose. The organisers' scorer settles the metric.
- Task 12 subtask 2 asks for a distribution over annotators, not a label. Read the card.

Notes: Ask: can a caption be both sad and fearful? If yes, the task is multilabel. Students who pick the wrong kind lose a week. AfriHate (Muhammad et al., 2025) is multilabel: a post can be insult, threat and hate together.

---
title: Bag of words: a text becomes a count vector
subtitle: Notebook section 4

| Text | helpful | confusing | clear | the | tutor | … |
|---|---|---|---|---|---|---|
| The tutor was kind and helpful | 1 | 0 | 0 | 1 | 1 | … |
| A confusing and unpleasant tutorial | 0 | 1 | 0 | 0 | 0 | … |

- The vocabulary is built on training rows only. The second row's "unpleasant" is not in it, so it is dropped.
- Order is gone: "not helpful" and "helpful, not" give the same vector
- 23 training words in the notebook; 100,000 or more on a real corpus. Most entries are zero.
- Pipeline: data split by source · a vector per text · a model from vector to score · a loss · fit · select on development data · test once

Notes: Six of the development words in the notebook are unknown. Ask what the classifier can still use: helpful, confusing, clear, unclear. Rules ("Nigeria" and "prince" means spam) are transparent and break when the language shifts; weights follow the data.

---
title: Logistic regression: a weight per word, a sigmoid on the sum
layout: split

$$
z = \mathbf{w}\cdot\mathbf{x} + b \qquad p(y=1\mid\mathbf{x}) = \sigma(z) = \frac{1}{1+e^{-z}}
$$

- Each word has one weight. The score z adds the weights of the words present, times their counts.
- A positive weight pushes the text towards the positive label. The bias sets where the sum crosses 0.5.
- The sigmoid squashes any score into (0, 1): z = 0 gives 0.5, z = 2 gives 0.88, z = −2 gives 0.12
- The pink curve is the loss when the true label is positive: large when the model is confident and wrong

![](figures/x3_sigmoid.png)

Notes: σ(2) = 1/(1 + e⁻²) = 0.881. Read the two curves together: the loss is −log of the probability given to the true label.

---
title: The loss is the cross-entropy of Part 1, with two outcomes

$$
\mathcal{L} = -\,y\log\sigma(z) - (1-y)\log\left(1-\sigma(z)\right) \qquad \frac{\partial\mathcal{L}}{\partial\mathbf{w}} = \left(\sigma(z)-y\right)\mathbf{x}
$$

- y is 1 for positive and 0 for negative. Only one of the two terms is live for each row.
- The gradient is the error times the input. A wrong, confident prediction moves the weights most.
- Day 4's next-token gradient has the same shape: prediction minus target

Notes: Write the gradient on the board from the loss. Students who did the derivation in their ML course can check; the others see that it is three lines.

---
title: Worked example: one gradient step
subtitle: Two words, weights w = (1.0, −1.0), bias 0, learning rate 0.5

| Step | Working | Value |
|---|---|---|
| Input | "helpful" once, "confusing" once: x = (1, 1), label y = 1 | |
| Score | z = 1.0·1 + (−1.0)·1 + 0 | 0 |
| Probability | σ(0) | 0.5 |
| Loss | −log 0.5 | 0.693 |
| Gradient | (σ(z) − y)·x = (−0.5, −0.5) | |
| New weights | w − 0.5·gradient | (1.25, −0.75) |

- Both words moved towards "positive", including "confusing". One example cannot tell which word did the work.
- Over eight training rows "confusing" only appears with negative labels, so its weight ends at −1.43

Notes: Do the steps on the board before showing the table. 0.693 is ln 2, the loss of a coin toss: every untrained classifier starts here. The notebook's final weights are helpful 2.59, confusing −1.43.

---
title: Training by gradient descent: the loss falls, the weights talk
subtitle: Notebook section 4: eight rows, 200 steps, learning rate 0.5
layout: split

- The same three steps, on all eight rows at once, 200 times: `w -= lr * X.T @ (p - y) / n`
- Step 1: 0.693. Step 10: 0.480. Step 50: 0.183. Step 200: 0.049.
- Words seen only with one label get large weights: helpful 2.59, awful −2.36
- Words seen with both ("the", "was") stay near zero
- Development accuracy: 1.0, from four known words. Nothing was learned about "hated" or "enjoyable".

![](figures/x3_loss.png)

Notes: Ask for a prediction before the cell: which word gets the most negative weight? Answer in the run: awful, −2.36.

---
title: Accuracy is the share of rows you got right
layout: split

- 1,000 emails, 50 of them spam
- **Lazy model:** says "not spam" to everything. 950 right. Accuracy 0.95.
- **Smart model:** finds 40 of the 50 spam, raises 30 false alarms. 960 right. Accuracy 0.96.
- One point apart. One of them is useless.
- Accuracy works when the labels are balanced and every error costs the same. Neither holds for most tasks.

![](figures/x3_imbalance.png)

Notes: The lazy model's F1 on spam is 0: it never finds one. Ask the class for a task where the rare class is the one that matters: hate speech, fraud, a rare emotion in Task 12.

---
title: The confusion matrix counts four kinds of outcome
subtitle: The smart filter: 1,000 emails, 50 spam; it flags 70, of which 40 are spam

| | Predicted spam | Predicted not spam |
|---|---|---|
| **Is spam** | True positive, TP = 40 | False negative, FN = 10 |
| **Is not spam** | False positive, FP = 30 | True negative, TN = 920 |

- The rows are the truth, the columns the prediction. The diagonal is right; the rest is wrong.
- Accuracy is the diagonal over everything: (40 + 920) / 1,000 = 0.96
- The next slide reads the same four numbers three ways

Notes: Draw the empty matrix on the board and fill it from the sentence in the subtitle.

---
title: Precision, recall and F1 from the same four numbers

$$
\mathrm{precision} = \frac{TP}{TP+FP} = \frac{40}{70} = 0.571 \qquad \mathrm{recall} = \frac{TP}{TP+FN} = \frac{40}{50} = 0.800
$$
$$
F_1 = \frac{2\cdot\mathrm{precision}\cdot\mathrm{recall}}{\mathrm{precision}+\mathrm{recall}} = 0.667
$$

- Precision: of the rows you called spam, how many were. Low precision is the cost the user sees: good mail in the spam folder.
- Recall: of the spam, how much you found. Low recall is the cost nobody sees until harm is done.
- F1 is the harmonic mean, low when either is low: precision 1.0 and recall 0.01 give 0.02, not 0.5
- The threshold trades one for the other. Choose it on development data.

Notes: Do the three numbers on the board. The harmonic-mean point is the commonest confusion: students read F1 as an average.

---
title: The lazy model under the same formulas

| Quantity | Lazy: never says spam | Smart: finds 40 of 50 |
|---|---|---|
| TP, FP, FN, TN | 0, 0, 50, 950 | 40, 30, 10, 920 |
| Accuracy | 0.950 | 0.960 |
| Precision | 0 (0/0, by convention 0) | 0.571 |
| Recall | 0 | 0.800 |
| F1 | 0 | 0.667 |

- Accuracy moved from 0.95 to 0.96. F1 moved from 0 to 0.67. Report the one that moves.
- Your turn B in the lab: write `precision_recall_f1` with 0 where a denominator is 0

---
title: Which error costs more? The task decides.

| Task | Expensive error | So favour |
|---|---|---|
| Hate speech moderation | A hateful post left up (missed positive) | Recall, then review the flags by hand |
| Medical triage | A severe case called mild | Recall |
| Spam folder | A job offer filed as spam | Precision |
| Fraud block | A real purchase blocked | Precision, with a cheap check for the rest |

- Each row is the same classifier with a different threshold and a different human step after it
- Write the expensive error of your shared task on your task card today

Notes: The notebook's discussion question 2 asks who is harmed by low recall in hate-speech detection, and who by low precision.

---
title: Many classes: average per class, pool the counts, or weight by size

- **Macro-F1:** compute F1 for each class, then average. Every class weighs the same, however rare.
- **Micro-F1:** pool TP, FP and FN over all classes, then compute one F1. Frequent classes dominate.
- **Weighted F1:** average the per-class F1 weighted by class size. AfriGuard scores with it, per language.
- Task 12 subtask 1 is macro-F1 per language. Task 9 is micro-F1 over 14 frames. Read the card.
- A majority predictor on eight balanced classes: accuracy 0.125, macro-F1 0.028
- Day 11 derives both and adds the paired test that says whether two systems differ

Notes: The macro-F1 of a majority predictor on K classes with majority share p is 2p/(K(1+p)); with K = 8 and p = 1/8 that is 0.028. Keep it short: day 11 goes deeper.

---
type: big
title: Check: a hate-speech detector has precision 0.9 and recall 0.3. Who is harmed, and what would you change?

Notes: Harmed by the low recall: the targets of the 70% of hateful posts left up. Lower the threshold to raise recall; precision falls, so more benign posts get flagged, and those authors are harmed instead. The fix is a human review queue for the flags, sized to the precision you can afford. Day 6 meets the same trade-off as refusal and over-refusal.

---
type: section
title: Part 5: Word vectors
subtitle: From a slot in a table to a point in space

---
title: One-hot: a slot per word, and two failures

| Word | Vector (vocabulary of 5) |
|---|---|
| hotel | (0, 0, 1, 0, 0) |
| motel | (0, 1, 0, 0, 0) |
| apple | (0, 0, 0, 0, 1) |

- **No similarity.** Every pair of words has dot product 0. "hotel" is as far from "motel" as from "apple".
- **No transfer.** A model that learned "I stayed at a hotel" learns nothing about "I stayed at a motel". A word outside the vocabulary has no vector at all.
- Bag of words is a sum of one-hot vectors, so Part 4's classifier inherits both failures

Notes: Both failures matter more for African languages: less labelled data, so more words seen once or never. The notebook dropped six development words this way.

---
title: The distributional hypothesis
subtitle: "You shall know a word by the company it keeps" (Firth, 1957)

| | drove | fast | sugar | pinch |
|---|---|---|---|---|
| car | 12 | 9 | 0 | 1 |
| automobile | 7 | 5 | 0 | 0 |
| apricot | 0 | 0 | 8 | 6 |
| pineapple | 0 | 1 | 9 | 7 |

- The neighbours of a word tell you what it means. Count them: each row is a vector, one axis per context word.
- Rows that look alike are words that mean alike: car and automobile share drove and fast
- The same trick works in any language with enough text. It needs no dictionary and no linguist.

Notes: Illustrative counts, not from a corpus. Ask the class for a Hausa or Swahili word with two meanings and what neighbours would separate them. "bank" by the river and "bank" with a loan get one row each way: keep that problem for day 3.

---
title: Cosine similarity compares directions, not lengths
layout: split

$$
\cos(\mathbf{a},\mathbf{b}) = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}
$$

- Two context words only, so the vectors can be drawn: car (9, 1), automobile (5, 0), pineapple (1, 7)
- cos(car, automobile) = 45 / (9.06 · 5) = 0.99
- cos(car, pineapple) = 16 / (9.06 · 7.07) = 0.25
- A frequent word has a long vector. Cosine ignores that and keeps the angle.
- Raw counts have two more problems: the matrix is V by V and almost all zeros, and "the" sits next to everything

![](figures/x3_cosine.png)

Notes: ‖(9, 1)‖ = √82 = 9.06; ‖(1, 7)‖ = √50 = 7.07. The notebook's `neighbours` function is this formula over all words.

---
title: TF-IDF: weight a word by how rare it is across documents
subtitle: Notebook section 4: eight training documents

$$
\mathrm{tfidf}(t,d) = \mathrm{tf}(t,d)\times\mathrm{idf}(t), \qquad \mathrm{idf}(t) = \log\frac{1+N}{1+\mathrm{df}(t)} + 1
$$

| Word | Documents containing it, of 8 | idf |
|---|---|---|
| this | 4 | log(9/5) + 1 = 1.588 |
| a | 2 | log(9/3) + 1 = 2.099 |
| wonderful | 1 | log(9/2) + 1 = 2.504 |

- tf is the count in the document; df is the number of documents that contain the word. Common words shrink, rare words grow.
- The weighting knows nothing about sentiment, only about rarity. Used for document vectors (search, the Task 9 baseline) and as classifier features.

Notes: This is scikit-learn's smoothed formula. On eight documents it changes little; on thousands it stops "the" and "was" crowding the weights.

---
title: Skip-gram: predict the neighbours from the word
subtitle: Mikolov et al., 2013. Notebook section 6.

$$
\mathcal{L} = -\log\sigma(\mathbf{v}_c\cdot\mathbf{u}_o) - \sum_{j=1}^{k}\log\sigma(-\mathbf{v}_c\cdot\mathbf{u}_j)
$$

- Slide a window over the text. The word in the middle is the centre c; the others are its contexts o. "the tutor teaches swahili on monday", window 2, centre "teaches": contexts tutor, the, swahili, on.
- Each word gets a short dense vector, 50 to 1,000 numbers, all learned. Similar words get similar vectors because they are predicted from similar neighbours.
- Push the true pair together and k random pairs apart. The dot product through a sigmoid is Part 4's logistic regression: is this a real pair?
- The task is a pretext. Nobody needs the predictions; the vectors are the product.

Notes: Compare with the gradient slide in Part 4: prediction minus target, times the input. The only change is that the "input" is itself a learned vector. Notebook: k = 3 negatives, learning rate 0.05, dimension 8, 200 epochs, five lines of NumPy.

---
title: Twenty sentences, 200 epochs, and the languages find each other
subtitle: Notebook section 6, seed 42
layout: split

- Before training, nearest to "swahili": the, coffee, yoruba
- After: hausa 0.91, amharic 0.90, yoruba 0.81
- Nearest to "tea" after: water 1.00, coffee 0.86
- The model saw no definition. The four languages appear after "teaches" and "speak", so they move together.
- A toy: real training uses billions of tokens and 300 dimensions

![](figures/x3_embeddings.png)

Notes: The figure projects the 8-dimensional vectors onto their first two principal directions. Grey points are the other words. Ask what would happen to "lab", which appears both as a room and as a session: one vector, both uses.

---
title: fastText: a word is the sum of its character pieces
subtitle: Bojanowski et al., 2017

| Word | Meaning | Trigrams inside the word |
|---|---|---|
| ninasoma | I am reading | nin, ina, nas, aso, som, oma |
| anasoma | she is reading | ana, nas, aso, som, oma |
| tunasoma | we are reading | tun, una, nas, aso, som, oma |

- Cut each word into character n-grams, give each n-gram a vector, and sum them. Skip-gram training is unchanged.
- The three forms share nas, aso, som, oma, so they share most of their vector. word2vec sees three unrelated words.
- A word never seen in training still gets a vector from its pieces. Little text and long words favour fastText.

Notes: Boundary n-grams such as <ni and ma> are left out of the table for space. Hausa works the same way: ɗalibi and ɗalibai (student, students). Part 2's BPE found the Swahili marker -na- by counting; fastText uses fixed-length pieces and sums rather than concatenates.

---
title: Static or contextual: one vector, or one per use

| | Static (word2vec, fastText) | Contextual (ELMo, BERT, today's LLMs) |
|---|---|---|
| Vectors per word | One, for the type | One per occurrence |
| "bank" by the river | Same as the money bank | Different |
| Computed by | A lookup table | Running the sentence through a model |
| Cost | Microseconds | A forward pass |

- "He swung the bat." "A bat flew out of the cave." A contextual model gives the two bats different vectors.
- Day 3 builds the layers that compute a vector from the whole sentence. Day 4 pretrains them so the vectors transfer.

---
type: big
title: Your classifier scores F1 0.92 on development data and 0.61 on the organisers' test set. Name three things that could have happened.

Notes: Take three answers. Candidates: the threshold and vocabulary were tuned on development data that overlaps training (a leak, Part 3); development and test come from different sources or languages; the development set is small, so 0.92 is a noisy number; the test labels follow a different annotation guideline. Day 11 gives the paired test and the confidence interval.

---
title: Lab: 40 minutes

- Open `course/tutorials/x3_lm_classification.ipynb`. NumPy only.
- Sections 1 to 6, together: count word bigrams on the board corpus, count BPE pairs, fit the character baseline ladder and cause a leak, train logistic regression on bag of words and TF-IDF, score it, train skip-gram
  - Predict each output before you run the cell
- Section 7, in pairs: write two functions until the tests pass
  - `bpe_merge_step`, with the tie-break rule
  - `precision_recall_f1`, with 0 where a denominator is 0
- Teams: tonight, count rows per label and per language in your task's training file, and run the majority baseline in the task's metric

---
title: Readings

### Before the next session (30 minutes)
- Jurafsky and Martin. Speech and Language Processing, chapter 3 (n-grams), sections 3.1 to 3.5, and chapter 5 (logistic regression), sections 5.1 to 5.4.
- Petrov et al., 2023. Language Model Tokenizers Introduce Unfairness Between Languages. Sections 1 to 3.

### For your task
- The rules page and the metric section of your task's card in `course/SEMEVAL_TASK.md`. Fill the team addendum by day 3.

### Going deeper
- Jurafsky and Martin, chapter 6 (vector semantics). Sennrich et al., 2015 (BPE). Mikolov et al., 2013 (skip-gram). Bojanowski et al., 2017 (fastText). Muhammad et al., 2023 (AfriSenti, the baselines section).

Notes: Links are in the lecture notes.

---
title: Exit ticket

Write three lines and hand them in.

- The bigram probability p(lab | the) from the board corpus, and what α = 1 does to it
- Your task's metric, and whether it is macro, micro or something else
- One word in your task's language that fastText would handle and word2vec would not, and why

Quiz 2 opens day 3: six questions, ten minutes.
