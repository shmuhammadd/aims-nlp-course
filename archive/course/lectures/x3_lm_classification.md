# Optional module 3 — Language models, tokens, text classification and word vectors

[Course home](../../README.md) · Optional, self-study before day 2 · 120 minutes if taught · [Slides](../slides/x3_lm_classification.pptx) · [Notebook](../tutorials/x3_lm_classification.ipynb) · [Exercises](../exercises/x3_lm_classification.md) · [Quiz](../quizzes/x3_lm_classification.md)

## Learning outcomes

- Write the chain rule for a sentence, state the Markov assumption, estimate a bigram probability from counts, and smooth it.
- Run one byte-pair-encoding merge by hand, and say why perplexity cannot be compared across tokenisers while bits per byte can.
- Split data by its source of dependence and report a baseline beside every result.
- Train a logistic-regression classifier on word counts by gradient descent, and compute a confusion matrix, precision, recall and F1 by hand.
- Explain why one-hot vectors cannot express similarity, and what skip-gram and fastText vectors add.

## Session plan

| Minutes | Activity |
|---|---|
| 0–20 | [Reading quiz](../slides/Quiz/reading_quiz_africanlp.md) on the two African NLP papers, closed book. Collect it before the slides. |
| 20–32 | Slides 4–17: language models. Chain rule, Markov, counting on the board (slides 9–11), zero counts and smoothing (12–14), perplexity (15); check question (16) |
| 32–42 | Slides 18–29: tokens. Units, Unicode, BPE on the board (23–24), what tokenisers cost, NLL, perplexity and bits per byte (28); check question (29) |
| 42–46 | Slides 30–34: splits, leaks, choosing on development data, baselines |
| 46–58 | Slides 35–49: text classification. Kinds, bag of words, logistic regression and one gradient step (41), accuracy, the confusion matrix (44), precision, recall and F1 (45), which error costs more; check question (49) |
| 58–65 | Slides 50–58: word vectors. One-hot, the distributional hypothesis, cosine, TF-IDF, skip-gram (55), fastText, static against contextual (58) |
| 65–70 | Break |
| 70–110 | [Notebook 2](../tutorials/x3_lm_classification.ipynb): sections 1–6 together, section 7 in pairs |
| 110–115 | Slide 59: the 0.92 against 0.61 question, then the practical questions in pairs |
| 115–120 | Slides 60–62 and the exit ticket |

Five parts in 45 minutes is brisk. The worked examples (12–14, 17, 28–29, 34, 50, 53–55) are done on the board at board pace; the rest of the slides are read, not recited. If time runs short, slides 58–67 go in the gaps while notebook cells run.

## Teaching notes

### Where the day sits
Day 1 was the course, the two instructors, the shared tasks and the diagnostic. Today is the first mechanism and the first classifier, and it starts from zero: a language model as a next-word predictor estimated by counting, then a classifier that learns a weight per word, then vectors for words. Day 3 replaces counts with a network, day 4 trains that network on the web, day 5 adapts it. The reading quiz on Adebara and Abdul-Mageed (2022) and Alabi et al. (2025) takes the first 20 minutes. Remind teams that the addendum on their task card is due day 3 and the reproduced baseline day 5.

### A language model predicts the next word
Open with the slide "AIMS South Africa is located in ___". Everyone answers Cape Town. Ask how they knew: they have seen the phrase. A language model assigns a probability to each candidate next word and, by multiplying, to a whole sentence. That score picks the fluent candidate in spelling correction, speech recognition and translation. Every model in this course, from a bigram to Llama, is a next-token predictor. The architecture changes; the task does not.

### The chain rule, the Markov assumption and counting
The chain rule is exact: $p(w_1,\ldots,w_n)=\prod_t p(w_t\mid w_1,\ldots,w_{t-1})$. Write the four factors of "the class starts today" on the board and ask how often "the class starts" will appear in a billion words, then ask about a 20-word history. The Markov assumption keeps the last $n-1$ words only. It is wrong ("the computer which I had just put into the room on the fifth floor crashed") and useful, because short histories can be counted. Day 3 removes the window.

The maximum-likelihood estimate is $p(w_t\mid w_{t-1})=c(w_{t-1},w_t)/c(w_{t-1})$: count and divide, no gradient, no iteration. Pad each sentence with `<s>` and `</s>`. Do the board example before its slide, on the three sentences the notebook uses as training documents:

```
<s> the class starts today </s>
<s> the lab starts today </s>
<s> the class ends soon </s>
```

$c(\text{the})=3$, $c(\text{the},\text{class})=2$, so $p(\text{class}\mid\text{the})=2/3$ and $p(\text{lab}\mid\text{the})=1/3$. "the class starts today" has probability $1\cdot 2/3\cdot 1/2\cdot 1\cdot 1=1/3$. Then score "the lab ends soon": the pair "lab ends" never occurs, so the sentence is impossible.

### Smoothing and perplexity
Add-α smoothing: $p(w_t\mid w_{t-1})=(c(w_{t-1},w_t)+\alpha)/(c(w_{t-1})+\alpha V)$, with $V=9$ (seven words plus two boundary symbols). With α = 1 the smoothed sentence is $1/3\cdot 1/6\cdot 1/10\cdot 1/5\cdot 1/5=1/4500$, and the seen sentence drops from $1/3$ to $0.0011$: add-one gives too much away, so α is chosen on development data (Part 3).

Work in logs: $\log(1/3)=-1.10$ nats $=-1.58$ bits. Perplexity is $p(w_1\ldots w_N)^{-1/N}$, the geometric mean of $1/p$ over the $N$ predictions. Say the die sentence twice: perplexity $V$ means the model is as unsure as a fair $V$-sided die; the smoothed sentence has perplexity $4500^{1/5}=5.4$. It means something only on text the counts never saw. The real test is extrinsic: put the model in a system and score the system. For the shared task that is the organisers' scorer.

### Where counting stops
Sparsity: a 50,000-word vocabulary has 2.5 billion possible bigrams. No generalisation: "the lab starts today" teaches nothing about "the lecture begins today". A fixed window. Part 5 answers the second with word vectors and day 3 the third with attention. The counts keep one job: the cheapest baseline you will ever fit.

### Tokens are an engineering choice
From here the unit is the token. "The class starts today." is 4 words, 23 code points and 23 bytes. The Swahili "Darasa linaanza leo." is 3 words. The Amharic greeting ሰላም is 3 code points and 9 bytes. "é" is one code point or two; NFC joins them where a joined form exists, and leaves Yoruba ọ̀ as ọ plus a grave mark. Normalise once, before splitting, and report the form. Careless normalisation erases tone marks, which carry meaning in Yoruba.

### Byte-pair encoding, by hand
BPE (Sennrich et al., 2015) starts with one symbol per character, merges the most frequent adjacent pair, records the merge and repeats. New text is tokenised by replaying the merges. On *ninasoma*, *anasema*, *unalala*, *tunakula* (30 symbols) the first merge is *na*, the present-tense marker, found by counting alone; the second is *la*; the third is a tie, and the notebook takes the pair that sorts first. Unigram tokenisation (Kudo, 2018) prunes a large vocabulary instead; SentencePiece implements both.

A tokeniser trained on three English sentences covers a held-out English sentence in 6 tokens for 14 letters and needs 13 for the 15 letters of "darasi ya fara yau". Petrov et al. (2023) measured production tokenisers on parallel text: token counts differed by up to 15 times, the gap remained for multilingual tokenisers, and byte-level models differed by over 4 times. Three causes can be checked on your own data: little training text, a script outside ASCII, long words. A high token count measures cost, not accuracy.

### Loss and comparability
$\mathrm{NLL}=-\sum_t\log p(x_t\mid x_{<t})$; perplexity is $\exp(\mathrm{NLL}/T)$; bits per byte is $\mathrm{NLL}/(\log 2\cdot\text{bytes})$. Perplexity divides by the token count, which the tokeniser sets, so token perplexities from different vocabularies cannot be compared. In the notebook one model with 33.17 nats has perplexity 6.31 per character prediction and 3,994 per word, and 2.81 bits per byte either way.

### Splits, leaks and baselines
Split by the source of dependence: the article, the painting, the author, the speaker. Task 12 has 173,745 annotations of 1,658 paintings, so a random split by row puts every painting on both sides. Remove duplicates, split, then fit the vocabulary, the normaliser and every other data-dependent step on training rows; choose settings on development data; open the test set once. In the notebook, leaking the development document into the bigram counts lowers its perplexity from 6.31 to 4.75 with no change to the method. The ladder is uniform 17, unigram 14.49, bigram 6.31. On Task 12 subtask 1 the organisers' multimodal baseline scores macro-F1 0.535 and their text-only baseline 0.550: only the text-only row shows that the image made that system worse.

### Text classification
Binary (AfriGuard: refuse or answer), multiclass (Task 12 subtask 1: one of eight emotions) and multilabel (Task 9: any of 14 frames) fix the output layer, the loss and the metric: one sigmoid and a threshold, a softmax over K, or K sigmoids with K thresholds. Task 12 subtask 2 asks for a distribution over annotators and is neither.

Bag of words counts each vocabulary word in the text; the vocabulary is built on training rows only, and order is lost. Logistic regression: score $z=\mathbf{w}\cdot\mathbf{x}+b$, probability $\sigma(z)$, loss $-y\log\sigma(z)-(1-y)\log(1-\sigma(z))$, gradient $(\sigma(z)-y)\,\mathbf{x}$, the error times the input. Day 4's next-token gradient has the same shape. Do the two-word step on the board before its slide. In the notebook the loss falls from 0.693 to 0.049 in 200 steps; helpful ends at 2.59 and awful at −2.36; development accuracy is 1.0 from four known words, which is a number tested on four rows.

### Measuring a classifier
On 1,000 emails with 50 spam, the lazy model has accuracy 0.95 and finds nothing; the smart model (40 of 50 found, 30 false alarms) has accuracy 0.96. Do the confusion matrix on the board: TP 40, FP 30, FN 10, TN 920. Precision $40/70=0.571$, recall $40/50=0.800$, F1 0.667; the lazy model scores 0 on all three. F1 is the harmonic mean: precision 1.0 and recall 0.01 give 0.02. The threshold trades one for the other and the task decides which error costs more. Macro-F1 averages per class, micro-F1 pools the counts, weighted F1 weights by class size (AfriGuard). A majority predictor on eight balanced classes has macro-F1 0.028. Day 11 adds the paired test.

### Word vectors
One-hot vectors give every pair of words dot product 0 and give an unseen word nothing; bag of words inherits both failures. The distributional hypothesis (Firth, 1957): count a word's neighbours and rows that look alike belong to words that mean alike, compared by cosine similarity. TF-IDF reweights counts by rarity across documents, with the smoothed $\mathrm{idf}(t)=\log\frac{1+N}{1+\mathrm{df}(t)}+1$; in the notebook "this" gets 1.588 and a word in one document 2.504.

Skip-gram with negative sampling (Mikolov et al., 2013) learns a dense vector per word by pushing each (centre, context) pair together and $k$ random pairs apart; the gradient for the true pair is logistic regression again. On the notebook's twenty sentences, after 200 epochs at dimension 8, the nearest neighbours of "swahili" are hausa (0.91), amharic (0.90) and yoruba (0.81). fastText (Bojanowski et al., 2017) sums the vectors of a word's character n-grams, so *ninasoma*, *anasoma* and *tunasoma* share most of their vector and an unseen form still gets one. All of these are static: one vector per type. Contextual vectors (ELMo, BERT, today's LLMs) come from running the sentence through a model; day 3 builds those layers and day 4 pretrains them.

## Worked example

A model gives three held-out tokens probabilities 0.5, 0.25 and 0.25. The text is 12 bytes long.

| Quantity | Working | Value |
|---|---|---|
| NLL in nats | $\ln 2+\ln 4+\ln 4=5\ln 2$ | 3.4657 |
| NLL in bits | $1+2+2$ | 5 |
| Perplexity | $\exp(3.4657/3)$ | 3.1748 |
| Bits per byte | $5/12$ | 0.4167 |

Cut the same text into 6 tokens with the same total NLL. Perplexity becomes $\exp(3.4657/6)=1.78$ and bits per byte stays 0.4167. A lower token perplexity after re-tokenising is not evidence of a better model.

The spam filter: 1,000 emails, 50 spam, 70 flagged of which 40 are spam. TP 40, FP 30, FN 10, TN 920. Accuracy $960/1000=0.960$, precision $40/70=0.571$, recall $40/50=0.800$, F1 $2\cdot0.571\cdot0.8/(0.571+0.8)=0.667$. The lazy filter has TP 0, so precision, recall and F1 are all 0 while its accuracy is 0.950.

## Guided tutorial

**Question:** How much do the unit, the split and the baseline change a reported number, and what does a classifier learn from counts?

The notebook builds the board bigram model in code and checks $p(\text{class}\mid\text{the})=2/3$, the sentence probability $1/3$, the zero for "the lab ends soon" and its add-one value $1/4500$; counts BPE pairs on the four Swahili verbs; fits a smoothed character bigram on the same three documents, sweeps α, leaks the development document and computes bits per byte; builds a 23-word vocabulary on the eight synthetic sentiment rows, computes the smoothed idf, trains logistic regression for 200 steps, scores it with a confusion matrix and the spam example; and trains skip-gram on twenty sentences written for the course. Students write `bpe_merge_step` and `precision_recall_f1` against tests. All texts are toys; the numbers show mechanisms only.

**Shared-task path:** each team opens its task's training file, counts rows per label and per language, scores the majority baseline and a bag-of-words classifier with the task's metric, and checks for repeats across splits. The exercise sheet asks for these numbers.

**Real models:** `extensions/hf_text.py` audits the same strings with a production tokeniser; `extensions/afrisenti_baseline.py` fine-tunes an encoder on AfriSenti. See the [extension guide](../extensions/README.md).

## Practical questions

1. A tokeniser uses twice as many tokens for Hausa as for English on your sample. What can you conclude, and what can you not?
2. Why is fitting the vocabulary before splitting the data a leak?
3. A hate-speech detector has precision 0.9 and recall 0.3. Who is harmed by the low recall, and who would be harmed if you raised recall by lowering the threshold?

## After class

Complete the [exercise sheet](../exercises/x3_lm_classification.md) in 45–60 minutes. Fill the team addendum on your task card by day 3. Read sections 3.1–3.5 and 5.1–5.4 of Jurafsky and Martin and sections 1–3 of Petrov et al. before the next session (30 minutes). [Quiz 2](../quizzes/x3_lm_classification.md) opens day 3.

## Readings

**Required**
- [Speech and Language Processing, chapter 3: N-gram Language Models](https://web.stanford.edu/~jurafsky/slp3/3.pdf) (Jurafsky and Martin). Sections 3.1–3.5: n-grams, estimation, perplexity, smoothing.
- [Speech and Language Processing, chapter 5: Logistic Regression](https://web.stanford.edu/~jurafsky/slp3/5.pdf) (Jurafsky and Martin). Sections 5.1–5.4: the classifier, the loss and the gradient used today.
- [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425) (Petrov et al., 2023). Sections 1–3: the token-count audit across languages.

**For your task**
- [Shared task cards](../SEMEVAL_TASK.md). Read your task's card and its rules page, note the metric, and fill the team addendum.

**Going deeper**
- [Speech and Language Processing, chapter 6](https://web.stanford.edu/~jurafsky/slp3/6.pdf): vector semantics, TF-IDF, word2vec.
- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (Sennrich et al., 2015). The BPE paper.
- [SentencePiece](https://arxiv.org/abs/1808.06226) (Kudo and Richardson, 2018). Trains BPE and unigram tokenisers from raw text.
- [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546) (Mikolov et al., 2013). Skip-gram with negative sampling.
- [Enriching Word Vectors with Subword Information](https://arxiv.org/abs/1607.04606) (Bojanowski et al., 2017). fastText.
- [AfriSenti](https://aclanthology.org/2023.emnlp-main.862/) (Muhammad et al., 2023). Sentiment in 14 African languages; read the data-collection and baselines sections.
