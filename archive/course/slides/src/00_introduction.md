type: title
title: Advanced Language and Multimodal Models
subtitle: Course introduction · AIMS 2026
footer: Shamsuddeen Hassan Muhammad ; Google DeepMind Academic Fellow, AI2050 Fellow ; and Royal Society Fellow ; Imperial College London || Idris Abdulmumin ; Postdoctoral Research Fellow ; Data Science for Social Impact (DSFSI) ; University of Pretoria

![](figures/00_hello.png)

Notes: "Hello" in five African languages from this year's shared tasks, then an image and a speech clip: the three kinds of input this course covers.

---
title: Who is Shamsuddeen?
subtitle: shmuhammadd.github.io
layout: split

- BSc Computer Science, Bayero University, Kano, Nigeria
- MSc Computer Science, University of Manchester, UK
- PhD Machine Learning, University of Porto, Portugal
- Google DeepMind Academic Fellow, AI2050 Fellow and Royal Society Fellow, Imperial College London
- Senior Lecturer, Bayero University, Kano
- Co-organiser of SemEval-2027 Task 12, ArtEmotion-28

![](figures/00_path_shamsuddeen.png)

Notes: Logos run in the order of the bullets. Mention the AfriSenti and BRIGHTER shared tasks if students ask what organising involves.

---
title: Who is Idris?
subtitle: abumafrim.github.io
layout: split

- BSc Computer Science, Bayero University, Kano, Nigeria
- MSc Computer Science, Nottingham Trent University, UK
- PhD Computer Science (machine translation), Bayero University, Kano
- Postdoctoral Research Fellow, Data Science for Social Impact (DSFSI), University of Pretoria, South Africa

![](figures/00_path_idris.png)

Notes: Roles as on last year's slide (25 November 2025). Check with Idris before class that they are current.

---
title: Advanced Language and Multimodal Models
subtitle: Three weeks, fifteen sessions, one shared-task paper

- How language and multimodal models are trained, adapted, aligned, evaluated and steered
- Taught with African languages and limited compute in view
- You build each mechanism in a small NumPy lab, then use it in a shared task
- Your team enters the SemEval-2027 or the AfricaNLP 2027 shared task and writes a system description paper

Notes: Last year's course was called Natural Language Processing and Large Language Models. This year adds images and speech, and the capstone is a real shared-task entry.

---
title: By the end of the course, you can
subtitle: Each line is a skill you will use in your capstone

- Implement causal attention and next-token training
- Explain prompting, LoRA, preference optimisation and safety alignment
- Build a multilingual dataset and measure how far annotators agree
- Work with image-text, vision-language and speech models
- Benchmark a system with the right metric and a paired significance test
- Find a direction in a model's activations and steer the model with it
- Defend a result with controlled ablations

Notes: These are the outcomes in the course README. The concept check on day 15 tests them.

---
title: Three weeks, one paper
subtitle: Every session feeds the system your team submits

| Week | Theme | Friday milestone |
|---|---|---|
| 1 | Tokens, Transformer, pretraining, LoRA, alignment | The organisers' baseline, reproduced |
| 2 | Multilingual data, CLIP, VLMs, speech, evaluation | One improvement; experiment plan frozen |
| 3 | Steering, retrieval and agents, efficiency, paper clinic | Paper, prediction package, defence |

Notes: Images arrive on day 7, so every team starts with text in week 1. Video and generative media are an optional module; no shared task uses them.

---
title: A day in this course
subtitle: Each session is 120 minutes

| Minutes | What happens |
|---|---|
| 10 | Quiz on the previous day |
| 50 | Concepts, a derivation and a worked example |
| 5 | Break |
| 40 | Notebook lab |
| 10 | Discussion |
| 5 | Exit ticket |

- After class: 45 to 60 minutes on the exercise sheet, 15 to 20 minutes of reading
- Over three weeks: 12 to 16 hours on the capstone. About 60 to 70 hours in all.

Notes: From course/SYLLABUS.md. Day 14 is a writing workshop and day 15 holds the defences.

---
title: How you are assessed
subtitle: Rank on the leaderboard earns no marks

| Component | Weight | What is marked |
|---|---|---|
| Three weekly portfolios | 45% | Five exercise sheets each, plus that week's milestone |
| Shared-task capstone | 45% | Paper, evaluation, system, reproducibility, task protocol, defence |
| Concept check | 10% | Individual, closed book, 25 minutes, on day 15 |

- You may use documentation and coding assistants. Say what you used.
- You must be able to explain every line you submit
- No invented runs, citations or numbers
- A careful negative result can earn full marks

Notes: Each portfolio is 15%. The capstone rubric is paper 25, evaluation 25, system 20, reproducibility 15, task protocol 10, defence 5. Quizzes are formative unless announced otherwise before day 1.

---
title: What you need before day 1
subtitle: The diagnostic shows what to revise. It is not a gate.

### Background
- Linear algebra: matrix shapes and products
- Probability, logarithms and cross-entropy
- Calculus: gradients and the chain rule
- Python and NumPy; PyTorch helps for the shared task
- Introductory machine learning: train, development and test splits; basic metrics

### The diagnostic
- Eight questions, 20 minutes, unmarked. Find it in `course/PREREQUISITES.md`.
- Three or more unfamiliar? Revise before day 1 and pair with a colleague in week 1.

Notes: The labs need NumPy only. Mark the diagnostic together today; it sets how fast we go through week 1.

---
type: section
title: What you already know
subtitle: The Google DeepMind AI Research Foundations path

---
title: You arrive with the DeepMind path behind you
subtitle: AI Research Foundations: eight courses, each built around Colab labs

| Course | Where this course picks it up |
|---|---|
| 01 Build Your Own Small Language Model | Day 1: language models and baselines |
| 02 Represent Your Language Data | Day 1: tokens; day 6: multilingual data |
| 03 Design and Train Neural Networks | Every lab |
| 04 Discover the Transformer Architecture | Day 2: the causal Transformer |
| 05 Finetune Your Model | Day 4: prompting, instruction tuning, LoRA |
| 06 Align Your Model | Day 5: alignment |
| 07 Accelerate Your Model | Day 13: efficient inference |
| 08 Capstone: Develop Your Model for Real-World Impact | Your shared-task capstone |

- Next: questions from the labs of courses 01 to 05 and 07, each followed by the answers

Notes: Course list and lab content from github.com/google-deepmind/ai-foundations (checked 23 November 2026). Course 06 has no labs in that repository yet, so it gets no questions. Ask who finished which course. The badge is not course evidence; this course assesses its own work.

---
title: 01 Build Your Own Small Language Model
subtitle: Check yourself. Write your answers, then compare with a neighbour.

### What the labs covered
- Sampling the next word for "Jide was hungry so she went looking for"
- n-gram models on the Africa Galore dataset, compared with Gemma-1B
- Token IDs, padding, and training a small language model of about 3.5 million parameters

### Questions
- Why does a language model not always give the same next word for the same prompt?
- Why do trigram models fail to continue more prompts than bigram models?
- A trigram model sees how many earlier tokens?
- When you prepare training data, how do you get the target from the input?

Notes: Answers are on the next slide. Give three minutes, then take answers from the room.

---
title: 01 Build Your Own Small Language Model: answers

- **Sampling.** The model gives every candidate word a probability, then picks one at random by those probabilities. A likely word wins most often, not every time. Change "hungry" to "thirsty" and the probabilities change too.
- **Sparsity.** Five words make 25 possible bigrams but 125 trigrams. Most trigrams never occur in the data. Their count is zero, so the model has nothing to sample.
- **Two.** A trigram model sees n − 1 = 2 tokens and nothing earlier. A Transformer sees the whole context window.
- **Shift by one.** The target is the input moved one token to the left. At each position the model learns to predict the next token. Short paragraphs are padded with `<PAD>`.

Notes: Lab 1.1 used the Jide prompt; lab 1.2 gives the 25 against 125 example with "I love to eat jollof"; lab 1.5 builds the shifted targets. Day 1 picks up all four ideas.

---
title: 02 Represent Your Language Data
subtitle: Check yourself

### What the labs covered
- Cleaning web text: HTML tags, Unicode and emoji
- Zipf's law; character, word and subword tokens; Gemma's tokenizer
- Writing a byte-pair encoding (BPE) tokenizer
- Embeddings, cosine similarity and t-SNE plots

### Questions
- Characters or words: which gives longer sequences? Which gives a bigger vocabulary?
- What does BPE do in each step?
- What are `<BOS>`, `<EOS>`, `<PAD>` and `<UNK>` for?
- Two embeddings have cosine similarity +1, 0 or −1. What does each tell you?

Notes: Answers are on the next slide.

---
title: 02 Represent Your Language Data: answers

- **Characters** give long sequences from a small vocabulary. **Words** give short sequences from a huge vocabulary, and any new word is unknown. Subwords sit between the two.
- **BPE** counts every pair of neighbouring symbols, merges the most frequent pair into one new symbol, and repeats a fixed number of times. Words start as characters ending in `</w>`.
- `<BOS>` and `<EOS>` mark where a text starts and ends. `<EOS>` also tells the model to stop generating. `<PAD>` fills short sequences so a batch has one length. `<UNK>` stands for a character the vocabulary lacks.
- **+1:** same direction, similar meaning, like "king" and "queen". **0:** unrelated. **−1:** opposite. Cosine ignores vector length and keeps only the angle.

Notes: Labs 2.2 (sequence length against vocabulary size), 2.4 (BPE with </w>), 2.3 (special tokens) and 2.5 (cosine similarity on Gemma's 1,152-dimensional embeddings).

---
title: 03 Design and Train Neural Networks
subtitle: Check yourself

### What the labs covered
- Three models trained for 10, 400 and 1,000 epochs: signal against noise
- One neuron, then hidden layers with ReLU, separating classes such as "food" and "bank"
- Gradient descent in JAX; training with Keras and Adam
- Dropout, weight decay and early stopping

### Questions
- The 10-epoch model writes "the the the". The 1,000-epoch model copies a spelling mistake. What went wrong in each?
- Without an activation function, why can extra layers not separate the two "bank" clusters?
- Write the gradient descent update for a weight w
- Name three ways to reduce overfitting

Notes: Answers are on the next slide.

---
title: 03 Design and Train Neural Networks: answers

- **10 epochs: underfitting.** The model has not learned the patterns yet. **1,000 epochs: overfitting.** It memorised the training text, noise and all. The 400-epoch model wrote "of East African cultures" for both prompts.
- **Linear layers stack into one linear layer.** Without a non-linear function like ReLU, the boundaries stay straight lines.
- **w ← w − learning rate × gradient.** The gradient points uphill on the loss, so the update steps downhill. Repeat once per epoch.
- **Early stopping, dropout, weight decay.** Watch training and test loss together, and log every run.

Notes: Lab 3.1 (signal and noise), lab 3.3 (the two "bank" clusters), lab 3.7 (gradient descent), lab 3.6 (the three remedies and the experiment log).

---
title: 04 Discover the Transformer Architecture
subtitle: Check yourself

### What the labs covered
- Plotting Gemma-1B's attention weights
- Writing attention from queries, keys and values, then masked multi-head attention
- Why attention needs positional embeddings
- Counting the trainable parameters in each part of a Transformer

### Questions
- What does a large attention weight between two tokens tell you?
- What does the attention mask stop, and what shape is it?
- You reorder the words of a prompt. With no positional information, what happens to the output for the last token?
- Name two settings that raise a Transformer's parameter count

Notes: Answers are on the next slide.

---
title: 04 Discover the Transformer Architecture: answers

- **Influence.** The model leans on that token when it builds the embedding it predicts from. So that token matters for the next word. The pattern changes from layer to layer.
- **No peeking ahead.** The mask lets each token attend only to itself and earlier tokens. It is a lower-triangular matrix of ones (`jnp.tri`).
- **Nothing changes.** Attention alone ignores order, so a shuffled prompt gives the same output. Positional embeddings put the order back.
- **Vocabulary size** (the embedding and output layers grow with it), **embedding size**, and **the number of Transformer blocks.**

Notes: Labs 4.1 (attention plots), 4.2 (logits = QKᵀ/√d_k), 4.3 (mask with jnp.tri, multi-head), 4.4 (order invariance), 4.5 (parameter counts). Day 2 derives all of this.

---
title: 05 Finetune Your Model
subtitle: Check yourself

### What the labs covered
- Asking a base model questions
- Formatting Africa Galore question-answer pairs with `<start_of_turn>` and `<end_of_turn>`
- Full fine-tuning of the small model; Gemma-1B runs out of memory
- Writing LoRA, then fine-tuning Gemma-1B with it

### Questions
- A base model trained only on next-token prediction gets a question. What usually happens?
- Why wrap each turn in `<start_of_turn>` and `<end_of_turn>`?
- Why use a smaller learning rate for fine-tuning than for pretraining?
- A dense layer is 1,000 × 1,000. How many weights does LoRA train at rank 8?

Notes: Answers are on the next slide.

---
title: 05 Finetune Your Model: answers

- **It keeps writing.** A base model completes statements well but does not reliably answer questions. Fine-tuning on question-answer pairs teaches it to answer.
- **The markers show who speaks.** The model learns where a question ends and its answer begins, and when to stop.
- **To keep what pretraining taught.** A large rate overwrites it: catastrophic forgetting. The labs used about 1e-4 for pretraining and 1e-5 to 1e-6 for fine-tuning.
- **16,000 instead of 1,000,000.** LoRA trains B (1,000 × 8) and A (8 × 1,000), 1.6% of the weights. The original weights stay frozen; the update is ΔW = BA.

Notes: Labs 5.1 (base model), 5.2 (turn markers, flashcard format), 5.3 (learning rate and catastrophic forgetting), 5.4 (out of memory), 5.5 and 5.6 (LoRA). Day 4 builds on this.

---
title: 07 Accelerate Your Model
subtitle: Check yourself

### What the labs covered
- Gemma-1B against Gemma-4B: quality against speed
- Estimating training cost in FLOPs
- Out-of-memory errors and what fills GPU memory
- bfloat16 and gradient accumulation

### Questions
- About how many FLOPs does one pass over 10 billion tokens take for a 1-billion-parameter model?
- Name the five things that fill GPU memory during training
- Why does bfloat16 let Gemma-4B fit on a free Colab T4 GPU?
- Your GPU fits a batch of 4, and you want 32. What do you do?

Notes: Answers are on the next slide.

---
title: 07 Accelerate Your Model: answers

- **6 × 10¹⁹.** FLOPs ≈ 6 × parameters × tokens. The forward pass costs about 2 per parameter per token; the backward pass about 4.
- **Parameters, input data, gradients, optimizer states, activations.**
- **Half the bytes.** bfloat16 stores each number in 16 bits instead of 32, so parameters, gradients and activations take half the memory.
- **Gradient accumulation.** Run 8 batches of 4, add up their gradients, then update once. You get the effect of a batch of 32 with the memory of a batch of 4.

Notes: Labs 7.1 (model sizes), 7.2 (6PN), 7.3 (RESOURCE_EXHAUSTED), 7.4 (memory breakdown), 7.5 (bfloat16), 7.6 (gradient accumulation). Day 13 returns to all of this.

---
type: section
title: What NLP is
subtitle: From last year's introduction

---
title: Natural language processing
layout: split

- Getting computers to understand, interpret and produce human language, in text and in speech
- It draws on linguistics, machine learning and computer science
- **Understanding (NLU):** pull meaning out of language. Sentiment, named entities, answering a question.
- **Generation (NLG):** produce language. Translation, summaries, replies.
- Large language models are one part of NLP, built with deep learning

![](figures/00_ai_ml_nlp.png)

Notes: Many tasks need both: a chatbot understands the question and generates the answer. Ask the class which of the five shared tasks is understanding and which is generation. Task 12 and AfriGuard classify; Task 6 generates a short answer; Task 7 generates in a target language.

---
title: NLP and computational linguistics
subtitle: Same methods, different questions

- **Computational linguistics** uses computers to study how language works. How do children learn grammar? What do all languages share?
- **NLP** builds systems that do a job with language. Translate this, answer that, flag this message.
- The main venue of both is the Association for Computational Linguistics (ACL). Most people use the two names for the same field.
- This course is on the NLP side, and it needs the linguistics: your languages break assumptions built on English

Notes: From last year's slides 20 and 21.

---
title: Language has layers
layout: split

- **Phonetics and phonology:** speech sounds and how a language uses them
- **Morphology:** how words are built from parts
- **Syntax:** how words combine into phrases and sentences
- **Semantics:** literal meaning
- **Pragmatics:** meaning in context, and what the speaker intends
- A system can fail at any layer. Speech recognition fails low; a chatbot that misreads a request fails high.

![](figures/00_language_layers.png)

Notes: Day 9 (speech) works at the bottom layers. Days 1 and 6 meet morphology. Most of the course works at semantics and pragmatics.

---
title: Words are built from parts
subtitle: Morphology

### Inflection: same word, new grammar
- walk → walked (tense); cat → cats (number)

### Derivation: a new word
- happy → unhappy; teach → teacher; kind → kindness

### Why NLP cares
- Every inflected form is a new vocabulary item. Hausa, Swahili and Amharic make many forms per root, so counts thin out.
- A prefix can flip the meaning: "un-" turns a positive word negative for a sentiment model

Notes: The next slide shows the same thing in Hausa.

---
title: One root, many word forms
subtitle: Hausa "go", in the future tense

| English | Hausa |
|---|---|
| I will go | zan tafi |
| we will go | za mu tafi |
| you (m.) will go | za ka tafi |
| you (f.) will go | za ki tafi |
| he will go | zai tafi |
| she will go | za ta tafi |

- English changes only the pronoun. Hausa changes the word before the verb with person, number and gender.
- More word forms mean sparser counts, a larger vocabulary and more tokens per sentence
- Day 1 measures that cost in tokens

Notes: Ask a Swahili speaker for the same table: nitaenda, tutaenda, utaenda, ataenda. There, one word carries the person and the tense.

---
title: Stemming and lemmatization
subtitle: Two ways to bring word forms together

| Word | Stem (chop the ending) | Lemma (dictionary form) |
|---|---|---|
| cats | cat | cat |
| running | run | run |
| were | were | be |
| happily | happi | happy |
| injured | injur | injure |

- **Stemming** cuts suffixes by rule. It is fast, and it makes non-words like "happi".
- **Lemmatization** uses a dictionary and the grammar. It is slower and more accurate.
- Subword tokenizers (day 1) replaced both in most modern systems. They still matter when data is small.

Notes: Stems as on last year's slide. Real stemmers differ: the Porter stemmer turns "happily" into "happili". For Hausa or Swahili, check whether a stemmer or lemmatizer exists at all before you plan on one.

---
title: Classic NLP: tag, then group
subtitle: "The quick brown fox jumps over the lazy dog."

### Part-of-speech tagging: the word class of each word
- The/DT quick/JJ brown/JJ fox/NN jumps/VBZ over/IN the/DT lazy/JJ dog/NN

### Chunking: group the tags into phrases
- [NP The quick brown fox] [VP jumps] [PP over] [NP the lazy dog]

- Older systems ran these steps in a pipeline: tag, chunk, parse, then find meaning
- Large models pick up much of this structure without being told it

Notes: DT determiner, JJ adjective, NN noun, VBZ verb (third person singular present), IN preposition. Tags are from the Penn Treebank set.

---
type: section
title: Why NLP is hard

---
title: The same words, more than one meaning
subtitle: Ambiguity runs through every layer of language

### Words
- "The bank is closed today." A money bank or a river bank?

### Structure
- "I saw a girl with the telescope." Who holds the telescope?
- I ate rice with a **spoon** (a tool), with **stew** (food), with **Musa** (a person)

### Meaning
- "The chicken is ready to eat." Is the chicken eating, or being eaten?

### Intention
- "Can you pass the salt?" This is a request, not a question about ability.

Notes: Ask students for one ambiguous sentence in their own language. Hausa, Yoruba and Swahili all give good ones. Large models resolve many of these from context, and still fail on some.

---
title: One comma changes the meaning
layout: split

- "Let's eat Grandma!" against "Let's eat, Grandma!"
- "A woman, without her man, is nothing." against "A woman: without her, man is nothing."
- Same words, opposite meanings
- Speech has no commas. A speech model hears only the pauses.
- Tokenizers keep punctuation, and text cleaning that strips it loses meaning

![](figures/00_eat_grandma.png)

Notes: Connect to lab 2.1 of the DeepMind path, where students removed HTML and emoji: every cleaning step decides what the model can learn.

---
type: section
title: Languages and data

---
title: Africa has many languages and little web text
layout: split

- There are 7,102 living languages. 2,138 of them, about 30%, are spoken in Africa.
- Common Crawl, a web archive that many models train on, is 45.8% English
- All languages outside the largest few share 0.05% of it. African languages are in that 0.05%.
- A model learns little about a language it rarely sees

![](figures/00_languages_by_region.png)
![](figures/00_common_crawl.png)

Notes: Counts of languages from Ethnologue; Common Crawl shares from github.com/dw-data/ai-languages, as on last year's slide. Check both before quoting them; the shares change with each crawl.

---
title: Most languages have little data
subtitle: Joshi et al. (2020) placed languages by labelled and unlabelled data
layout: split

- **5 Winners:** plenty of both, such as English
- **4 Underdogs:** much unlabelled text, fewer labels
- **3 Rising stars:** a web presence, few labels
- **2 Hopefuls:** small labelled sets
- **1 Scraping-bys:** some text, almost no labels
- **0 Left-behinds:** almost no text. Most of the world's languages sit here.
- Which class are Hausa, Yoruba and Swahili in today?

![](figures/00_joshi_classes.png)

Notes: Joshi, Santy, Budhiraja, Bali and Choudhury, 2020. The State and Fate of Linguistic Diversity and Inclusion in the NLP World. ACL. The figure is from the paper: each bubble is a class; axes are unlabelled and labelled data on log scales.

---
title: Where the data comes from
layout: split

- A **corpus** is a collection of text, or speech, gathered for training or testing models
- **Curated:** linguists and annotators collect and label it
- **Open web:** Wikipedia, news, blogs and forums, free to collect
- **With permission:** messaging apps or social media, with consent. Rarer, and often better.
- In Africa, communities build it: Lanfrica catalogues African language resources; the Lacuna Fund pays for new datasets
- Day 6: you build and check a small dataset yourself

![](figures/00_africa_data.png)

Notes: Find a resource for your task language on lanfrica.com before day 6.

---
type: section
title: Resources and the shared task

---
title: Where to find the course and the books
layout: split

### Course page
- `github.com/shmuhammadd/aims-nlp-course`: slides, notebooks, quizzes, assignments

### Books
- Jurafsky and Martin, Speech and Language Processing, 3rd edition draft, free at `web.stanford.edu/~jurafsky/slp3`
- Tunstall, von Werra and Wolf, Natural Language Processing with Transformers
- Raschka, Build a Large Language Model (From Scratch), code at `github.com/rasbt/LLMs-from-scratch`

![](figures/00_books.png)

Notes: Jurafsky and Martin is the main reference for Week 1. The other two suit students who learn by writing code.

---
title: Where NLP research gets published
subtitle: You will read papers from these every week, and your team will write one

- **ACL Anthology** (`aclanthology.org`): every paper from ACL, EMNLP, NAACL, COLING and their workshops, free
- **arXiv** (`arxiv.org`, cs.CL): preprints, often months before the conference
- Journals: TACL, Computational Linguistics
- Machine learning venues that publish NLP: NeurIPS, ICML, ICLR
- SemEval and AfricaNLP papers appear in the ACL Anthology

Notes: Show the Anthology search page live if there is time. Remind students that an arXiv paper has not always passed peer review.

---
title: What is a shared task?
subtitle: Many teams, one problem, one hidden test set

- The organisers define a task, release training and development data, and fix the metric
- Teams build systems and tune them on the development data
- In the evaluation window, the organisers release test inputs without labels. Teams submit predictions.
- The organisers score every submission and publish a ranking
- Each team writes a system description paper. It appears in the ACL Anthology.
- SemEval began in 2007 and has run every year since 2012. AfricaNLP runs its own.
- Your capstone: enter one task, submit, and write that paper

Notes: Same rules for everyone, same test set, and no test labels until the window closes. That is what makes the ranking fair. Previous examples from our group: AfriSenti (SemEval-2023 Task 12) and BRIGHTER (SemEval-2025 Task 11). Day 1 introduces the five tasks you can choose from.

---
title: Acknowledgements
subtitle: This course borrows from these courses, with thanks

- Graham Neubig, Advanced NLP, CMU
- Mohit Iyyer, Advanced NLP, UMass Amherst
- Chris Manning, NLP with Deep Learning (CS224N), Stanford
- Danqi Chen, Understanding Large Language Models, Princeton
- Greg Durrett, Natural Language Processing, UT Austin
- Large Language Models (CS324), Stanford
- Lara Martin, Natural Language Processing, UMBC
- Computational Ethics in NLP, CMU
- Self-supervised Models (CS 601.471/671), Johns Hopkins
- Large Language Models (CS6101), WING, NUS
- Google DeepMind, AI Research Foundations

Notes: Links are on last year's slide 15 and in the course README.

---
type: closing
title: Questions?
footer: Next: Day 1, Language models, tokens and baselines
