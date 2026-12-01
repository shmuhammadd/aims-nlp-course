type: title
title: Post-training I: from language model to assistant
subtitle: Day 4 · Week 1
footer: Shamsuddeen Hassan Muhammad and Idris Abdulmumin | AIMS 2026

---
type: big
title: A base model reads "What is the capital of Nigeria?" and writes three more questions. Is it broken?

Notes: Take answers for a minute. It is not broken. It continues text, and a list of questions is a likely continuation of a question. Today is about the two ways to get an answer out of it instead: show it the pattern in the prompt, or train it on instruction-answer pairs.

---
title: Where today sits
subtitle: Day 3 gave us a pretrained model. Today it learns to follow a request.

| Day | What changes | What you get |
|---|---|---|
| 2–3 | Weights, on raw text | A model that continues text |
| **4** | **The prompt, then weights on instruction pairs** | **A model that follows a request** |
| 5 | A few weights, cheaply: adapters, LoRA, QLoRA | The same, on one GPU |
| 6 | Weights, on preferences and rewards | A model that prefers the better answer and refuses the harmful one |

- Today has no new architecture. The model, the loss and the decoder are the ones from days 2 and 3.
- Day 5 is the baseline deadline. Today's prompt baseline is the cheapest row of that note.

Notes: Draw the pipeline on the board: pretraining, then instruction tuning, then preference training. Leave it there for days 4 to 6.

---
type: section
title: Part 1: From language models to assistants
subtitle: The model learned one thing. Users want another.

---
title: The training objective is not the user's objective
layout: split

![](figures/04_objective_gap.png)

- Pretraining rewards one thing: predict the next token of web text
- A user wants something else: follow my request, helpfully and safely
- Nothing in the pretraining loss mentions instructions, truth or safety
- Most web text is not in instruction-answer form, so the model has rarely seen a request followed by its answer

### Two ways to close the gap
- Show the pattern inside the prompt. No weights change. (Part 2)
- Train on instruction-answer pairs. Weights change. (Part 3)

Notes: From the instructor's deck, slide 23. The second way is instruction tuning, also called supervised fine-tuning (SFT).

---
title: What a base model does with a question
subtitle: Schematic. The continuation is likely text, not an answer.
layout: split

![](figures/04_base_vs_assistant.png)

- Quiz pages and FAQ lists put questions after questions, so that is a likely continuation
- The model is doing its job. Its job is not answering.
- An instruction-tuned model given the same input answers: Abuja

Notes: The instructor's deck shows the same behaviour with Llama-3-8B-base. This slide is a schematic, not a logged output. Run a base and an instruct checkpoint of the same model on this prompt in office hours if the class wants to see it.

---
title: An ability is "emergent" when scale switches it on
layout: split

![](figures/04_emergence.png)

"An ability is emergent if it is not present in smaller models but is present in larger models, and the increase in performance is more sudden than predicted by extrapolating from smaller models." (Wei et al., 2022)

- Nobody programmed the ability. It appears as models, data or training time grow.
- The claim has two parts: absent when small, and a jump rather than a slope

Notes: Quote from the instructor's deck, slide 3. Ask the class which part of the definition is easier to test. The second part needs several model sizes on the same task. The figure is an illustrative curve, not data: the dashed line is what the small models predict.

---
title: Four abilities said to emerge with scale
subtitle: From the instructor's deck, slide 4

| Ability | What the model does | Reported in |
|---|---|---|
| Zero-shot and few-shot | Does a task from an instruction, or from a few examples | GPT-3 (Brown et al., 2020); PaLM (Chowdhery et al., 2022) |
| In-context learning | Infers the task from examples, with no gradient update | Large Transformers only |
| Chain of thought | Writes intermediate steps before the answer | PaLM 62B and above |
| Tool use | Calls a calculator or search engine from textual cues | Schick et al., 2023 |

- All four come from the same next-token objective. None was a training target.

Notes: The 62B threshold is from the instructor's deck. Treat it as the size at which the effect was reported, not a law.

---
title: Zero-shot: GPT-2 answers without question-answering training
subtitle: Radford et al., 2019

```
Q: Who wrote the novel 'Pride and Prejudice'?
A:
```

- GPT-2 continued with: Jane Austen
- It was never trained on a question-answering dataset
- The Q:/A: pattern appears in web text, and so does the fact
- On TriviaQA, Natural Questions and WebQuestions it beat random baselines with no task training

Notes: From the instructor's deck, slide 6. The fact and the format both come from pretraining. Ask: what would the model write after "A:" if the fact were rare on the web?

---
title: Zero-shot works when the task already looks like web text

- "Q: ... A:" looks like a quiz page. "TL;DR:" looks like the end of a forum post.
- The prompt chooses which part of the web the model imitates
- A task with no web-text pattern gets little from a zero-shot prompt
- A language with little web text gets less of everything: fewer patterns, fewer facts

Notes: Radford et al. used "TL;DR:" to prompt summaries. Link to day 3: the share of a language in the pretraining data decides how much the model saw.

---
title: Zero-shot, one-shot, few-shot
subtitle: Brown et al., 2020, defined the three settings with GPT-3 (175 billion weights)

| Setting | What the prompt holds | Weights updated? |
|---|---|---|
| Zero-shot | An instruction and the input | No |
| One-shot | An instruction, one solved example and the input | No |
| Few-shot | An instruction, k solved examples and the input | No |
| Fine-tuning | The input only; the task was learned in training | Yes |

- Brown et al. called the first three **in-context learning**: the task is learned inside the context window
- k was usually 10 to 100, as many as fit in the window

Notes: The GPT-3 size is in the day-3 table. The "10 to 100" range is from section 2 of the paper. Say clearly: in-context learning changes no weight. Close the prompt and the model has learned nothing.

---
title: Worked example: one Swahili prompt in three settings
subtitle: Sentiment, positive or negative
layout: stack

- The instruction and the input stay the same. Each setting adds solved examples above the input.
- One-shot adds one solved example. Few-shot adds k; here k = 2, one of each label.

![](figures/04_shots.png)

Notes: Native speaker to check the three Swahili sentences before class: "Chakula kilikuwa kitamu." (The food was tasty.), "Huduma ilikuwa mbaya." (The service was bad.), "Simu hii ni nzuri sana." (This phone is very good.). Ask the class what the model should write after the last "Sentiment:".

---
title: Few-shot learning grows with model size
subtitle: The pattern Brown et al. report, in words
layout: split

![](figures/04_fewshot_scale.png)

- Small models gain little from the examples in the prompt
- Large models gain a lot, and the gap widens with each added example
- So the same prompt can work on a large model and fail on a small one
- A prompt you tuned on one model is not a finding about another

Notes: The figure in Brown et al. plots accuracy against the number of examples for three model sizes. Show it from the paper if you have it. The figure here is illustrative: it has the shape of their result, not their numbers. The point for the capstone: AfriGuard caps models at 5B weights, so few-shot results from 70B models do not transfer.

---
title: "Emergent" can be a property of the metric
layout: split

![](figures/04_metric_emergence.png)

- A jump appears when the score is all-or-nothing: exact match, or a whole answer right
- Partial progress is invisible until the last piece falls into place
- Score the same outputs with a smooth measure, such as per-token log-probability, and the curve often rises steadily
- Schaeffer et al. (2023) made this argument against some reported jumps

### What to take from it
- Before you call a result sudden, say which metric made it sudden

Notes: This is the honest caveat to the Wei et al. definition. The figure is illustrative: one smooth per-token accuracy p, and exact match on a 10-token answer, which is p to the power 10. Same outputs, two curves. The capstone metrics are all-or-nothing per item (macro-F1, micro-F1), so the same caution applies to "our method suddenly works".

---
type: big
title: Check: your 1B model fails at a task with five examples in the prompt. A 70B model succeeds. What have you learned about your prompt?

Notes: Very little. The prompt may be fine; the small model may not use in-context examples well. Learn about the prompt by changing the prompt on the same model, and report the model with every prompt result.

---
type: section
title: Part 2: Prompting
subtitle: No weights change. The input does the work.

---
title: Zero-shot gives the task, few-shot adds examples
subtitle: Task 12, subtask 1

```
Choose the emotion the caption expresses.
Answer with one word from: amusement, awe, contentment,
excitement, anger, disgust, fear, sadness.

Caption: <demonstration caption 1>
Emotion: awe

Caption: <demonstration caption 2>
Emotion: sadness

Caption: <the caption to label>
Emotion:
```

- Remove the two demonstrations and the prompt is zero-shot

Notes: The eight labels are the Task 12 subtask 1 label set from the task card.

---
title: A prompt fixes more than its words
layout: split

![](figures/04_prompt_parts.png)

- The language of the instruction: English, or the caption's language
- The label words, and whether they are listed
- The separator between demonstrations
- How many demonstrations, which ones, and in what order
- Where the answer is expected to start

### Each of these moves the score
- Change one at a time, on development data, and write down what you changed

Notes: Ask for one more hidden choice. Common answers: the chat template, whether the label list is in the instruction or only implied by the examples.

---
title: The same four demonstrations, 24 orders
subtitle: Lab toy: a similarity vote in which later demonstrations weigh more
layout: stack

![](figures/04_order.png)

- With equal weights every order scores 0.733. With recency weights the range is 0.497 to 0.713.

Notes: Toy numbers from notebook section 1, seed 42, 2,000 test queries. The toy has one property of a real model built in by hand: a lean towards the labels at the end of the prompt. Ask the class to predict the pink curve before showing it.

---
title: Why order and choice move the score

- **Recency:** the model leans towards the labels nearest the end of the prompt (Zhao et al., 2021)
- **Majority label:** three "awe" demonstrations out of four pull answers towards "awe" (Zhao et al., 2021)
- **Order:** the same demonstrations reordered can fall from near the best score to near chance (Lu et al., 2021)
- In the lab, the worst order ends with both +1 demonstrations and answers +1 for nearly every query

### What to do
- Balance the labels and alternate them
- Try several orders and report the spread
- Fix the demonstrations before you look at test data

Notes: Lu et al. tested GPT-2 and GPT-3 sizes and found the effect at every size. Zhao et al. also name a third bias, towards tokens that are common in pretraining text.

---
title: Worked example: choose the order on development data
subtitle: Lab section 2: 24 orders, 40 development queries, 2,000 test queries

| Step | Accuracy |
|---|---|
| Best of 24 orders, on development | 0.775 |
| That same order, on test | 0.708 |
| Mean over all 24 orders, on test | 0.584 |
| Worst order, on test | 0.497 |

- The development score is the best of 24 noisy numbers, so it flatters the prompt
- The chosen order still beats the average order on test by 12 points

Notes: The chosen order is (0, 2, 3, 1), labels +1, −1, −1, +1. With 40 queries one query is 2.5 points, so 0.775 against 0.708 is about the size of the noise.

---
title: The prompt is a hyperparameter
subtitle: Choose it on development data, as you would a learning rate
layout: split

![](figures/04_dev_test.png)

- Tune the wording, the demonstrations and their order on your own development split
- Report the test score once, and say how many prompts you tried
- Save the full prompt text, the demonstrations and their order beside every result
- Task 12 and Task 9 limit test submissions. Task 7 gives two test submissions per track.

Notes: The figure is lab section 2: each dot is one of the 24 orders, and the pink dot is the order chosen on development. Most dots sit below the dotted diagonal: the development score flatters the test score. A prompt chosen by looking at test scores has been tuned on test data. It is the same leak as choosing a learning rate on test.

---
title: Report the spread, not one lucky order
subtitle: Lab section 3: six orders of the same prompt
layout: split

| Statistic | Test accuracy |
|---|---|
| Lowest of six | 0.497 |
| Highest of six | 0.625 |
| Mean of six | 0.546 |

![](figures/04_spread.png)

- One prompt, six orders: a 13-point range
- A single number from one order hides that range
- Your turn B writes `order_spread`, which returns these three numbers

Notes: The six orders are every fourth of the 24 permutations, so they are a fixed sample, not chosen by score. The exercise sheet asks for the same table on your task with the official scorer.

---
title: Ask for output a program can read
layout: split

![](figures/04_parse.png)

- A classifier returns one of 8 labels. A language model returns text.
- Say what to return: one word from a closed list, or JSON with named fields
- Map the reply to a label with a rule you wrote before the run

Notes: Some libraries can restrict decoding to the label tokens. Day 3 covered the decoding step this changes.

---
title: Worked example: score invalid replies as wrong
subtitle: 100 development items: 70 correct, 20 wrong, 10 replies that fit no label

| How you count | Accuracy |
|---|---|
| Invalid replies scored as wrong | 70 / 100 = 0.70 |
| Invalid replies dropped | 70 / 90 = 0.78 |

- Dropping them raises the score by 8 points and improves nothing
- Report the invalid rate, 10%, beside the task metric
- A drop in the invalid rate is a real improvement. Say it separately.

Notes: Ask what happens to macro-F1 if all ten invalid replies were on the rarest class. That class's recall falls, and macro-F1 weights it equally.

---
title: Some tasks do not fit a one-line answer
subtitle: Instructor's deck, slide 14: limits of prompting for harder tasks

- "Roger has 5 tennis balls. He buys 2 cans of 3. How many does he have?"
- A direct prompt asks for the answer as the very next tokens
- The model gets one forward pass per output token: no room to work
- Multi-step arithmetic and reasoning fail more often than single-fact lookup

Notes: The tennis-ball question is the running example of Wei et al. (2022), chain-of-thought paper. Ask the class how they would solve it on paper: in steps.

---
title: Chain of thought: write the steps, then the answer
subtitle: Wei et al., 2022
layout: split

![](figures/04_cot_steps.png)

- The prompt asks, by example or by instruction, for intermediate reasoning steps
- The model "thinks aloud" in natural language and ends with the answer
- Each step is generated text that the next step can read
- The task becomes a sequence of easier sub-problems

Notes: Definition from the instructor's deck, slide 15. The key mechanism: generated tokens become context. More tokens means more computation before the answer.

---
title: Worked example: three cars, four wheels each
subtitle: From the instructor's deck, slide 15
layout: stack

- Question: "If there are 3 cars and each car has 4 wheels, how many wheels are there in total?"
- In a few-shot prompt, the demonstrations show the steps; the model copies the habit

![](figures/04_cot_cars.png)

Notes: Both answers are right here. The difference shows on problems with more steps, where the direct answer is a guess.

---
title: Chain of thought helps large models, not small ones
subtitle: Emergent with scale, as Wei et al. (2022) report

- Below a size, the steps are fluent but wrong, and accuracy does not rise
- The instructor's deck gives the reported threshold: PaLM 62B and above
- The gain is largest on multi-step arithmetic and commonsense questions
- On a one-step lookup, steps add cost and little accuracy

Notes: Link to the Check slide in Part 1. For AfriGuard's 5B cap, test whether chain of thought helps your model before you pay for it.

---
title: Zero-shot chain of thought
subtitle: Kojima et al., 2022
layout: split

![](figures/04_zero_cot.png)

- No demonstrations. One added sentence asks for the steps.
- A second prompt then extracts the final answer from the steps
- Cheap to try. Check it on your development set before you keep it.

Notes: The example is the instructor's improved prompt from slide 20: "Q: If one cat has 4 legs, how many legs do 3 cats have? A: Let's think step by step." The figure shortens the question. Kojima et al. used "Therefore, the answer (arabic numerals) is" as the second prompt for arithmetic.

---
title: Chain of thought changes what you must parse

- The output is now several sentences, and the answer is at the end
- Write the extraction rule before the run: "the answer is X", the last number, or a JSON field
- Count replies where no answer can be found, and score them as wrong
- Longer outputs cost more tokens per item, and in Hausa or Swahili each word already costs more tokens (Petrov et al., 2023)

Notes: Same discipline as the invalid-reply slide. Temperature and decoding settings from day 3 matter more with long outputs.

---
title: Prompt engineering: the wording matters
subtitle: Instructor's deck, slide 20

| Task | Naive prompt | Better prompt |
|---|---|---|
| QA | "Paris?" | "What is the capital city of France?" |
| Translation | "Translate: dog → perro" | "Translate the English word 'dog' into Spanish." |
| Reasoning | "How many legs do 3 cats have?" | "If one cat has 4 legs, how many legs do 3 cats have? Let's think step by step." |

- Rephrasing and adding demonstrations can reduce made-up answers (Jiang et al., 2020; Reynolds and McDonell, 2021)

Notes: Ask the class to name what each improved prompt adds: a full question, the source and target language, the intermediate step.

---
title: Prompt engineering is search over a large, noisy space

- Every word choice, order and format is a setting
- Small development sets make the best prompt look better than it is
- A prompt that wins on one model can lose on another
- So treat it like any hyperparameter search: few candidates, fixed development set, one test

Notes: The instructor's deck called prompt engineering a "new dark art". The fix is the same discipline as for any other tuning.

---
title: Three limits of in-context learning
subtitle: Instructor's deck, slides 21–22

| Limit | What it means for your task |
|---|---|
| Context window | Demonstrations and the input must fit. Long Task 9 paragraphs leave room for few examples. |
| Variance | Order, phrasing, format and the number of examples all move the score |
| No learning | Nothing persists. Operations that need gradient training stay out of reach. |

- Every query pays for every demonstration again
- k demonstrations of m tokens each add k × m tokens to every query

Notes: Ask a Task 9 team to estimate how many paragraphs fit in their model's window with the instruction and the 14 frame definitions.

---
type: big
title: Check: a prompt scores 0.66 with one order and 0.58 with another, on the same 200 items. Which number goes in your paper?

Notes: Neither alone. Report how the order was chosen (on development data), the test score of that order, and the spread over orders. If the order was chosen on these 200 items, they are no longer a fair test.

---
type: section
title: Part 3: Instruction tuning
subtitle: Train on instruction-answer pairs

---
title: Instruction tuning closes the gap with training
subtitle: Also called supervised fine-tuning (SFT)
layout: split

![](figures/04_instruction_tuning.png)

- Continue training the pretrained model on (instruction, output) pairs
- The instruction says what the user wants. The output is the answer we want.
- The loss is the same next-token loss. Only the data changed.
- Afterwards the model follows instructions with no demonstrations in the prompt

Notes: Definition from the instructor's deck, slides 23–24.

---
title: One model per task, or one model for many tasks
subtitle: Instructor's deck, slide 26

| | Basic fine-tuning | Instruction tuning |
|---|---|---|
| Goal | Good at one task | Good at many tasks |
| Training data | Inputs and labels for that task | Many tasks, each phrased as an instruction |
| At test time | The same task | New tasks described in words |

- Even a generalist needs a list of tasks you want it to be good at

Notes: Day 7 fine-tunes an encoder for one task. That is the left column.

---
title: Tuning on many instructions helps on unseen tasks
subtitle: FLAN, Wei et al., 2021
layout: split

![](figures/04_flan_heldout.png)

- Take many NLP datasets and rewrite each as instructions, with several templates per task
- Fine-tune one model on all of them
- Test on task types held out of training
- The tuned model beat the untuned model zero-shot on most held-out tasks

Notes: The figure follows figure 1 of the paper, which holds out natural language inference (NLI); the paper holds out each task cluster in turn. The held-out design is the point: it measures following new instructions, not memorising old ones. The FLAN Collection (Longpre et al., 2023) is the larger later version, in the instructor's deck.

---
title: What one instruction example holds
subtitle: Instructor's deck, slide 33
layout: split

| Part | Example | Required? |
|---|---|---|
| Instruction | Translate this greeting into Hausa | Yes |
| Input | good morning | No |
| Output | Ina kwana | Yes |

- The input carries context the instruction refers to. Many examples have none.
- A chat template turns these parts into one token sequence (next part)
- Stored on disk, one example is one JSON record

![](figures/04_record_json.png)

Notes: Native speaker to check: Ina kwana is the Hausa morning greeting; the same example is in the label-mask figure.

---
title: Three ways to build instruction data

| Source | How | Example |
|---|---|---|
| Written by people | Experts or annotators write instructions and answers | Natural Instructions: 1,616 tasks with expert-written instructions |
| Templated from datasets | Turn labelled NLP datasets into instructions with templates | FLAN |
| Generated by a model | A strong model writes instructions and answers from a few seeds | Self-Instruct, Alpaca |

- People: high quality, slow, costly
- Templates: cheap and large, but every example sounds the same
- Model-generated: cheap and varied, but it copies the generating model's errors

Notes: The 1,616 figure is from the instructor's deck, slide 38.

---
title: Instruction datasets you will meet
subtitle: Instructor's deck, slides 34–42

| Dataset or model | What it is |
|---|---|
| FLAN Collection | Many NLP datasets as instructions (Longpre et al., 2023) |
| Natural Instructions | 1,616 tasks with expert-written instructions |
| Self-Instruct | A model writes new instructions from a small seed set (Wang et al., 2022) |
| Alpaca | Self-Instruct data generated with OpenAI's text-davinci-003, used to tune LLaMA |
| Vicuna | LLaMA tuned on 70K user-shared ChatGPT conversations |
| WizardLM | Evol-Instruct: a model rewrites instructions to be harder and more varied |

Notes: Read the licence and terms of each before you use it. Data generated by a commercial model can carry its provider's terms.

---
title: Generated data inherits its generator
layout: split

![](figures/04_self_instruct.png)

- Alpaca learned from text-davinci-003's answers; Vicuna from ChatGPT's
- The student copies the teacher's style, and its errors
- A teacher that is weak in Hausa writes weak Hausa examples
- The teacher's terms of use can limit what you may train or release

### For your task
- Check a sample of any generated data by hand, in each language you use
- Write in the paper which model generated it and when

Notes: The figure is the Self-Instruct loop (Wang et al., 2022). Both Self-Instruct and Alpaca start from 175 human-written seed tasks; Alpaca grew them to 52K examples with text-davinci-003. Self-Instruct drops a new instruction whose ROUGE-L overlap with any pooled one is 0.7 or more. The Hausa point is a hypothesis to check, not a measured result. Day 7 covers building data with native-speaker annotators.

---
title: Instruction-tuned models you can download
subtitle: Instructor's deck, slide 35

| Model | Architecture | Size |
|---|---|---|
| FLAN-T5-XXL | Encoder-decoder (T5) | 11 billion |
| Llama-2-70B-chat | Decoder-only | 70 billion |
| Mixtral-8x7B-Instruct | Decoder-only, mixture of experts | 45 billion |

- Smaller versions exist for each family
- AfriGuard allows generative models up to 5 billion weights; check the size before you download

Notes: Sizes as given in the instructor's deck. Names on Hugging Face end in "-Instruct", "-chat" or "-it" for tuned versions; "base" or no suffix usually means pretrained only.

---
title: SFT is next-token training on the response

$$
L(\theta) = -\sum_{t \in \mathrm{response}} \log p_\theta(y_t \, | \, \mathrm{prompt},\ y_{<t})
$$

- The loss is the day-3 loss. The data changed: prompt-response pairs in place of raw text.
- The model reads the prompt, and is scored only on the response
- Split by source before you write paraphrases, so one question cannot sit in both train and test

Notes: Draw one training pair on the board as a single row of tokens with role markers.

---
title: A chat template turns roles into tokens

```
<user>
Translate this greeting into Hausa: good morning
<assistant>
Ina kwana
<eos>
```

- Roles become special tokens: system, user, assistant, end of turn
- Train and test with the same template
- The same words under another template are a different input, and the score drops

Notes: Every model family has its own template. Use the tokenizer's built-in chat template rather than writing one.

---
title: Only the response carries loss
subtitle: The label −100 tells the loss to skip a position
layout: stack

![](figures/04_label_mask.png)

- The model still reads every prompt token. Three of twelve positions are scored.

Notes: Ask why the end token is supervised: without it the tuned model never learns to stop.

---
title: Worked example: labels for one padded row
subtitle: Lab section 4. IDs 10–12 prompt, 20–21 response, 2 end, 0 padding.
layout: stack

- Three of eight positions carry loss: the two response tokens and the end token
- The prompt stays in the input. Only its labels are masked.

![](figures/04_label_row.png)

Notes: Your turn A does the same for a batch whose rows have different prompt lengths and padding.

---
title: Four ways to build the labels wrong

| Mistake | What you see |
|---|---|
| Shift the labels yourself, and the library shifts again | Loss falls slowly; outputs are off by one token |
| Mask the end token | Answers never stop |
| Leave padding unmasked | Loss looks low; the model learned to predict padding |
| Train with one template, test with another | Good loss, poor answers |

- Print the token IDs and labels of three examples before every training run

Notes: The first row catches most students. Causal language-model classes in common libraries shift labels internally.

---
title: Why instruction tuning works
subtitle: Instructor's deck, slide 32

- It closes the gap between next-token prediction and following a request
- It makes behaviour more predictable: the instruction constrains the output
- It is cheap next to pretraining: a short run on a much smaller dataset
- A meta-instruction can change behaviour at inference: "Answer all questions as William Shakespeare would."

Notes: The catch, from slide 31: the instruction data must be diverse and cover the tasks you care about.

---
title: What instruction tuning cannot fix
subtitle: Instructor's deck, slides 43–46
layout: split

![](figures/04_one_target.png)

- Each example gives one target answer. Nothing says what a worse answer looks like.
- Valid but different answers are penalised as errors
- The model can overfit to a narrow style of reply
- It learns to sound like the data, including confident wrong answers
- Refusing harmful requests needs examples of what not to do

### Day 6
- Preference training uses pairs: this answer is better than that one

Notes: Native speaker to check the figure: "Barka da safiya" is given as a second valid Hausa greeting for good morning. The Hausa safety study in the day-6 readings compares SFT alone with SFT plus preference training.

---
type: big
title: Check: your instruction data has 2,000 Hausa examples, all written by one model. What do you check before training?

Notes: A hand-checked sample in Hausa by a speaker; duplicates and near-duplicates; whether test items or close paraphrases appear; the generator's terms of use; the label distribution; whether the end token and template are right in the token IDs.

---
type: section
title: Part 4: For your task
subtitle: Prompt first, train second

---
title: Two routes into Task 12 and Task 9

| Route | Task 12, subtask 1 | Task 9, subtask 1 |
|---|---|---|
| Prompt | The eight-label list and balanced demonstrations in the caption's language | Frame definitions and demonstrations; parse a list of frames |
| SFT | Caption → emotion word pairs | Paragraph → list of frames |
| Metric | Macro-F1 per language, then averaged | Micro-F1 over 14 frames |

- The organisers' Task 12 text-only baseline is XLM-R at macro-F1 0.550. A prompt must beat it to matter.
- Task 12 has not yet published its guidance on LLMs and extra data. Check before you build on a prompted model.
- Task 9 is multi-label: a paragraph can carry no frame or several

Notes: Facts from the task cards, read on 16 November 2026.

---
title: Task 6, Task 7 and AfriGuard

| Task | What prompting and SFT mean here |
|---|---|
| 6 MMCultureQA | A short text answer, scored with BERTScore F1. Answer length changes the score. Rules on LLM APIs are not yet stated. |
| 7 CLaS | A target-language instruction in the prompt is not ranked. Prompting is a baseline to beat, not a submission. |
| AfriGuard | Generative models only, at most 5B weights, no external safety component. SFT on refusals is allowed. |

- Read your task's rules page on prompts and external models before you start

Notes: Facts from the task cards. AfriGuard teams: the day-6 over-refusal check applies to any refusal data you train on.

---
title: The comparison your paper needs

| Row | What it shows |
|---|---|
| Majority class | The floor |
| Base model, zero-shot prompt | What you get for nothing |
| Instruct model, zero-shot prompt | What instruction tuning gave for free |
| Few-shot prompt, order chosen on development data | What the cheap method reaches, with its spread |
| Your trained system (day 5) | What training adds |

- Same development and test split in every row
- Record the prompt text, the model name and revision, and the invalid-output rate

Notes: The base-against-instruct row is cheap and often surprising. Run it on 50 items.

---
type: big
title: Your zero-shot prompt on an instruct model scores 0.61. Your few-shot prompt scores 0.64 on its best order. What do you try next?

Notes: Good answers: check the spread over orders before trusting the 3 points; check the invalid rate; try chain of thought only if the task has steps; move to training (day 5) if prompting has stopped improving. A team with labelled data in the thousands should be training already.

---
title: Lab: 40 minutes

- Open `course/tutorials/04_posttraining_1.ipynb`. NumPy only.
- Sections 1 to 4, together
  - Score all 24 orders of four demonstrations, with and without recency
  - Choose an order on development data and score it once on test
  - Score six orders and read the spread
  - Build response-only labels for one row
- Section 5, in pairs: write two functions until the tests pass
  - `response_only_labels` for a padded batch
  - `order_spread`, which returns the lowest, highest and mean score
- Predict each output before you run the cell

---
title: Readings

### Before the next session (20 minutes)
- Wei et al., 2021. Finetuned Language Models Are Zero-Shot Learners (FLAN). Introduction and figure 1.

### Emergence and prompting
- Brown et al., 2020. Language Models are Few-Shot Learners. Section 2.
- Wei et al., 2022. Emergent Abilities of Large Language Models.
- Wei et al., 2022. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.

### Instruction data
- Wang et al., 2022. Self-Instruct.
- Taori et al., 2023. Alpaca.

Notes: Links are in the lecture notes.

---
title: Exit ticket

Write three lines and hand them in.

- One result you measured today, with its number
- The prompt your team will run first: model, zero-shot or few-shot, and how you parse the reply
- One thing instruction tuning cannot fix

Quiz 4 opens the next session: six questions, ten minutes.
