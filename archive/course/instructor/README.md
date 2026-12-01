# Instructor guide

[Course home](../../README.md) · [Syllabus](../SYLLABUS.md) · [Capstone](../PROJECT.md) · [Task cards](../SEMEVAL_TASK.md)

## Two weeks before day 1

- Run `python scripts/check_course.py` and `python scripts/run_notebooks.py` on the teaching machines.
- Open each deck in [course/slides/](../slides/README.md) in PowerPoint and read the speaker notes. The decks were built from text sources and checked in a preview renderer, not in PowerPoint itself, so look once for anything that sits badly.
- Send students the [diagnostic](../PREREQUISITES.md) and the [task cards](../SEMEVAL_TASK.md). Ask Task 7 teams to request the Llama-3.1 licence on Hugging Face now; approval can take days.
- Re-read the five task pages. The cards were written on 16 November 2026 (AfriGuard on 19 November) and organisers change dates and rules. Task 9's dates need confirming.
- Download task data and any model weights to a shared disk. Check that the room's network can reach Codabench, EvalAI and Hugging Face.
- You co-organise Task 12. Tell your co-organisers that your students are entering, keep test labels off any machine the class can reach, and have each Task 12 paper state the connection.

## Each session

- Minutes 0–10: the quiz on the previous day. Mark it in class by swapping papers. Use the commonest wrong answer to open the session.
- Ask for a prediction before every notebook cell is run. The labs are built so that a wrong prediction is visible.
- Do the worked example on the board before showing its slide.
- In the last five minutes collect the exit ticket: one measured result, one limit, one next experiment.
- Keep model installation out of the 40-minute lab. The labs need NumPy only; shared-task work happens outside class and in office hours.

Week 1 starts at pretraining and assumes the DeepMind path. Where the day-2 recap shows gaps, point students to the optional modules ([n-grams and classifiers](x3_lm_classification.md), [the Transformer in full](x2_rnn_transformer.md)) rather than slowing the session.

## Notebooks and solutions

Each notebook ends with two stub cells that begin `# YOUR TURN`, each followed by a test cell. Solutions are in [solutions/](solutions/). `python scripts/run_notebooks.py` runs every notebook with the solutions in place of the stubs, so a passing run means the solutions pass the tests. To edit a notebook as text, use `python scripts/nb_convert.py`.

## Capstone checkpoints

| Day | Check |
| --- | --- |
| 1 | Every student is in a team with a task, a subtask and at most three languages |
| 5 | Each team shows a baseline score from the official scorer ([assignment 1](../assignments/week1.md)) |
| 10 | Each team shows its first improvement beside the baseline ([assignment 2](../assignments/week2.md)) |
| 12 | Each team commits a frozen plan |
| 14 | Full drafts are exchanged at the end of the day |
| 15 | Reviews are returned in the [paper clinic](../lectures/15_paper_defence.md); papers, packages and defences ([assignment 3](../assignments/week3.md)) |

Give a strong negative result the same marks as a positive one. After the course, the evaluation window is 10–31 January 2027; agree with each team who submits and how you will stay in touch.

## Support and stretch

For a student who is struggling, work the derivation together and ask them to explain each assertion in the notebook before changing code. For a student who is ahead, point to the "going deeper" readings and the [pretrained-model scripts](../extensions/README.md). Do not give marks for compute spent.

Exercise investigations can have more than one good answer. Mark the design and the evidence. Each guide below uses the same anchors: derivation 2, implementation 4, investigation 4.

## Session guides

Each guide has teaching tips, answers to the practical questions, reference notebook outputs, exercise answers and the quiz key.

| Week 1 | Week 2 | Week 3 |
| --- | --- | --- |
| 01 Introduction: the [deck](../slides/00_introduction.pptx) and the [reading quiz key](../slides/Quiz/reading_quiz_africanlp_key.md) | [06 Alignment](06_alignment.md) | [11 Speech and audio-language models](11_speech.md) |
| [02 Pretraining I](02_pretraining_1.md) | [07 Multilingual and data building](07_multilingual.md) | [12 Benchmarking and evaluation](12_evaluation.md) |
| [03 Pretraining II](03_pretraining_2.md) | [08 CLIP and SigLIP](08_contrastive.md) | [13 Steering](13_steering.md) |
| [04 Post-training I: prompting, instruction tuning](04_posttraining_1.md) | [09 Vision-language models I](09_vlm.md) | [14 Video, omni models, generative media](14_video_omni.md) |
| [05 Post-training II: fine-tuning, PEFT](05_posttraining_2.md) | [10 Vision-language models II](10_vlm_applications.md) | [15 Paper clinic and defence](15_paper_defence.md) |

[Concept-check key](concept_check_key.md) · Optional module guides: [retrieval and efficiency](x1_rag_efficiency.md), [the Transformer in full](x2_rnn_transformer.md), [n-grams and classifiers](x3_lm_classification.md)

## Answer keys are in this repository

Anyone who can read the repository can read the keys. Keep the repository private during the course, or move this folder out, or change the numbers in each quiz and sheet before using them for marks.
