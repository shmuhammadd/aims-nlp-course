# Advanced Language and Multimodal Models

A course on how language and multimodal models are trained, adapted, aligned, evaluated and steered, taught with African languages and limited compute in view. Students build each mechanism in a small NumPy lab, then use it in a shared task, either the SemEval-2027 shared task or the AfricaNLP 2027 shared task and write a system-description paper.

By the end, students can implement causal attention and next-token training; explain prompting, LoRA, preference optimisation and safety alignment; build a multilingual dataset and measure annotator agreement; work with image-text, vision-language and speech models; benchmark a system with the right metric and a paired test; find and steer a direction in a model's activations; and defend a result with controlled ablations.

## Start here

1. Read the [syllabus](course/SYLLABUS.md) and the [course introduction deck](course/slides/00_introduction.pptx), which is day 1.
2. Do the [prerequisite diagnostic](course/PREREQUISITES.md) and the [setup](course/SETUP.md).
3. Choose one of the five [shared tasks](course/SEMEVAL_TASK.md) on day 1 and read the [capstone brief](course/PROJECT.md).
4. Each day: slides and notes, the notebook, the exercise sheet, and next morning the quiz.

Each two-hour session has a 10-minute quiz on the previous day, about 50 minutes of teaching, a 40-minute notebook lab and a discussion. Week 1 starts at pretraining: students arrive from the DeepMind AI Research Foundations path, so day 2 recaps the Transformer in ten slides and moves on. The basics are optional modules. Exercise sheets take 45–60 minutes after class. The capstone takes 12–16 hours across the three weeks.

## Week 1 — Pretraining and post-training

By Friday each team has reproduced the organisers' baseline for its task, starting with text.

| Day | Session | Slides | Notes | Notebook | Exercises | Quiz |
|---|---|---|---|---|---|---|
| 1 | Course introduction: what NLP is and why it is hard; the course; the shared tasks | [Deck](course/slides/00_introduction.pptx) | [Prerequisites](course/PREREQUISITES.md) | [Setup](course/SETUP.md) | [Reading quiz](course/slides/Quiz/reading_quiz_africanlp.md) | |
| 2 | Pretraining I: the Transformer in brief, transfer learning, encoders, decoders and BERT | [Deck](course/slides/02_pretraining_1.pptx) | [Notes](course/lectures/02_pretraining_1.md) | [Lab](course/tutorials/02_pretraining_1.ipynb) | [Sheet](course/exercises/02_pretraining_1.md) | [Quiz](course/quizzes/02_pretraining_1.md) |
| 3 | Pretraining II: decoder LLMs, data, scaling laws, open models and decoding | [Deck](course/slides/03_pretraining_2.pptx) | [Notes](course/lectures/03_pretraining_2.md) | [Lab](course/tutorials/03_pretraining_2.ipynb) | [Sheet](course/exercises/03_pretraining_2.md) | [Quiz](course/quizzes/03_pretraining_2.md) |
| 4 | Post-training I: emergent abilities, prompting, chain of thought and instruction tuning | [Deck](course/slides/04_posttraining_1.pptx) | [Notes](course/lectures/04_posttraining_1.md) | [Lab](course/tutorials/04_posttraining_1.ipynb) | [Sheet](course/exercises/04_posttraining_1.md) | [Quiz](course/quizzes/04_posttraining_1.md) |
| 5 | Post-training II: fine-tuning, its cost, and parameter-efficient methods (adapters, LoRA, QLoRA) | [Deck](course/slides/05_posttraining_2.pptx) | [Notes](course/lectures/05_posttraining_2.md) | [Lab](course/tutorials/05_posttraining_2.ipynb) | [Sheet](course/exercises/05_posttraining_2.md) | [Quiz](course/quizzes/05_posttraining_2.md) |

## Week 2 — Alignment, languages and vision

By Friday each team has made one improvement and compared it with the baseline on the same items.

| Day | Session | Slides | Notes | Notebook | Exercises | Quiz |
|---|---|---|---|---|---|---|
| 6 | Post-training III: alignment (RLHF, DPO, GRPO, safety) | [Deck](course/slides/06_alignment.pptx) | [Notes](course/lectures/06_alignment.md) | [Lab](course/tutorials/06_alignment.ipynb) | [Sheet](course/exercises/06_alignment.md) | [Quiz](course/quizzes/06_alignment.md) |
| 7 | Multilingual and low-resource modelling; building data for African languages | [Deck](course/slides/07_multilingual.pptx) | [Notes](course/lectures/07_multilingual.md) | [Lab](course/tutorials/07_multilingual.ipynb) | [Sheet](course/exercises/07_multilingual.md) | [Quiz](course/quizzes/07_multilingual.md) |
| 8 | Image-text representations: CLIP and SigLIP | [Deck](course/slides/08_contrastive.pptx) | [Notes](course/lectures/08_contrastive.md) | [Lab](course/tutorials/08_contrastive.ipynb) | [Sheet](course/exercises/08_contrastive.md) | [Quiz](course/quizzes/08_contrastive.md) |
| 9 | Vision-language models I: architectures and training | [Deck](course/slides/09_vlm.pptx) | [Notes](course/lectures/09_vlm.md) | [Lab](course/tutorials/09_vlm.ipynb) | [Sheet](course/exercises/09_vlm.md) | [Quiz](course/quizzes/09_vlm.md) |
| 10 | Vision-language models II: documents, charts, cultural grounding and evaluation | [Deck](course/slides/10_vlm_applications.pptx) | [Notes](course/lectures/10_vlm_applications.md) | [Lab](course/tutorials/10_vlm_applications.ipynb) | [Sheet](course/exercises/10_vlm_applications.md) | [Quiz](course/quizzes/10_vlm_applications.md) |

## Week 3 — Speech, evaluation, inside the model, video, and the paper

By day 12 the experiment plan is frozen. By Friday each team submits its paper, prediction package and defence.

| Day | Session | Slides | Notes | Notebook | Exercises | Quiz |
|---|---|---|---|---|---|---|
| 11 | Speech, multilingual ASR and audio-language models | [Deck](course/slides/11_speech.pptx) | [Notes](course/lectures/11_speech.md) | [Lab](course/tutorials/11_speech.ipynb) | [Sheet](course/exercises/11_speech.md) | [Quiz](course/quizzes/11_speech.md) |
| 12 | Benchmarking and evaluation | [Deck](course/slides/12_evaluation.pptx) | [Notes](course/lectures/12_evaluation.md) | [Lab](course/tutorials/12_evaluation.ipynb) | [Sheet](course/exercises/12_evaluation.md) | [Quiz](course/quizzes/12_evaluation.md) |
| 13 | Interpretability and cross-lingual steering | [Deck](course/slides/13_steering.pptx) | [Notes](course/lectures/13_steering.md) | [Lab](course/tutorials/13_steering.ipynb) | [Sheet](course/exercises/13_steering.md) | [Quiz](course/quizzes/13_steering.md) |
| 14 | Video, omni models and generative media | [Deck](course/slides/14_video_omni.pptx) | [Notes](course/lectures/14_video_omni.md) | [Lab](course/tutorials/14_video_omni.ipynb) | [Sheet](course/exercises/14_video_omni.md) | [Quiz](course/quizzes/14_video_omni.md) |
| 15 | Paper clinic, peer review and defence | [Deck](course/slides/15_paper_defence.pptx) | [Notes](course/lectures/15_paper_defence.md) | [Lab](course/tutorials/15_paper_defence.ipynb) | [Sheet](course/exercises/15_paper_defence.md) | [Concept check](course/CONCEPT_CHECK.md) |

**Optional modules,** for students who need the background or want the extra topic, each with notes, a notebook and a sheet: [n-grams, tokens, text classification and word vectors](course/lectures/x3_lm_classification.md); [recurrent networks, attention and the Transformer in full](course/lectures/x2_rnn_transformer.md); [retrieval, tools, agents and efficient inference](course/lectures/x1_rag_efficiency.md). No shared task needs them; the day-2 recap points to the first two.

## Two words that change meaning

**Alignment** on day 6 means making a model's behaviour match what people want and what is safe. In SemEval Task 7, taught on day 13, it means the same content landing in the same place in a model's activations across languages.

## Capstone: one shared task per team

| Task | What the team builds |
|---|---|
| [6 MMCultureQA](https://mmcultureqa-semeval27.github.io/) | Answer culturally grounded questions about an image, asked in text or speech |
| [7 CLaS](https://clas-semeval2027.github.io/clas.semeval2027/task/) | Steer an LLM to answer in a target language by editing its activations |
| [9 Multimodal framing](https://propaganda.math.unipd.it/semeval2027task9/) | Label the frames in news paragraphs and news images |
| [12 ArtEmotion-28](https://github.com/artemotion-28/artemotion-28) | Predict emotion and sentiment for paintings across 28 languages, 11 of them African |
| [AfriGuard](https://africanlp.github.io/2027/shared-task) (AfricaNLP 2027) | Make a model of at most 5B parameters refuse harmful prompts in 10 African languages |

SemEval evaluation runs 10–31 January 2027 and system papers are due in February 2027. Details, rules and the course milestones are in the [task cards](course/SEMEVAL_TASK.md), the [capstone brief](course/PROJECT.md) and the [paper guide](course/SEMEVAL_PAPER.md). The weekly [assignments](course/assignments/) tie each week's sheets to a capstone milestone.

## Assessment

- Three weekly portfolios, 15% each: that week's exercise sheets and capstone milestone. See [week 1](course/assignments/week1.md), [week 2](course/assignments/week2.md), [week 3](course/assignments/week3.md).
- Shared-task capstone, 45%: system, experiments, system-description paper, reproducible package and defence.
- Individual [concept check](course/CONCEPT_CHECK.md), 10%.
- Daily quizzes are formative by default. An instructor who wants them to count can use the option in the [syllabus](course/SYLLABUS.md#assessment).

## Materials and how to run them

- **Slides** are PowerPoint decks on the Imperial College London template. Their sources and the build command are in [course/slides/](course/slides/README.md).
- **Notebooks** run on a CPU with NumPy, offline, in seconds. Each ends with two functions for students to write against tests. Their data are small and synthetic so that the right answer is known; they measure no real model.
- **Shared-task work** uses the organisers' data and starter code, and the optional [pretrained-model scripts](course/extensions/README.md).
- **Checks:** `python scripts/check_course.py` and `python scripts/run_notebooks.py`. What has and has not been run is in [validation](course/VALIDATION.md).
- **Instructors:** start with the [instructor guide](course/instructor/README.md). Answer keys are in this repository; keep it private or change the numbers before using them for marks.

## Previous edition

The [previous outline](README-previous-edition.md), [slides](course/slides/old/) and [practicals](practicals/) covered n-grams, classification, word vectors and attention. This edition keeps that material as optional modules and starts at pretraining. Students enter having completed the [Google DeepMind AI Research Foundations path](https://www.skills.google/paths/3135).
