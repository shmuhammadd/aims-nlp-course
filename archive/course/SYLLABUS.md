# Syllabus — Advanced Language and Multimodal Models

[Course home](../README.md)

## Audience and prerequisites

AIMS students with linear algebra, probability, calculus, Python and introductory machine learning, who have completed the DeepMind AI Research Foundations path. Students should know matrix multiplication, gradients, train/test separation and what a Transformer language model computes. Students who need the basics (n-grams, classifiers, word vectors, recurrent networks, the Transformer in full) have optional modules. The [diagnostic](PREREQUISITES.md) shows what to revise; it is not a gate. The labs need NumPy only. PyTorch helps with the shared task.

## Prior learning: DeepMind AI Research Foundations

Students have completed the Google DeepMind AI Research Foundations path, which teaches building and fine-tuning a small language model. Week 1 therefore starts at pretraining, with a ten-slide Transformer recap on day 2. Students who find the recap too fast work through the optional modules in the week-1 evenings. The badge is not course evidence; the course is assessed on its own work.

## The three weeks

| Week | Theme | Sessions | Capstone milestone on Friday |
|---|---|---|---|
| 1 | Pretraining and post-training | 1 introduction and the shared tasks · 2 pretraining I: Transformer recap, transfer learning, encoders and decoders, BERT · 3 pretraining II: decoder LLMs, data, scaling, decoding · 4 post-training I: prompting, chain of thought, instruction tuning · 5 post-training II: fine-tuning, PEFT, LoRA and QLoRA | Organisers' baseline reproduced |
| 2 | Alignment, languages and vision | 6 alignment · 7 multilingual and data building · 8 CLIP and SigLIP · 9 vision-language models I · 10 vision-language models II: documents, culture, evaluation | One improvement compared with the baseline |
| 3 | Speech, evaluation, inside the model, video, and the paper | 11 speech and audio-language models · 12 benchmarking and evaluation · 13 interpretability and steering · 14 video, omni models and generative media · 15 paper clinic, peer review and defence | Plan frozen on day 12; paper, package and defence on day 15 |

Images arrive on day 8. Teams therefore begin with text in week 1: Task 12 requires a text-only run as well as a multimodal one, and Tasks 7 and 9 start from text. Task 6 teams run the organisers' starter code as given from day 1 and open it up in week 2.

Three optional modules, listed on the [course home page](../README.md), cover n-grams and classifiers, the Transformer in full, and retrieval, agents and efficient inference. No shared task needs them.

## Outcomes and evidence

| Outcome | Sessions | Evidence |
|---|---|---|
| Explain pretraining objectives, architectures, data, scale and decoding | 2–3 | Masked and causal loss by hand, causal-invariance test, training curve, sampling table |
| Adapt and align a model, and say what each training signal teaches | 4–6 | Prompt-order spread, response-only labels, LoRA count, 4-bit memory, DPO calculation, refusal check |
| Build and audit multilingual data | 7 | Agreement statistic, data statement, per-language scores |
| Work with image, vision-language and speech models | 8–11 | Contrastive retrieval, image interventions, image token budget, answer normalisation, WER and CER |
| Benchmark a system honestly | 12 | Task metric by hand, paired test, calibration table |
| Read and write a model's activations | 13 | Steering vector, compliance and relevance sweep, ablation |
| Reason about video, omni models and generative media | 14 | Frame-sampling loss, token budget, diffusion toy |
| Do reproducible research and write it up | 1–15 | Shared-task predictions, validated submission, system paper, peer review, defence |
| Evaluate safety across languages and modalities | 5, 6, 7, 9, 12, 13 | The [safety thread](SAFETY.md) outputs |

## A session

Every session is 120 minutes: 10 quiz on the previous day, 25 concepts, 25 derivation and worked example, 5 break, 40 notebook lab, 10 discussion, 5 exit ticket. That is 30 contact hours, 10 of them in labs. Day 1 is the course introduction with no lab. Day 2 opens with a 20-minute reading quiz on two African NLP survey papers in place of the usual quiz. Day 15 holds the paper clinic and the defences; its plan is in the session notes.

Outside class, plan 45–60 minutes a day for the exercise sheet, 15–20 minutes for the required reading, and 12–16 hours over the three weeks for the capstone. Total workload is about 60–70 hours. Official evaluation (10–31 January 2027) and the paper deadline (February 2027) fall after the course.

## Assessment

| Component | Weight | What is marked |
|---|---:|---|
| Portfolio 1 (week 1) | 15% | Four exercise sheets, the reading quiz and the baseline milestone: [assignment](assignments/week1.md) |
| Portfolio 2 (week 2) | 15% | Five sheets and the first improvement: [assignment](assignments/week2.md) |
| Portfolio 3 (week 3) | 15% | Five sheets, the frozen plan and the peer review: [assignment](assignments/week3.md) |
| Shared-task capstone | 45% | [Rubric](PROJECT.md): paper 25, evaluation 25, system 20, reproducibility 15, task protocol 10, defence 5 |
| Concept check | 10% | [Individual, closed book](CONCEPT_CHECK.md), 25 minutes |

Each sheet is marked out of 10: derivation 2, implementation 4, investigation 4. Portfolios are due at the end of days 5, 10 and 15.

Overall grade = 0.15 × (P1 + P2 + P3) × 2 + 0.45 × project + 0.10 × concepts × 5, with each portfolio out of 50, the project out of 100 and the concept check out of 20.

**Quizzes.** Thirteen 10-minute quizzes open days 3 to 15, and the reading quiz opens day 2. They are formative by default: mark them in class and use the results to choose what to revisit. An instructor who wants more closed-book individual work can count the best ten of the thirteen daily quizzes for 9% and reduce each portfolio from 15% to 12%. Announce any such change before day 1.

Course marks do not depend on leaderboard rank or on a paper being accepted. A careful negative result can earn full marks.

## Working rules

Students may discuss, use documentation and use coding assistants, and must disclose what they used. Each student must be able to explain every line they submit. No invented runs, citations, intervals or measurements. Sheets may be explored in pairs and are written up alone. Capstone teams record who did what.

Use permitted data and consented media. Keep private recordings and personal information out of public repositories. Where a project makes claims about a language, a speaker of that language should check the outputs, or the paper should say that nobody did.

## Access and contingency

The labs run offline once NumPy is installed. The capstone needs the task data and, for some tasks, model downloads and a GPU: pair students for scarce GPU time and download large files before class. Printed notes and saved notebook outputs support a student without a working laptop. Provide captions or transcripts for any audio or video shown in class.
