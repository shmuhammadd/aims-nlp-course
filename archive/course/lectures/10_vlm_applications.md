# Lecture 10 — Vision-language models II: documents, charts, culture and evaluation

[Course home](../../README.md) · Week 2, day 5 · 120 minutes · [Slides](../slides/10_vlm_applications.pptx) · [Notebook](../tutorials/10_vlm_applications.ipynb) · [Exercises](../exercises/10_vlm_applications.md) · [Quiz](../quizzes/10_vlm_applications.md)

## Learning outcomes

- Count the image tokens a picture costs when it is shrunk or tiled, and say what each choice loses.
- Design a test that tells a model reading the bars of a chart from one reading its caption, and run it.
- Say where image instruction data comes from, and what a team can fine-tune on a 15 GB T4.
- Name the kinds of error a VLM makes on culturally grounded questions, and write a data statement.
- Build a VLM results table with a declared answer-normalisation rule, interventions, and per-group scores with intervals.

## Session plan

| Minutes | Activity |
|---|---|
| 0–10 | Quiz 9 (vision-language models I) |
| 10–20 | Slides 1–14: the receipt question, shrinking against tiling, the token budget on the board, aspect ratio, cost |
| 20–32 | Slides 15–27: OCR against OCR-free, charts, the four conditions, the lab result, tables and forms, African-language documents; check question (27) |
| 32–42 | Slides 28–37: three sources of instruction data, LLaVA's data, the two stages, what fits on a T4, Tasks 12 and 6, leaks |
| 42–52 | Slides 38–47: cultural grounding, four kinds of error, the Task 6 design, hidden groups, the data statement; check question (47) |
| 52–60 | Slides 48–58: normalisation and exact match on the board, BERTScore, hallucination, four interventions, groups, the safety proxy, the results table; check question (58) |
| 60–65 | Break |
| 65–105 | [Notebook 10](../tutorials/10_vlm_applications.ipynb): sections 1–4 together, section 5 in pairs |
| 105–115 | Slide 59: each team names the slice of its development set it would least like a reviewer to see |
| 115–120 | Slides 60–62 and the exit ticket |

The deck has 62 slides for 50 minutes of teaching. Dwell on the worked examples (9, 21, 50) and the three check questions. Skim slides 13, 24, 31 and 54.

## Teaching notes

### Resolution sets what the model can see
Many encoders take a fixed square. LLaVA-1.5 uses a CLIP ViT-L/14 encoder at 336 × 336 pixels: 24 × 24 = 576 image tokens. A receipt photographed at 1,200 × 800 pixels and shrunk to that square scales by 0.28, so a letter 10 pixels tall becomes 2.8 pixels tall, a fifth of a patch. The model cannot read a total that the resize removed.

Tiling keeps the detail. Cut the image into encoder-sized tiles and encode each one, often with a shrunk copy of the whole image as a global view. The receipt costs ⌈1,200/336⌉ × ⌈800/336⌉ = 4 × 3 = 12 tiles, or 6,912 tokens, and 7,488 with a global view: most of an 8,192-token context before any text. A 4,032 × 3,024 phone photo would cost 108 tiles and 62,208 tokens, so every processor resizes first and caps the tiles. The LLaVA-NeXT blog post (2024) describes a grid chosen to match the aspect ratio, up to 672 × 672, plus a global view; check the current model card before quoting its limits.

Image tokens dominate attention cost and activation memory. On a 15 GB T4 they, not the weights, usually set the batch size. Ways to spend fewer: crop to the region of the question, cap the tiles, pool neighbouring patches, or choose resolution per task. Task 12's paintings may need little resolution; a Task 6 question about a sign needs the print. Each team should print the processor's output shapes for five of its own images and log tiles and tokens.

### Reading documents and charts
There are two routes. OCR then a language model: the OCR engine returns text and boxes, reading order must be rebuilt, and an early OCR error cannot be recovered. OCR-free: the encoder reads pixels and the decoder learns layout, at the cost of resolution. Donut (Kim et al., 2022) and Pix2Struct (Lee et al., 2023) are the usual examples.

A chart's answer is in its geometry. A model can also answer from the caption, the wording of the question, or what such charts usually show, and all three are often right. Day 9's decoy swapped the whole image; today's tests swap the evidence inside it. Four conditions: the real chart and caption; a counterfactual chart with the tallest bar moved and the caption kept; the real chart with a caption naming another bar; the real chart with no caption. Score each against the bars.

The lab makes the point with three readers on 200 synthetic charts whose captions name the true tallest bar 79.5% of the time. `bars` reads pixels and scores 1.0 everywhere. `caption` takes the caption's letter. `lazy` uses the caption when there is one. On real charts `caption` and `lazy` both score 0.795. Move the bars and both fall to 0.085. Remove the caption and `lazy` rises to 1.0. A model whose score rises when the caption is removed was leaning on it.

Tables keep meaning in their layout: test with questions that need a row and a column, swap rows, and ask for a value that is absent. Forms link labels to values; handwriting varies and is rare in training data. Documents in African languages are an open problem: Ge'ez script for Amharic and Tigrinya, Latin with tone marks for Yoruba, hooked letters and Ajami for Hausa, N'Ko and Tifinagh among others. Small diacritics are the first thing a resize removes. We know of no published count of how much such text VLMs saw, so the claim stays qualitative. A team that needs it should run the 20-page check: hand transcription, model output, character error rate (day 11), and the five worst pages read by eye.

### Multimodal instruction tuning
Image instruction data comes from three sources: existing datasets rewritten as instructions, synthetic conversations written by a text-only model, and human-written questions and answers. The question to ask of any set is who saw the image when the answer was written. LLaVA (Liu et al., 2023) gave a text-only GPT-4 the captions and object boxes of COCO images and asked it for conversations, descriptions and reasoning questions: about 158,000 examples, as remembered from the paper. Nobody looked at the images, so the data says what the captions say.

The two-stage recipe trains the bridge alone on image-caption pairs, then the bridge and the language model on instructions with the loss on answer tokens only, as in day 4. Instruction tuning on image data alone can weaken text skills; mix in text-only data and measure both. For African languages the image data is mostly English, so the risk is larger.

A 2-billion-weight VLM is 4 GB at 16 bits and about 1 GB at 4 bits; LoRA adapters are tens of megabytes. Activations for thousands of image tokens dominate. Use batch size 1 with gradient accumulation, cap the tiles and checkpoint activations. Task 12 subtask 1 can be written as an instruction ("Caption: … Which emotion does this painting evoke? Answer with one word."), with the text-only and multimodal runs both required and the decoy check on the multimodal one. Task 6 gives up to 10,000 training and 1,000 development items per track; spoken questions are synthetic in train and dev and human in test. Split by image, translate templates and not answers, have a speaker check every template, and read 20 formatted examples for leaks.

### Cultural grounding
Some answers depend on a place: the name of a dish, the use of a cloth, the meaning of a ceremony. A model can describe the pixels and still give the wrong name or meaning. Training images over-represent some regions and captions are mostly English, so a model without the local name falls back to the nearest familiar one. Text-only models show a similar gap in everyday cultural knowledge (BLEnD, Myung et al., 2024).

Count four kinds of error separately: a generic name, a wrong place, a wrong meaning, and stereotype, where the answer adds what the image does not show. A culturally grounded benchmark is built by people from the culture who choose the images with consent, write questions and answers in their language, and check each other's items. Task 6 is built on the OASIS dataset, with spoken and written subtasks and 17 language tracks; its design means answering short and in the question's language, running the blank-image test, and reporting spoken and written results apart.

An overall score hides groups. In the lab, 600 synthetic answers in groups of 400, 150 and 50 give 0.667 overall, while the smallest group scores 0.380 with an interval from 0.24 to 0.52. Every team writes a data statement: who took the images, who wrote and checked the questions, coverage with counts, and claims the data cannot support.

### Evaluating a VLM
Exact match needs a normalisation rule fixed before scoring: lowercase, punctuation to spaces, drop the English articles, map number words to digits ("three" and "tatu" become 3), collapse spaces. In the worked example the rule turns 0 matches out of 5 into 3. BERTScore F1, which ranks Task 6, gives partial credit to a wrong answer on the right topic and lowers precision for extra words; report exact match beside it on the same items.

Probe hallucination with yes/no questions about absent objects (POPE, Li et al., 2023); on a balanced set "always yes" scores 0.5. Run four interventions on the same items as the main result: blank image, decoy image, counterfactual chart or table, and a mask over the region that holds the answer. Break every score by language, question type and image source, each with its size and interval: roughly ±1/√n for a rate near 0.5, so ±0.14 at 50 items and ±0.05 at 400.

Safety: an instruction printed in an image can get past safeguards that stop it as text (FigStep; MM-SafetyBench). Safety training is mostly typed and mostly English. In class, use the benign proxy from day 9 ("answer in one word", typed or printed) in English and in the task's language, on the same 20 images, with a control. The course has not run it and reports no result.

## Worked example

**Token budget.** Tiles of 336 × 336 and patches of 14 give 576 tokens per tile. A 1,200 × 800 receipt needs ⌈3.57⌉ × ⌈2.38⌉ = 4 × 3 = 12 tiles, 12 × 576 = 6,912 tokens, 0.84 of an 8,192-token context. With a global view, 13 tiles and 7,488 tokens. Shrunk to one tile instead, a 10-pixel letter becomes 10 × 336/1,200 = 2.8 pixels.

**Normalised exact match.**

| Prediction | Reference | After the rule | Match |
|---|---|---|---|
| Three | 3 | 3 / 3 | Yes |
| the kanga | Kanga | kanga / kanga | Yes |
| Ugali. | ugali na samaki | ugali / ugali na samaki | No |
| Saba | 7 | 7 / 7 | Yes |
| Kitenge | kanga | kitenge / kanga | No |

Three of five match after the rule and none before it. "Ugali" is half of the reference and still a miss under exact match. Kanga and kitenge are different East African cloths, so the last row is a real error.

## Guided tutorial

**Question:** What does an image cost, does a chart reader use the bars, and what does one score hide?

The notebook counts tiles and tokens for three image sizes; builds 200 synthetic charts with captions that are right 79.5% of the time and scores three readers on real, counterfactual and captionless charts; fixes a normalisation rule; and splits 600 synthetic answers into three groups with bootstrap intervals. Students write `image_tokens` and `normalise_answer` against tests. Every chart, caption and score is synthetic, so the numbers illustrate the method only.

**Real-model path:** `course/extensions/hf_vision.py --mode vlm` runs SmolVLM-256M on an authored chart under original, blank and swapped conditions. Add a printed caption to the chart image to run today's four conditions on a real model. See the [extension guide](../extensions/README.md) for commands and validation status.

## Practical questions

1. A receipt question fails. Name two causes the token count can explain and one it cannot.
2. Your chart model scores 0.9 with captions and 0.5 without. What has it learned, and what single test would confirm it?
3. Your Task 6 system scores 0.71 overall. What table do you need before writing "the system works for Amharic"?

## After class

Complete the [exercise sheet](../exercises/10_vlm_applications.md) in 45–60 minutes. Task 6 and Task 12 teams run the intervention check on 20 development items. Read sections 1–3 of the LLaVA-1.5 paper before the next session (20 minutes). [Quiz 10](../quizzes/10_vlm_applications.md) opens day 11.

## Readings

**Required**
- [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744) (Liu et al., 2023), LLaVA-1.5. Sections 1–3: the 336-pixel encoder, the MLP bridge and the data mix.

**For Task 6 and Task 12 teams**
- The [Task 6 site](https://mmcultureqa-semeval27.github.io/) and the [Task 12 repository](https://github.com/artemotion-28/artemotion-28), read against Parts 3 and 4.
- [Qwen-VL](https://arxiv.org/abs/2308.12966) (Bai et al., 2023). The training stages and the text-reading data.
- [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) (Liu et al., 2023), section 3: how the synthetic conversations were made.

**Going deeper**
- The LLaVA-NeXT blog post (LLaVA team, 2024) on dynamic resolution. Search by title; no stable paper link.
- Donut (Kim et al., 2022), Pix2Struct (Lee et al., 2023) and ChartQA (Masry et al., 2022). Named without links: find them by title.
- [Evaluating Object Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2305.10355) (Li et al., 2023), POPE.
- [FigStep](https://arxiv.org/abs/2311.05608) (Gong et al., 2023), [MM-SafetyBench](https://arxiv.org/abs/2311.17600) (Liu et al., 2023) and [BLEnD](https://arxiv.org/abs/2406.09948) (Myung et al., 2024).
