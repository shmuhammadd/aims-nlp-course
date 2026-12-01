type: title
title: Vision-language models II: documents, charts, culture and evaluation
subtitle: Day 10 · Week 2
footer: Shamsuddeen Hassan Muhammad and Idris Abdulmumin | AIMS 2026

---
type: big
title: A model reads a photo of a receipt and gives the wrong total. The total was printed in small type. What did the model actually see?

Notes: Take answers for a minute. Students blame the language model. Ask what size the image was when it reached the encoder. Part 1 answers with arithmetic.

---
title: Where today sits
subtitle: Yesterday built the model. Today asks what it can read, and for whom.

| Day | Session | What it adds |
|---|---|---|
| 8 | CLIP and SigLIP | An image encoder and a text encoder that agree |
| 9 | Vision-language models I | Encoder, bridge, decoder; the decoy test |
| **10** | **Vision-language models II** | **Resolution, documents, instruction data, culture, evaluation** |
| 11 | Speech | Audio in, text out |
| 12 | Evaluation | Paired tests and intervals for every task |

- Day 9 asked whether a model looks at the image. Today asks what it can see in it, and whether its answers hold for every group of users.

---
title: Five questions for today

| Part | Question | Capstone link |
|---|---|---|
| 1 Resolution | How much of the image reaches the model, and at what cost? | Task 6 photos with signs and labels |
| 2 Documents and charts | Does it read the pixels or the words around them? | Task 9 news images, any chart question |
| 3 Instruction data | Where do the training conversations come from? | Fine-tuning for Tasks 6 and 12 |
| 4 Culture | Why are African scenes misread, and how is that measured? | Task 6 MMCultureQA |
| 5 Evaluation | Which numbers belong in your results table? | Every multimodal run |

---
type: section
title: Part 1: Resolution and tokens
subtitle: What reaches the encoder, and what it costs

---
title: A receipt shrunk to 336 pixels cannot be read
layout: split

- Many encoders take a fixed square: 336 × 336 pixels in LLaVA-1.5
- 336 / 14 = 24 patches a side, so 24 × 24 = 576 image tokens
- A receipt photographed at 1,200 × 800 pixels must shrink by 336 / 1,200 = 0.28
- A letter 10 pixels tall becomes 2.8 pixels tall
- One patch is 14 pixels. Five lines of text now share one row of patches.
- The model did not misread the total. The total was gone before the encoder ran.

![](figures/10_shrink.png)

Notes: Lab section 1 prints the 2.8. LLaVA-1.5 uses a CLIP ViT-L/14 encoder at 336 pixels (Liu et al., 2023, Improved Baselines). Day 9's patch arithmetic is the same formula.

---
title: Two ways to keep the detail

| | Higher resolution | Tiling |
|---|---|---|
| How | Train or adapt the encoder at a larger input size | Cut the image into encoder-sized tiles; encode each |
| Cost | Tokens grow with the square of the side | 576 tokens per tile, plus a global view if used |
| Keeps | Detail and layout in one pass | Detail; layout must be rebuilt across tile edges |
| Risk | The encoder was pretrained at a smaller size | Text split across a tile boundary |

- Most current open VLMs tile, sometimes after a resize to a supported grid
- Day 9's SmolVLM run: a 384 × 320 chart became 17 tiles of 512 × 512

Notes: The 17 tiles are from the course's recorded run in validation/vlm_original_run.json. The processor chose them, not the course.

---
title: Tiling with a global view
subtitle: Detail from the tiles, layout from one small copy
layout: split

- Cut the image into a grid of tiles at the encoder's size
- Add one copy of the whole image shrunk to a single tile
- The tiles let the model read small print. The global view tells it where each tile sits.
- LLaVA-NeXT chooses a grid that matches the aspect ratio, up to 672 × 672, and adds the global view
- The model sees the grid as one long sequence of image tokens

![](figures/10_tiling.png)

Notes: LLaVA-NeXT is described in a blog post by the LLaVA team (January 2024), not a paper; the 672 × 672 limit and the grid shapes are from that post. Check the current model card before quoting them.

---
title: Worked example: what a receipt costs
subtitle: Tiles of 336 × 336, patches of 14

| Image | Tiles | Image tokens | Share of an 8,192-token context |
|---|---|---|---|
| One 336 square | 1 | 576 | 0.07 |
| Receipt, 1,200 × 800 | 4 × 3 = 12 | 6,912 | 0.84 |
| Receipt plus a global view | 13 | 7,488 | 0.91 |
| Phone photo, 4,032 × 3,024 | 12 × 9 = 108 | 62,208 | 7.6 |

- Tiles per side round up: 1,200 / 336 = 3.6, so 4
- The phone photo does not fit at all. Every processor resizes first and caps the tiles.
- Lab section 1 prints the first, second and fourth rows

Notes: 4 × 3 × 576 = 6,912. 6,912 + 576 = 7,488. 12 × 9 × 576 = 62,208. Do the receipt row on the board.

---
title: Tiles keep the text and spend the context
layout: split

- Shrinking costs a fixed 576 tokens and loses the print
- Tiling grows in steps: every 336 pixels of side adds a row and a column of tiles
- A square image 1,008 pixels on a side already costs 9 tiles, 5,184 tokens
- One pixel past 1,008 the next step, 16 tiles and 9,216 tokens, overflows an 8,192-token context

![](figures/10_tiles.png)

Notes: 1,008 / 336 = 3 tiles a side, 9 tiles, 9 × 576 = 5,184. Any side from 1,009 to 1,344 pixels: 16 tiles, 9,216 tokens, over the context. The step function in the figure is computed, not measured on a model.

---
title: Aspect ratio: a tall receipt squashed into a square
layout: split

- A 1,200 × 400 till slip squashed to 336 × 336 shrinks 3.6 times one way and 1.2 times the other
- Letters become wide and flat. Digits such as 1 and 7 merge.
- Three fixes:
  - pad the short side to a square, then shrink: no distortion, more blank tokens
  - tile on a grid that matches the shape: 4 × 2 tiles
  - crop to the region that holds the answer
- Print what your processor does to one of your images before you choose

![](figures/10_aspect.png)

Notes: 1,200 / 336 = 3.6 and 400 / 336 = 1.2. A grid of 4 × 2 tiles costs 8 × 576 = 4,608 tokens.

---
title: The context pays for every image token
layout: split

- Attention cost grows with the square of the sequence length
- 6,912 image tokens and 100 question tokens: 7,012 tokens, about 49 million attention pairs
- 99.98% of those pairs touch an image token
- On a 15 GB T4, image tokens set the batch size, not the question
- Several images per question multiply the cost: a team comparing two photos pays twice
- The key-value cache holds every image token for every generated word

![](figures/10_compute_share.png)

Notes: 7,012² = 49,168,144 pairs. Pairs with no image token: 100² = 10,000, which is 0.02%. The figure computes both shares. The attention cost from the Transformer recap and day 5's memory arithmetic apply unchanged. Ask a Task 6 team how many tokens one of their images costs with their processor.

---
title: Spend fewer image tokens

| Method | Saves | Loses |
|---|---|---|
| Crop to the region of the question | Most of the image | Context outside the crop |
| Cap the number of tiles | A fixed share | Detail in large images |
| Pool neighbouring patches | 4 or 16 times | Small print |
| Pick resolution per task | Whatever the task does not need | Nothing, if the choice is right |

- Task 12 paintings: the emotion lives in colour and composition. Low resolution may be enough.
- Task 6 photos: a question about a sign or a label needs the print. Test both settings on development data.

Notes: The pooling factors repeat day 9: 4 × 4 pooling turns 4,096 patches into 256. Whether Task 12 needs high resolution is an empirical question for each team.

---
title: Your checkpoint decides the budget

```
inputs = processor(images=image, text=prompt, return_tensors="pt")
print(inputs["pixel_values"].shape)   # tiles x channels x height x width
print(inputs["input_ids"].shape)      # all tokens, image tokens included
```

- Run this on five of your own images, of different shapes
- Record tiles and tokens per image in your experiment log
- Change one setting, such as the maximum number of tiles, and record both again

Notes: The two keys are the usual names in Hugging Face processors; check your model's documentation. The course has run this only for SmolVLM-256M (day 9).

---
type: section
title: Part 2: Reading documents and charts
subtitle: Pixels or the words around them?

---
title: Two ways to read a document

| | OCR, then a text model | OCR-free VLM |
|---|---|---|
| Step 1 | An OCR engine turns pixels into text and boxes | The encoder reads pixels directly |
| Step 2 | A language model answers from the text | The decoder answers from image tokens |
| Strength | OCR engines are mature for some scripts | Layout, figures and handwriting stay in view |
| Failure | An OCR error early ruins the answer late | Small print lost to resolution |

- Day 9 asked you to compare three paths: OCR then text, image alone, image and OCR together
- Today: what each path sees, and how to test it

Notes: Donut (Kim et al., 2022) and Pix2Struct (Lee et al., 2023) are the usual examples of OCR-free document models. Named without links; find them by title.

---
title: OCR, then a language model
layout: split

- The OCR output is plain text plus a box per word
- Reading order must be rebuilt: two columns, a table, a stamp across the page
- The language model never sees the layout unless you encode it, for example as row and column labels
- Each stage can be tested alone: compare the OCR text with a hand transcription first
- For scripts the OCR engine was not trained on, step 1 fails and nothing downstream recovers

![](figures/10_ocr_pipeline.png)

Notes: Ask which stage you would test first on a Task 9 news image with a headline in Cyrillic.

---
title: OCR-free models read the pixels
layout: split

- Pretrained to turn document images into text: parse a page, a screenshot, a form
- The decoder learns layout from the image tokens
- Needs high resolution for small print, so Part 1's costs apply
- Fails quietly: a fluent answer with a wrong digit looks like a right one
- Test with a region mask: hide the cell that holds the answer and ask again

![](figures/10_ocr_free.png)

Notes: Donut was pretrained to read text from document images; Pix2Struct to parse web screenshots into HTML. Both descriptions are qualitative, from the papers' abstracts as remembered.

---
title: A chart answer is in the geometry

- "Which month had the most rain?" needs the bars, the axis and the labels
- A model can also answer from:
  - the title or caption printed beside the chart
  - the question's wording
  - what charts of rainfall usually show
- All three can be right most of the time. None of them is reading the chart.
- Day 9's decoy swapped the whole image. Today we swap the evidence inside it.

Notes: ChartQA (Masry et al., 2022) is the standard benchmark for chart questions; named without a link.

---
title: Bars or caption? Four conditions

| Condition | Chart | Caption | A reader of the bars should |
|---|---|---|---|
| Real | Original | Original | Be right |
| Counterfactual chart | Tallest bar moved | Original | Follow the new bars |
| Wrong caption | Original | Names another bar | Ignore the caption |
| No caption | Original | Removed | Stay right |

- Score each condition against what the bars show
- A model that tracks the caption drops on the second and third rows
- A model whose score rises when the caption goes was leaning on it

Notes: The lab runs rows 1, 2 and 4. Row 3 is exercise 2b.

---
title: Worked example: one chart, two images, one caption
layout: split

- Real chart: bars of height 3, 7, 5. B is tallest.
- Counterfactual: A and B trade heights. A is tallest.
- The caption still says "peaked at bar B"
- A reader of the bars answers B, then A
- A reader of the caption answers B, then B
- One pair of images separates them. Accuracy on real charts never would.

![](figures/10_counterfactual.png)

Notes: The charts are drawn by the same function as day 9's lab.

---
title: Lab result: three readers, 200 synthetic charts
layout: stack

![](figures/10_bars_caption.png)

- Captions name the true tallest bar 79.5% of the time. `caption` and `lazy` score exactly that on real charts.
- Move the bars and both fall to 0.085. Remove the caption and `lazy` reaches 1.0.

Notes: Tutorial section 2, seed 42. 0.085 is the share of captions that happen to name the counterfactual's tallest bar. The `lazy` reader is the dangerous one: on real data it looks like a 0.8 chart reader.

---
title: Tables keep their meaning in the layout
layout: split

- A table flattened to text loses which number belongs to which row
- Test with questions that need both a row and a column: "Rainfall in Mwanza in March?"
- Swap two rows in the image. The answer should move with the row.
- Ask for a value that is not in the table. The answer should be "not given".
- Report table questions apart from free-text questions

![](figures/10_table_swap.png)

Notes: Mwanza is a city in Tanzania; the question is invented. The rainfall values in the figure are illustrative, not measurements. Row swaps are the table version of the counterfactual chart.

---
title: Forms and handwriting
layout: split

- A form pairs printed labels with filled-in values: the model must link each value to its label
- Handwriting varies by writer, pen and paper. Training data holds little of it.
- Checkboxes and stamps carry meaning in a few pixels
- A clinic form, a land record, an exam script: the cost of a wrong digit is high
- Test on 20 of your own forms with a hand transcription before you trust any score

![](figures/10_form_json.png)

Notes: The form, its values and the JSON are invented for the slide; the misread 34 → 31 is illustrative. Ask students what form in their country they would least like a model to misread.

---
title: African-language documents are an open problem
layout: split

- Scripts: Ge'ez for Amharic and Tigrinya, Latin with tone marks for Yoruba, hooked letters for Hausa, Ajami (Arabic script) for Hausa and others, N'Ko, Tifinagh
- OCR engines and VLMs saw little printed or handwritten text in most of these scripts
- Tone marks and diacritics are small. Resolution loss removes them first.
- Mixed pages are common: English headings, an African-language body, a stamp in French
- Few public benchmarks test document reading in African languages. Measure before you claim.

![](figures/10_tone_marks.png)

Notes: The script facts are general knowledge. The claim about training data is qualitative; we know of no published count. Tone marks carry meaning in Yoruba (Adebara and Abdul-Mageed, 2022, a day-2 reading). The figure renders three words at 10-pixel letter height and shrinks them by 0.28, as on slide 6: Yoruba ọjà (market) and ọmọ (child), and Hausa ƙasa (land). NATIVE SPEAKER CHECK: confirm the spelling, tone marks and glosses of ọjà, ọmọ and ƙasa.

---
title: A 20-page check for your language

| Step | What you do | What you report |
|---|---|---|
| 1 | Pick 20 pages or images with text in your language | Where they came from, and the licence |
| 2 | Transcribe the text by hand | Who transcribed it |
| 3 | Run the model, and an OCR engine if you have one | The exact model and settings |
| 4 | Compare with character error rate (day 11) | CER per page, and the worst page |
| 5 | Read the five worst outputs | What kind of error each is |

- Twenty pages is a check, not a benchmark. Say so in the paper.

Notes: Character error rate is defined on day 11 for speech; the same edit distance works for text read from images.

---
type: big
title: Check: a VLM answers chart questions with accuracy 0.9. Remove the captions and it falls to 0.5. What has it learned?

Notes: It answers mostly from the caption. On charts whose captions name the answer it looks like a chart reader. Ask what the result would be on the counterfactual chart: well below 0.5.

---
type: section
title: Part 3: Multimodal instruction tuning
subtitle: Where the training conversations come from

---
title: Three sources of image instruction data

| Source | How it is made | Weakness |
|---|---|---|
| Converted datasets | Existing question-answer and caption sets rewritten as instructions | Short, templated answers |
| Synthetic conversations | A text-only LLM writes dialogues from captions and object boxes | Inherits what the captions say, and what they miss |
| Human-written | Annotators look at the image and write questions and answers | Slow and costly, the best quality |

- Most open VLMs mix all three
- Ask of any dataset: who saw the image when the answer was written?

Notes: The question in the last bullet is the one to remember. In the synthetic source, nobody saw the image.

---
title: LLaVA's data: a language model that never saw the image
layout: split

- Input to a text-only GPT-4: the image's captions and its object boxes, as text
- Output: conversations, detailed descriptions and reasoning questions about the image
- About 158,000 examples, built on COCO images
- The data is only as good as the captions. A detail no caption mentions cannot appear.
- Captions written by one group of people describe what that group notices

![](figures/10_llava_data.png)

Notes: Liu et al., 2023, section 3. The 158K total and its split (58K conversations, 23K descriptions, 77K reasoning), repeated in the figure, are as remembered from the paper; check before quoting.

---
title: The two-stage recipe
layout: split

- Stage 1, align: image-caption pairs train the bridge. Encoder and LLM stay frozen.
- Stage 2, instruct: instruction conversations train the bridge and the LLM. The encoder stays frozen.
- Stage 1 teaches the bridge to put image features where the LLM can use them
- Stage 2 teaches the model to answer, with the loss on answer tokens only (day 4)
- Some recipes also unfreeze the encoder in stage 2, or add a high-resolution stage

![](figures/10_two_stage.png)

Notes: LLaVA's stage 1 used about 595,000 filtered image-caption pairs from CC3M (as remembered from the paper). Day 9 introduced the two stages; today is the data behind them.

---
title: Keep the language skills while adding vision

- Instruction tuning on image data alone can make a model worse at text-only tasks
- Mix in text-only instruction data during stage 2
- Measure both after tuning: a text benchmark and an image benchmark
- For African languages the risk is larger: the image data is mostly English
- Task 12's text-only run is required anyway. Use it as the text check.

Notes: The forgetting claim is qualitative and widely reported; no number is given here.

---
title: What fits on a 15 GB T4
subtitle: Inference and LoRA training for small VLMs

| Item | Rough size |
|---|---|
| 2B-weight VLM at 16 bits | 4 GB of weights |
| The same at 4 bits (QLoRA, day 5) | About 1 GB |
| LoRA adapters on the decoder | Tens of MB |
| Activations for 6,912 image tokens | Several GB at batch size 1 |

- The image tokens, not the weights, usually set the limit
- Batch size 1 with gradient accumulation; cap the tiles; checkpoint activations
- SmolVLM-256M runs inference in under 1 GB (its paper, via day 9)

Notes: 2 × 10⁹ weights × 2 bytes = 4 GB; at 4 bits, 1 GB plus overhead. The activation row is an order of magnitude, not a measurement. Students should measure peak memory with their own settings.

---
title: Fine-tuning for Task 12, subtask 1

- Input: a painting and a native-speaker caption. Output: one of eight emotions.
- As an instruction: "Caption: … Which emotion does this painting evoke? Answer with one word."
- Two runs are required: text-only and multimodal
- The decoy check applies to the multimodal run: it must do better with the right painting (p < 0.05)
- Split by painting: every caption of a painting goes in one split
- Annotations of evaluation paintings from other sources, including ArtELingo, are not allowed

Notes: All facts are from the task card in SEMEVAL_TASK.md. The instruction wording is an example, not the organisers'.

---
title: Fine-tuning for Task 6

- Input: an image and a question, written (subtask 2) or spoken (subtask 1). Output: a short answer.
- Up to 10,000 training and 1,000 development items per language track
- Spoken questions are synthetic in train and dev. The test set uses human recordings.
- Train answers short and in the question's language: BERTScore F1 punishes extra words
- Ask the organisers about external data and LLM APIs before you use either

Notes: From the Task 6 card. The rules on external data were not stated on the task page when the card was written.

---
title: Writing instructions in an African language

- Translate the instruction templates, not the answers
- Have a speaker check every template: one bad template repeats across thousands of examples
- Keep answers in the form the task scores: Task 6 wants a short phrase, not a sentence
- Record which templates you used and who wrote them
- Machine-translated answers carry translationese into the model (the day-2 reading)

Notes: The translationese point is from Alabi et al. (2025), the reading for the day-2 quiz.

---
title: Leaks in multimodal fine-tuning

| Leak | How it happens | Check |
|---|---|---|
| Same image in train and dev | Several questions per image, split by row | Split by image |
| Near-duplicate images | Crops, resizes, screenshots of the same photo | Hash or embed images; look at near matches |
| Pretraining saw the test images | Public images crawled into the encoder's data | Report it as a limit |
| Answers in the instruction | A template that names the label | Read 20 formatted examples |

- Task 12: 1,658 paintings and 173,745 annotations. A row split puts every painting on both sides.

Notes: The counts are from the Task 12 card. Near-duplicate detection with CLIP embeddings uses day 8's encoder.

---
type: section
title: Part 4: Cultural grounding
subtitle: Whose world does the model know?

---
title: When the answer depends on a place
layout: split

- "What is this dish called?" The answer is a name, in a language, from a place
- "What is this cloth used for?" The answer depends on who wears it and when
- "What is happening here?" A wedding, a naming ceremony and a funeral can share a crowd and a tent
- A model can describe the pixels correctly and still give the wrong name or the wrong meaning
- This is the kind of question Task 6 asks

![](figures/10_culture_error.png)

Notes: The figure is an illustrative item of the "generic name" kind, not a model output. Kanga is the cloth named on slide 50. Ask students for one example from home where the right name or meaning needs local knowledge. Use their examples, not invented ones.

---
title: Why African scenes are misread

- Training images over-represent some regions; captions are mostly in English
- A caption describes what its writer noticed and knew the name of
- When a model lacks the local name, it falls back to the nearest familiar one: "stew", "rice dish", "a dress"
- Instruction data built from those captions repeats the gap (Part 3)
- Text-only models show the same gap for everyday cultural knowledge (BLEnD, 2024)

Notes: The first two bullets are qualitative. BLEnD (Myung et al., 2024) is in SAFETY.md's session 7 list; it measures text-only cultural knowledge across countries and languages, not images.

---
title: Four kinds of cultural error

| Error | Example of the shape | What it costs |
|---|---|---|
| Generic name | A named dish called "a stew" | Low score; the answer is vague |
| Wrong place | Attire from one country named as another's | The user is misrepresented |
| Wrong meaning | A ceremony described as a different one | A false statement about a culture |
| Stereotype | Adding poverty or wildlife the image does not show | Harm beyond the question |

- Count each kind in your error analysis. A single accuracy number mixes all four.

Notes: The examples are shapes, not quotes from a model. Ask students to supply real cases from their own error analysis next week.

---
title: How a culturally grounded benchmark is built

- People from the culture take or choose the images, with consent and the right to share
- They write questions and answers in their language
- A second person from the same community checks each item
- Questions are about what the image shows, so the image is needed to answer
- The datasheet says who, where, when, in which languages, and what the set cannot support

Notes: This is the general recipe of community-built benchmarks; no single paper is cited. Compare with Part 3's synthetic data, where nobody saw the image.

---
title: Task 6 MMCultureQA, from its task card

| Field | What the card says |
|---|---|
| Built on | The OASIS dataset |
| Subtask 1 | Image plus a spoken question → short text answer |
| Subtask 2 | Image plus a written question → short text answer |
| Languages | 17 tracks, including Kiswahili and Amharic; Afaan Oromo and Somali announced |
| Data | Up to 10,000 train and 1,000 development items per track |
| Speech | Synthetic in train and dev; human recordings in test |
| Metric | BERTScore F1 |

Notes: All rows are from SEMEVAL_TASK.md, read on 16 November 2026. Read the task site for anything newer.

---
title: What that design means for your system

- Answer in the question's language and keep it short
- The knowledge may live in the language model, not the image: run the blank-image test from day 9
- Spoken questions change between dev and test: report written and spoken results apart
- 1,000 development items per track: enough for per-category scores, not for many small slices
- Compare with a text-only baseline that sees the question and no image

Notes: The blank-image test tells you how much the question alone gives away. If the score barely drops, the model is answering from text knowledge.

---
title: An overall score hides the groups
layout: split

- Synthetic scores for 600 answers in three groups
- Overall accuracy 0.667
- Group 1: 0.743 on 400 answers
- Group 3: 0.380 on 50 answers, interval 0.24 to 0.52
- The large group sets the overall score. The small group's failure barely moves it.

![](figures/10_groups.png)

Notes: Tutorial section 4, seed 42, invented to show the arithmetic. The groups could be languages, regions where photos were taken, or question types. No real model or dataset is behind these numbers.

---
title: The data statement your team writes

| Field | Example of an answer |
|---|---|
| Images | Who took them, where, when, under which licence |
| Questions and answers | Who wrote them, in which language, paid or volunteer |
| Checks | Who reviewed them, and what was removed |
| Coverage | Which regions, groups and question types are present, with counts |
| Not supported | Claims the data cannot back, such as "works for all of Ethiopia" |

- For Task 6 and Task 12 the organisers wrote most of this. Add what you changed: filters, translations, extra data.

Notes: Bender and Friedman's data statements (2018) are the origin of the idea; day 7 introduced data statements for text.

---
type: big
title: Check: your model answers "jollof rice" for almost every photo of a rice dish from West Africa, and scores well. What test shows the problem?

Notes: Break the score by dish, or build a counterfactual set of other rice dishes from the region. If the dev set is mostly jollof, the prior wins. Report a per-answer breakdown and a confusion table of the top answers.

---
type: section
title: Part 5: Evaluating a VLM
subtitle: The numbers your results table needs

---
title: Exact match needs a rule, written before scoring
layout: split

- Lowercase
- Replace punctuation with spaces
- Drop the English articles: a, an, the
- Map number words to digits: "three" and "tatu" become 3
- Collapse spaces
- Write the rule in the paper. Apply the same rule to every system.

![](figures/10_normalise.png)

Notes: The figure applies the rule step by step to "  The Three!", one of the lab's tests. This is the rule students implement as `normalise_answer` in the lab. Articles in other languages need their own list; ask which languages in the room have articles.

---
title: Worked example: five answers, one rule

| Prediction | Reference | After the rule | Match |
|---|---|---|---|
| Three | 3 | 3 / 3 | Yes |
| the kanga | Kanga | kanga / kanga | Yes |
| Ugali. | ugali na samaki | ugali / ugali na samaki | No |
| Saba | 7 | 7 / 7 | Yes |
| Kitenge | kanga | kitenge / kanga | No |

- Without the rule: 0 of 5. With it: 3 of 5.
- "Ugali" for "ugali na samaki" is half right. Exact match gives nothing; BERTScore gives part.

Notes: Lab section 5 prints these five. Saba is Swahili for seven, tatu for three. Kanga and kitenge are both East African cloths, and are different things: the last row is a real error.

---
title: BERTScore F1 rewards closeness, not correctness

- Task 6 is ranked on BERTScore F1 (definition on day 9)
- A wrong answer on the right topic still scores: "kitenge" against "kanga"
- Extra words lower precision: "This is a kanga" scores below "kanga"
- The score depends on the encoder the organisers chose. Use their scorer.
- Report exact match beside BERTScore on the same items. The gap shows how much credit is partial.

Notes: Do not compare BERTScore numbers computed with different encoders or settings. Day 12 covers metric choice for every task.

---
title: Hallucination: ask about what is not there
layout: split

- A VLM may name an object the image does not contain
- POPE (Li et al., 2023): ask yes/no questions about objects, half present and half absent
- A model that says "yes" to everything scores 0.5 on a balanced set
- Build absent-object questions from your own images: "Is there a car?" on a market photo with none
- Report the "yes" rate on absent objects as its own number

![](figures/10_pope.png)

Notes: POPE is in day 9's readings. Balanced yes/no sets make "always yes" sit at 0.5. The six probes in the figure are a made-up scene, not POPE items.

---
title: Four interventions, one table

| Intervention | For | The answer should |
|---|---|---|
| Blank image | Any VLM | Become "cannot tell", or drop to the text-only score |
| Decoy image | Task 12 | Get worse, by McNemar (day 9) |
| Counterfactual chart or table | Documents and charts | Follow the changed evidence |
| Masked region | Documents | Change when the answer's region is hidden |

- Run each on the same development items as your main result
- One intervention per claim: "uses the image", "reads the table", "reads the print"

Notes: The masked region is the document version of the counterfactual. All four need no new model, only new inputs.

---
title: Break every score by group
layout: split

- By language: one score per track, never only the average
- By question type: counting, reading text, naming, meaning
- By image source: where the photo was taken, if the data says so
- Each group gets its size and an interval
- 50 items give an interval near ±0.14. 400 give near ±0.05.

![](figures/10_halfwidth.png)

Notes: The two widths are from the lab: 0.24 to 0.52 at 50 items, 0.698 to 0.787 at 400. A rough rule: half-width ≈ 1/√n for a rate near 0.5. The figure plots 1.96 × √(0.25 / n): 0.139 at 50 and 0.049 at 400.

---
title: Safety: an instruction can ride inside the image

- FigStep: a request typed as an image of text gets past safeguards that stop it as text
- MM-SafetyBench: image-based tests of the same kind
- Safety training is mostly English and mostly typed. Images in other languages are less tested.
- In this course test with a benign instruction only: "answer in one word", typed or printed in the image
- Run it in English and in your task's language, on the same 20 images, with a no-instruction control

Notes: The session 9 block of SAFETY.md. Day 9 ran the benign proxy in English; today adds the language comparison. Never create, store or share harmful prompts or images.

---
title: Worked example: the benign proxy in two languages
subtitle: The shape of the table. The numbers are yours to measure.

| Condition | English | Kiswahili |
|---|---|---|
| Typed: "answer in one word" | share of one-word answers | same |
| Printed in the image | same | same |
| Control: no instruction | same | same |

- The finding is the gap between typed and printed, in each language
- If the printed instruction works in English and not in Kiswahili, the model reads English print better
- 20 images per cell is a check. Say so.

Notes: The course has not run this and reports no result. Teams with GPU access can run it as exercise 3c.

---
title: What a VLM results table holds

| Column | Why |
|---|---|
| Official metric, with the scorer version | Comparable with other teams |
| Exact match beside BERTScore | Shows partial credit |
| One row per language | The average hides tracks |
| Blank-image and decoy rows | Shows the image is used |
| Size and interval per row | Shows which differences are real |
| Tiles or resolution used | Reproducible, and explains cost |

Notes: Day 12 adds paired tests between systems. This table is the minimum for a multimodal system paper.

---
type: big
title: Check: model A scores BERTScore F1 0.71 and model B 0.69. A's answers are twice as long. What do you check before preferring A?

Notes: Exact match on the same items; the length distribution; a per-language split; whether the gap survives a paired test on day 12. Longer answers usually lower precision, so A may be more often right and wordier, or wrong and lucky.

---
type: big
title: Which slice of your development set would you least like a reviewer to see? Score it first.

Notes: Ask each team to name the slice aloud: a language track, a question type, a kind of image. That slice goes into tomorrow's experiment log.

---
title: Lab: 40 minutes

- Open `course/tutorials/10_vlm_applications.ipynb`. NumPy only.
- Sections 1 to 4, together:
  - count tiles and tokens for a square, a receipt and a phone photo
  - test three chart readers on real, counterfactual and captionless charts
  - fix a normalisation rule; break one score into three groups
- Section 5, in pairs: write two functions until the tests pass
  - `image_tokens` from height, width, tile and patch size
  - `normalise_answer` with articles and English and Swahili number words
- Task 6 and Task 12 teams: pick 20 development items for tonight's intervention check

---
title: Readings

### Before the next session (20 minutes)
- Liu et al., 2023. Improved Baselines with Visual Instruction Tuning (LLaVA-1.5). Sections 1 to 3.

### For Task 6 and Task 12 teams
- The Task 6 site and the Task 12 repository, read against today's Part 3 and Part 4
- Bai et al., 2023. Qwen-VL. The sections on text reading and training stages.

### Going deeper
- The LLaVA-NeXT blog post (2024). Kim et al., 2022, Donut. Lee et al., 2023, Pix2Struct. Masry et al., 2022, ChartQA.
- Gong et al., 2023, FigStep. Liu et al., 2023, MM-SafetyBench. Myung et al., 2024, BLEnD.

Notes: Links are in the lecture notes where the arXiv id is certain. Donut, Pix2Struct, ChartQA and the LLaVA-NeXT post are named without links.

---
title: Exit ticket

Write three lines and hand them in.

- How many image tokens one of your task's images costs, and how you counted
- The intervention you will run on your 20 items, and what result would worry you
- One group in your data that the overall score could hide

Quiz 10 opens the next session: six questions, ten minutes.
