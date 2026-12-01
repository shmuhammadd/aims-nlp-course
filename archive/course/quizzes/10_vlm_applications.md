# Quiz 10 — Vision-language models II: documents, charts, culture and evaluation

[Course home](../../README.md) · [Lecture notes](../lectures/10_vlm_applications.md) · Sat at the start of day 11 · 10 minutes · 10 points · closed book

**1. (1 point)** An encoder takes 336 × 336 tiles cut into 14 × 14 patches. How many image tokens does a 672 × 672 image cost when tiled, with no global view?

- A. 576
- B. 1,152
- C. 2,304
- D. 4,608

**2. (1 point)** A chart model scores 0.88 when each chart has its caption and 0.97 when the caption is removed. What is the best reading?

- A. The captions are noisy and the model was partly following them.
- B. The model cannot read captions.
- C. The charts without captions were easier.
- D. Nothing: the difference is within noise for any test size.

**3. (1 point)** In LLaVA's synthetic instruction data, who or what looked at the image when the answers were written?

- A. The annotators who wrote the questions.
- B. The vision encoder of the model being trained.
- C. Nobody: a text-only model wrote the answers from captions and object boxes.
- D. GPT-4 with image input.

**4. (1 point)** Under the lecture's normalisation rule, does the prediction "The Tatu." match the reference "3"?

- A. Yes.
- B. No, because "the" is kept.
- C. No, because "Tatu" is capitalised.
- D. No, because number words are not changed.

**5. (3 points)** A Task 6 team reports these development scores on one track:

| Question type | Items | Exact match |
|---|---|---|
| Naming an object | 600 | 0.70 |
| Reading text in the image | 100 | 0.30 |
| Meaning of a custom or ceremony | 100 | 0.40 |

a. Compute the overall exact match. (1)
b. Which question type does the overall score hide most, and why? (1)
c. Give a rough 95% interval for the "reading text" row, and say what it lets you claim. (1)

**6. (3 points)** A model is asked "Which bar is tallest?" about a chart with the caption "Sales peaked in March." Describe two image or caption changes that test whether the model reads the bars (1 each), and say for each what answer a model that reads the bars should give (1 for both).
