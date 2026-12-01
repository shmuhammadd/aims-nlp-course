# Lecture 10 — instructor guide

Keep this file private if the cohort can see the repository. Change the numbers in quiz questions 1 and 5 and exercise 1 before reusing them for marks.

## Teaching the session

- Open with the receipt question (slide 2) and do the arithmetic on the board before showing slide 6: 336/1,200 = 0.28, and a 10-pixel letter becomes 2.8 pixels. Then the receipt row of slide 9: 4 × 3 × 576 = 6,912.
- Ask a Task 6 team and a Task 12 team which resolution their task needs. There is no right answer in advance; the point is that it is a choice to test on development data.
- Before slide 22, ask the class to predict the three readers on the counterfactual chart. Most predict that `lazy` will fall less than `caption`. They fall together, because `lazy` always has a caption to follow.
- On slide 29 stop at "who saw the image when the answer was written?" and let a student answer for LLaVA's data. The answer is nobody.
- Part 4 works best with the students' own examples. Ask for one dish, cloth or ceremony from home whose name or meaning a model might get wrong. Do not put words in their mouths, and do not invent examples on their behalf.
- Do the normalisation table (slide 50) by hand with the class before revealing the last column.
- The deck has 62 slides for 50 minutes. Dwell on 6, 9, 21–22, 29, 41, 50 and the three check slides. Skim 13, 24, 31 and 54.
- Common confusion: "tiling is free because each tile is small". Each tile costs the full 576 tokens.
- Common confusion: a high score with captions is read as chart reading. Slide 22 is the counter-example.
- Common confusion: BERTScore is read as correctness. "kitenge" against "kanga" scores well and is wrong.
- Keep harmful prompts and images out of the room. The safety slides use a benign instruction only.

### Facts to check before teaching

- The LLaVA-NeXT grid limit (672 × 672) and the global view come from the LLaVA team's blog post, as remembered. Check the current model card.
- LLaVA's 158,000 instruction examples and their split, and the 595,000 stage-1 pairs from CC3M, are as remembered from the paper. Check before quoting.
- Donut, Pix2Struct and ChartQA are described from their abstracts as remembered and named without links.
- The statement that VLMs saw little text in African scripts is qualitative. We know of no published count.

## Practical questions

**1.** The token count explains a resize that shrank the print below a patch, and a tile cap that forced that resize. It also explains a context that filled up before the question. It cannot explain a model that sees the print and still misreads it: a script it was not trained on, a wrong digit, or a total computed wrongly from correct numbers.

**2.** It answers mostly from the captions; on charts whose captions name the answer it looks like a chart reader. Confirm with the counterfactual chart: move the tallest bar and keep the caption. A model that reads the bars follows the new chart; this one keeps the caption's answer and drops well below 0.5.

**3.** One row per question type and per language, each with its item count and an interval; the blank-image score beside the real one; exact match beside BERTScore; and the spoken and written subtasks apart. With 1,000 development items split into several types, some rows will be too small to support a claim, and the paper should say so.

## Notebook

Solutions for the two stub cells are in [solutions/10_vlm_applications.py](solutions/10_vlm_applications.py). `python scripts/run_notebooks.py --only 10_vlm_applications` runs the notebook with those solutions in place of the stubs.

Reference outputs (seed 42):

- Section 1: square 336, 1 tile, 576 tokens, 0.07 of 8,192; receipt 1,200 × 800, 12 tiles, 6,912 tokens, 0.84; phone photo 4,032 × 3,024, 108 tiles, 62,208 tokens, 7.59. Letter height after shrinking: 2.8 pixels.
- Section 2: captions name the true tallest bar on 0.795 of 200 charts. Real chart with caption: bars 1.000, caption 0.795, lazy 0.795. Counterfactual chart with the same caption: 1.000, 0.085, 0.085. Real chart with no caption: 1.000, 0.000, 1.000.
- Section 3: `NUMBERS` has 20 entries; tatu and three both map to 3.
- Section 4: overall 0.667 on 600; group 1 0.743 on 400, interval 0.698 to 0.787; group 2 0.560 on 150, 0.480 to 0.640; group 3 0.380 on 50, 0.240 to 0.520; mean of group means 0.561.
- Section 5: exact match on the five pairs: True, True, False, True, False; 0.6.

## Exercise sheet

**Exercise 1.** a. Tiles: ⌈1,600/448⌉ × ⌈900/448⌉ = 4 × 3 = 12. Tokens per tile: (448/14)² = 32² = 1,024. Total 12,288; with a global view 13,312. Shrunk: 12 × 448/1,600 = 3.36 pixels (1 point). b. "orange kitenge" matches; "nne" becomes 4 and matches; "market" against "market place" does not; "two" and "mbili" both become 2 and match. Exact match 3/4 = 0.75 (1 point).

**Exercise 2.** With a caption naming another bar on every item: bars 1.0, caption_reader 0.0, lazy 0.0. Full marks need the four-row table, both assertions, and number words in a third language checked by a named speaker. Do not mark the spellings of a language you do not read; mark that a checker is named.

**Exercise 3.** Task teams: mark the design (items chosen before outputs were seen, same items in both conditions), the numbers (two scores, b, c, p), and the honesty of the conclusion: at n = 20 few discordant rows are possible, so a non-significant p says little. The token counts should come from the team's own processor. Other teams: `lazy` on real charts tracks the caption accuracy (about 0.5, 0.8, 0.95); on counterfactual charts it stays low at every accuracy. Against `bars`, which is right on every counterfactual item, `lazy` is wrong on most of them, so b is close to n and c close to 0. The exact one-sided p is about 1/2ⁿ when c = 0, so five or six counterfactual items already reach p < 0.05; caption accuracy hardly matters because the counterfactual makes the caption wrong whatever its original accuracy.

Marking anchors. Derivation (2): result 1, working 1. Implementation (4): working code 2, tests 1, reproducible run 1. Investigation (4): controlled design 1, measured results 1, explanation 1, limitation 1.

## Quiz 10 key

1. C: 2 × 2 tiles × 576 = 2,304. 2. A. 3. C. 4. A: punctuation goes, "the" is dropped, "tatu" becomes 3.

5. a. (600 × 0.70 + 100 × 0.30 + 100 × 0.40)/800 = (420 + 30 + 40)/800 = 0.6125 (1). b. Reading text: the lowest score, on one eighth of the items, so it moves the overall score least (1). c. About 0.30 ± 1/√100 = 0.20 to 0.40. It supports "clearly below the naming questions", not a precise rate or a fine comparison with the custom questions, whose interval overlaps (1).

6. Any two, 1 each: move the tallest bar and keep the caption (a bar reader names the new tallest bar); keep the chart and change the caption to name another month (a bar reader keeps its answer); remove the caption (a bar reader keeps its answer); mask the bars (a bar reader should say it cannot tell). 1 for stating the expected answer for both.
