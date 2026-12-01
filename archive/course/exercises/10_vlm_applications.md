# Exercise sheet 10 — Vision-language models II: documents, charts, culture and evaluation

[Course home](../../README.md) · [Lecture notes](../lectures/10_vlm_applications.md) · [Notebook](../tutorials/10_vlm_applications.ipynb)

Budget: 45–60 minutes. This sheet is worth 10 points. Submit your working, your changed notebook, the numbers you measured and 150–250 words on what they show. The optional model extension is not needed for full marks.

## 1. Derive (2 points)

a. An encoder takes tiles of 448 × 448 pixels and patches of 14 × 14. A scanned page is 1,600 × 900 pixels. How many tiles and image tokens does it cost, without and with one global view? If the page were shrunk to a single 448 square instead, how tall would a 12-pixel letter become?

b. Apply the lecture's normalisation rule to each pair and give the exact-match score over the four pairs: ("An orange kitenge", "orange kitenge"), ("Nne!", "4"), ("The market.", "market place"), ("two", "mbili").

## 2. Implement (4 points)

In section 2 of notebook 10:

- Add the fourth condition from the lecture: the real chart with a caption that names a bar other than the tallest one, for every item. Report all three readers on all four conditions in one table.
- Add an assertion that `bars` scores 1.0 on every condition, and one that `caption_reader` scores 0 on the new condition.
- In section 3, extend `NUMBERS` with the number words one to ten in a language you speak other than English or Swahili. Add two tests of `normalise_answer` that use them. Say who checked the spellings.

## 3. Investigate (4 points)

**Task 6 and Task 12 teams.** Pick 20 development items before you look at any outputs. Run your current system on each item twice: with the real image and with an intervention (Task 6: a blank image; Task 12: the decoy painting, another item's painting with the same caption). Report accuracy or BERTScore F1 for each condition, the discordant counts b and c, and the one-sided McNemar p-value from day 9's `decoy_test`. Then print the processor's tiles and tokens for five of your images. Say what the result does and does not show at n = 20.

**Other teams.** Use the notebook's synthetic charts. Set the caption accuracy to 0.5, 0.8 and 0.95 and report `lazy` on real and counterfactual charts at each. Then find the smallest number of counterfactual items for which `decoy_test` separates `lazy` from `bars` at p < 0.05, and explain why the answer barely depends on caption accuracy.

## Submission checklist

- Seed, NumPy version and every changed setting are recorded.
- Each number in your write-up appears in a notebook output.
- You say which results are measured and which are your explanation.
- Collaboration and any AI assistance are disclosed. You can explain every line you submit.
