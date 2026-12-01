# Lecture 04 — instructor guide

Keep this file private if the cohort can see the repository. Change the numbers in quiz question 5 and exercise 1 before reusing them for marks.

## Teaching the session

- Open with the base-model question and take answers for a minute. Do not resolve it; slide 6 does.
- The deck has 60 slides for about 50 minutes of talk. Dwell on slides 7–8 (emergence), 14 (the metric caveat), 19 and 21 (order and choosing on development data), 25 (invalid replies), 28 (the worked chain of thought), 39, 41 and 43 (FLAN and where instruction data comes from) and 48 (labels on the board). Skim the dataset table (42) and the model table (44).
- Ask the class to predict the pink curve on slide 19 before showing it.
- Do the labels on slide 48 on the board: write the eight IDs, then ask which positions carry loss.
- Common confusion: "emergent" is read as "mysterious". It is a statement about a curve against model size, and the curve depends on the metric.
- Common confusion: few-shot prompting is taken to "train" the model. No weight changes; close the prompt and nothing remains.
- Common confusion: "response-only" is read as "remove the prompt". The prompt stays in the input; only its labels are masked.
- Common confusion: a prompt is treated as free of tuning. Any prompt chosen by looking at scores has been tuned on that data.
- The toy in-context classifier has recency built in by hand. Say so once. It shows what the bias does to a score. It is no evidence that a given model has the bias.
- Slide 6 is a schematic, not a logged output. If the room has a GPU, run a base and an instruct checkpoint of one small model on the same question in office hours.

## Practical questions

**1.** Very little about the prompt. Few-shot gains grow with model size, so the small model may not use in-context examples well. To learn about the prompt, change the prompt on the same model. Report the model with every prompt result.

**2.** No. The model needs the prompt as context. Keep the tokens and set their labels to −100.

**3.** Report the test score of the chosen ordering, once, and say that 24 orderings were tried on 40 development items. Expect the test score to be lower: in the lab it is 0.708. One development item is 2.5 points.

## Notebook

Solutions for the two stub cells are in [solutions/04_posttraining_1.py](solutions/04_posttraining_1.py). `python scripts/run_notebooks.py --only 04_posttraining_1` runs the notebook with those solutions in place of the stubs.

Reference outputs (seed 42):

- Section 1: $\gamma=1$ gives 0.733 for all 24 orderings, share answered +1 0.314; $\gamma=0.5$ gives minimum 0.497, mean 0.584, maximum 0.713, with the share answered +1 between 0.000 and 0.999.
- Section 2: the ordering chosen on development data is (0, 2, 3, 1), labels +1, −1, −1, +1, development accuracy 0.775 and test accuracy 0.708 against a test mean of 0.584. The worst ordering is (2, 3, 0, 1), labels −1, −1, +1, +1, accuracy 0.497.
- Section 3: six fixed orders score 0.503, 0.577, 0.524, 0.552, 0.497 and 0.625; lowest 0.497, highest 0.625, mean 0.546.
- Section 4: labels `[-100 -100 -100 20 21 2 -100 -100]`.
- Your turn A prints supervised positions `[3 5 2]`; B prints lowest 0.497, highest 0.625, mean 0.546, range 0.127.

These numbers differ from the old day-5 notebook (0.714, 0.483–0.795) because that notebook drew the adapter task from the same generator first. Slide 19 and the figure use the numbers above.

## Exercise sheet

**Exercise 1.** a. Scored as wrong: 120/200 = 0.60. Dropped: 120/170 = 0.706. Report 0.60, with the invalid rate, 15%, beside it. b. Labels `[-100, -100, -100, -100, -100, 30, 31, 32, 2, -100, -100]`; four positions carry loss: the three response tokens and the end token. One point for each part.

**Exercise 2.** Reference, test accuracy over 24 orders:

| $\gamma$ | Lowest | Mean | Highest |
|---|---|---|---|
| 1 | 0.733 | 0.733 | 0.733 |
| 0.8 | 0.567 | 0.697 | 0.778 |
| 0.5 | 0.497 | 0.584 | 0.713 |
| 0.2 | 0.496 | 0.512 | 0.584 |

For $\gamma=0.5$ the three best orders are (1, 3, 2, 0) at 0.713 and (0, 2, 3, 1) at 0.708, both labelled +1, −1, −1, +1, and (3, 1, 2, 0) at 0.701, labelled −1, +1, −1, +1. The three worst are (2, 3, 0, 1) and (3, 2, 0, 1), labelled −1, −1, +1, +1, and (0, 1, 2, 3), labelled +1, +1, −1, −1, all near 0.50. Pattern: the worst orders end with two demonstrations of the same label; the best end with mixed labels. The spread shrinks to zero as $\gamma$ rises to 1. Full marks need the table from the student's own run, the pattern, and the assertion.

**Exercise 3.** Look for: a closed label list from the task card; demonstrations from the training split, not development or test; a parsing rule written before any run; invalid replies scored as wrong and their rate reported; the same 50 items in every row; at least four orders and the spread; the model name and size. A team that chose the order by its score on the same 50 items and reports that score as its result has tuned on the evaluation set: at most 2 of 4.

Marking anchors. Derivation (2): one per part. Implementation (4): table 2, pattern 1, assertion 1. Investigation (4): prompts and parsing rule 1, measured table 2, the order choice explained 1. Give no marks for numbers that do not appear in an output.

## Quiz 4 key

1. B. 2. C. 3. A. 4. B.

5. a. Lowest 0.52, highest 0.66, mean $(0.52+0.55+0.58+0.60+0.61+0.66)/6 = 3.52/6 = 0.587$. b. It is the best of six noisy scores, chosen on the same items it is reported on, so it is biased upwards. c. Choose the order on development data, report the test score of that one order, and report the spread over orders (0.52 to 0.66 here) and how many orders were tried.

6. a. Any two, one point each: the model copies the generator's errors and weaknesses in Hausa; examples sound alike, so the tuned model overfits one style; the generator's terms of use may restrict training or release; nobody checked that the Hausa is correct. b. What a worse or harmful answer looks like: there is no negative example, so it cannot learn a preference between answers or reliable refusals. Day 6 trains on preference pairs.
