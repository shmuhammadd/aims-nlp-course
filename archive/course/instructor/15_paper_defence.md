# Lecture 15 — instructor guide

Keep this file private if the cohort can see the repository. Change the numbers in exercise 1 and in the concept check before reusing them for marks.

## Teaching the session

- Pair the teams for review before class, across tasks where you can. A reader who does not know the task finds the holes in the task description. Ask each team to bring a printed or shared draft, its `experiment_log.md` and its five talk slides.
- Announce the order of talks before class, and which teams present in the 55–95 block. With more than five teams, run the rest as a poster rotation or in the final independent-work period, as PROJECT.md sets out.
- Keep the slides to 20 minutes. Let the section table and the results-table slide stand as references; spend the time on the two paragraph slides, the bootstrap-by-hand row and the examiners' questions.
- Write the four moves on the board (comparison, size, mechanism, alternative) and leave them up for the whole session. They are the paragraph, the review and the talk.
- Show the "before" paragraph and ask the class for its faults before revealing the bullets. Say that it is invented and that the two scores in the "after" version are the organisers' baselines.
- Do one bootstrap resample on the board with the eight-item example: row 3 of the table. Students who compute one resample by hand stop averaging per-item scores.
- Run the 20-minute exchange to the clock. Collect each team's three revisions before the break: the reviewer's "claim that needs evidence" is the best defence question.
- Put the five-row timing table on the board and leave it up during the talks. Stop every talk at 6:00.
- Session 15 has no quiz. The concept check replaces it, in the last 25 minutes. Use CONCEPT_CHECK.md with the numbers changed; the key is in [concept_check_key.md](concept_check_key.md). Collect the reference sheets with the scripts, and the exit ticket on the back.
- Common confusion: an interval that contains zero is read as "the systems are equal". The interval −0.045 to +0.014 allows B to be 4.5 points worse. The closing question is there for this.
- Common confusion: students resample each system separately. The grey histogram shows the cost.
- Common confusion: McNemar is applied to macro-F1. It tests paired right-or-wrong outcomes.
- Common confusion: a development score is described as "our shared-task result". Ask for the split after every number.
- Common confusion: passing a removal ablation is taken as proof that the input is used. The decoy column on the checks slide is there for this.
- If a team has no full draft, they review as normal and present what they have. Record it; the milestone is the exchange and the defence.

## Marking the defence

The defence carries 5 of the capstone's 100 points ("Presentation and individual understanding" in PROJECT.md). A suggested split:

- **Talk (2).** One result with metric, split and interval; one failure with a count; one next experiment. Deduct one point for a number with no split, or for running past six minutes.
- **Individual answers (2).** Each member answers at least one question alone. Full marks for a correct answer, or for "I do not know" followed by the check that would settle it. No marks for a guess presented as fact.
- **Contributions (1).** What each member says they did matches `contributions.md` and the repository history.

Ask the quietest member first. Ask each member one of: "Which split is that number from?", "What would change your conclusion?", "Explain this line of your config", "What did the ablation hold fixed?". Mark each member separately when the answers differ. A careful negative result can earn full marks. Rank, model size and paper acceptance earn nothing here.

Assess the paper, evaluation and package afterwards under the full rubric in PROJECT.md. If official evaluation has not opened, assess readiness and development evidence under the same rubric.

## Peer review

Mark the written review as complete or incomplete: five parts present, 300–500 words, at least two numbers traced to the log. Read the three prioritised revisions of each review before the talks; they make good questions.

## Practical questions

**1.** May say: "B scored 0.014 lower than A on the development set (95% paired interval −0.045 to +0.014); the two are not separated." May not say: "adding the image hurts", or "A and B perform equally", since the interval allows a gap of 0.045.

**2.** Resample paintings, and take all the annotations of each drawn painting. Annotations of one painting are correlated, so the interval usually gets wider. An item-level interval would be too narrow.

**3.** A decoy swap: keep the question wording and replace the image, audio or document with another item's. A system that uses the input changes its answer. Removal and the decoy, on the same items, complete the picture; removal alone can be passed by abstaining.

## Notebook

Solutions for the two stub cells are in [solutions/15_paper_defence.py](solutions/15_paper_defence.py). `python scripts/run_notebooks.py --only 15_paper_defence` runs the notebook with those solutions in place of the stubs.

Reference outputs (seed 42): both right 783, both wrong 537, only A right 351, only B right 329; macro-F1 0.549 (A) and 0.535 (B), accuracy 0.567 and 0.556; halves of A 0.556 and 0.542; paired interval −0.045 to +0.014 (width 0.059), unpaired −0.050 to +0.023 (width 0.074); B beats A in 14.5% of resamples; decoy macro-F1 0.519, b = 70, c = 39, p = 0.0019, labels unchanged 0.924; 888 errors, top pair amusement → excitement 138, top five pairs 504 (56.8%); `paired_bootstrap` with seed 0 gives −0.042 to +0.015 for macro-F1 and −0.035 to +0.014 for accuracy; `selective_scores` on the toy list gives coverage 0.750, selective accuracy 0.778, overall accuracy 0.583.

The discussion cell repeats practical questions 1 and 2. Its third question: selective accuracy alone hides the three abstentions, so a system could raise it by refusing every hard item; report coverage beside it, and choose the abstention threshold on the development split.

## Exercise sheet

**Exercise 1.** a. A: class 1 has TP 2, FP 1, FN 1, so F1 = 4/6 = 0.667; class 0 has TP 4, FP 1, FN 1, so F1 = 8/10 = 0.800; macro-F1 0.733; accuracy 6/8 = 0.75. B: class 1 has TP 3, FP 2, FN 0, so 6/8 = 0.750; class 0 has TP 3, FP 0, FN 2, so 6/8 = 0.750; macro-F1 0.750; accuracy 0.75. Equal accuracy, B − A = +0.017 in macro-F1. The draw has gold 1 1 1 0 0 0 0 0. A predicts 1 1 1 0 0 0 0 0, macro-F1 1.000. B predicts 1 1 1 1 1 0 0 0, macro-F1 0.750. B − A = −0.250, the opposite sign to the full set. b. Coverage 8/12 = 0.667; selective accuracy 6/8 = 0.75; overall accuracy 6/12 = 0.5. One point for each part.

**Exercise 2.** Reference values with the stated seeds: per-language macro-F1 for A 0.554, 0.576, 0.541, 0.523 and for B 0.535, 0.511, 0.543, 0.543 (506, 500, 476 and 518 items); averaged scores 0.548 and 0.533; stratified interval for B − A about −0.045 to +0.015 when the indices are drawn with `rng.choice(group, len(group))` per language in order. Accept any interval within 0.01 of these ends. Two points for working code, one for the assertion, one for a run that reproduces. Good answers note that the per-language scores swing by up to 0.065 between the systems on about 500 items each, which is the same noise seen at a smaller size.

**Exercise 3.** One point for a review with all five parts, 300–500 words and two numbers traced to the log. One point for an interval from 1,000 paired resamples on identical items, with the resampled unit named. One point for three questions with answers, one naming a result that would change the conclusion. One point for numbers that appear in an output or a log. A team using the synthetic data scores at most 3.

Marking anchors. Derivation (2): result 1, working 1. Implementation (4): working code 2, test 1, reproducible run 1. Investigation (4): controlled design 1, measured results 1, explanation 1, limitation 1. Give no marks for numbers that do not appear in an output or a log.
