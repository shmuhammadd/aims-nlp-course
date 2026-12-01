type: title
title: Paper clinic, peer review and defence
subtitle: Day 15 · Week 3
footer: Shamsuddeen Hassan Muhammad and Idris Abdulmumin | AIMS 2026

---
type: big
title: Who will read your system paper, and what do they want from it?

Notes: Take answers for one minute. Three readers: the task organisers, who summarise every system in the overview paper; a reviewer, who is usually another participant; and next year's teams, who want to know what to try and what to skip. All three want the method, the numbers and the split they came from. None of them wants a history of the Transformer.

---
title: The last day has four parts
subtitle: Bring your draft, your `experiment_log.md` and your five talk slides

| Minutes | What happens | Who |
|---|---|---|
| 0–10 | Quiz 14: retrieval, tools and efficiency | Everyone, alone |
| 10–30 | The paper, the review, the defence: 20 minutes of slides | Everyone |
| 30–50 | Peer-review exchange on the drafts in the room | Paired teams |
| 55–95 | Talks: six minutes, then two of questions | Five teams; the others do notebook 15 |
| 95–120 | Concept check: 25 minutes, 20 points | Everyone, alone |

- The revised paper, the package and the response to your review go in tonight
- The capstone is 45% of the grade. The concept check is 10%.

Notes: With more than five teams, the remaining teams present in a poster rotation or in the final independent-work period, as PROJECT.md sets out. Announce the order before class. Session 15 has no quiz of its own; the concept check takes its place.

---
type: section
title: Part 1: The paper
subtitle: Each section has one job

---
title: Each section answers one question
subtitle: Section names from the official SemEval system-paper guide

| Section | The reader asks | You show |
|---|---|---|
| Abstract | Should I read this? | Task, approach, one finding, one limit |
| Introduction | What did you try and learn? | Task and languages, strategy, main result, code link |
| Background | What goes in and out? | One input and output example, data sizes, your track |
| System overview | Could I rebuild it? | Baseline, your change, extra resources |
| Experimental setup | Could I rerun it? | Split use, tuning, seeds, versions, metric |
| Results | What works, and where does it fail? | Main score, ablations, error analysis |
| Conclusion | What is still open? | Limits and the next experiment |

Notes: The guide is at semeval.github.io/system-paper-template.html. It says the paper must stand on its own and that the system overview is usually the longest section. It also says a citation is enough for a widely used model: do not re-derive attention. A best-paper award goes to system papers with strong analysis.

---
title: The system overview is usually the longest section
subtitle: What the SemEval guide says about length and focus
layout: split

- The paper must stand on its own. Do not assume the reader knows the task.
- A citation is enough for a widely used model. Do not re-derive attention.
- Example, five pages: system 1.5, results 1.25, setup 0.75, introduction 0.5, background 0.5, abstract and conclusion 0.25 each
- Spend the saved space on analysis. The best-paper award goes to strong analysis.

![](figures/15_page_map.png)

Notes: The page budget is illustrative, not a rule from the guide. It sums to five pages, inside the course target of 4 to 6 pages of main text. The other three lines come from the guide at semeval.github.io/system-paper-template.html.

---
title: The title names the team, the task and the method

### Pattern
**Team at SemEval-2027 Task N: what you did**

| | Title |
|---|---|
| Weak | Emotion Recognition with Transformers |
| Weak | Our Submission to the ArtEmotion Shared Task |
| Better | TeamName at SemEval-2027 Task 12: Late Fusion of XLM-R and ViT for Emotion in Paintings |

- Use the official ACL style files: `acl.sty` and the LaTeX template
- Course target: 4 to 6 pages of main text. Check the SemEval-2027 call for the real limit.
- Hand in the PDF and the editable source

Notes: The "better" title is an invented pattern, built from the organisers' baseline design (XLM-R plus ViT with concatenation). The style files are at github.com/acl-org/acl-style-files. Check the SemEval-2027 paper call for the page limit and for review or final mode.

---
title: An abstract written this week has no rank to report

Four sentences, in this order:

- **Task and track.** SemEval-2027 Task 12, subtask 1, Hausa, Yoruba and Swahili.
- **Approach.** What you built, in one clause a stranger could repeat.
- **Finding.** Your strongest measured result, with metric and split: "macro-F1 0.61 on development".
- **Limit.** One thing the evidence does not cover: one seed, three of 28 languages.

Evaluation runs 10 to 31 January 2027. Until scores are released, the abstract reports development results and says so. Add the rank in February, beside the finding and not in place of it.

Notes: The 0.61 is a placeholder to show the form, not a result. The SemEval guide asks for the rank and for what you discovered. An abstract whose only finding is "we ranked 7th" tells next year's team nothing they can use.

---
title: Four faults in student system papers

| Fault | What the reader sees | Fix |
|---|---|---|
| Rank-only abstract | "We placed 7th of 30" | State the method and one measured finding |
| Generic background | A page on attention and BERT | Cite it in one line. Spend the page on your system. |
| Unlabelled splits | "F1 = 0.61" | Name the metric, split, track and language in every caption |
| Numbers with no run | A score nobody can trace | Each number has a run ID in `experiment_log.md` |

- Mark your own draft now: one tick per fault you find

Notes: Give two minutes for the marking. Most drafts have at least two. The fourth fault is the serious one: a reviewer who cannot trace one number stops trusting the others.

---
title: One table becomes one paragraph in four moves

| Move | The sentence says |
|---|---|
| 1. Comparison | Which two rows, on which split, with which metric |
| 2. Size | The difference and its interval |
| 3. Mechanism | One reason the change could cause the difference |
| 4. Alternative | One other explanation, and the experiment that would rule it out |

- Move 4 is where reviewers look first
- The six-minute talk is the same four moves, spoken

Notes: Write the four words on the board and leave them there for the whole session. The next three slides apply them to one invented paragraph.

---
title: Move 2 decides how much of move 3 you may write
subtitle: Check the interval before you explain anything
layout: split

- If the interval contains zero, say the systems are not separated. Do not explain a gap you have not shown; name what the next run would test.
- Example: B − A = −0.014, interval −0.045 to +0.014. Write "not separated".
- Example: +0.030, interval +0.010 to +0.050. Zero is outside, so go on to a mechanism and an alternative.

![](figures/15_four_moves.png)

Notes: The first example is notebook 15's result. The second is invented to show the other branch.

---
title: Before: no claim a reader can check
subtitle: Invented teaching example for a Task 12 system
layout: split

"Our multimodal system achieves strong performance on the task. Adding visual features clearly shows that images are important for emotion recognition in art. Table 2 shows the results. The model struggles with some emotions."

- Which systems are compared? On which split?
- "Strong" and "clearly" stand where the numbers should be
- The table is announced and never read
- "Some emotions": which, and how often?

![](figures/15_claim_link.png)

Notes: Ask the class to find the faults before you reveal the bullets. Nobody wrote this paragraph. It is assembled from sentences that appear in many first drafts. The picture previews the next slide: there, each number leads to a table row, a run ID in `experiment_log.md` and a predictions file.

---
title: After: the same result in four moves
subtitle: Invented example. The two scores are the organisers' published baselines.

"On development data, the multimodal run (XLM-R plus ViT, concatenated) scored macro-F1 0.535 against 0.550 for the text-only run (Table 2). The difference is −0.015, with a 95% paired-bootstrap interval of −0.045 to +0.014, so the two runs are not separated. Two questions stay open: whether the caption already carries what the annotator felt, and whether the fusion layer was under-tuned, since both runs used one learning rate and one seed. Table 3 repeats the comparison with three seeds."

- Comparison, size, and the open questions in place of a mechanism: the interval contains zero

Notes: The scores 0.535 and 0.550 are the organisers' subtask 1 baselines from the task card. The split label, the mechanism and the tuning details are invented for teaching. The interval is from notebook 15, whose synthetic predictions score 0.549 and 0.535.

---
title: The table keeps development and official scores apart
subtitle: Rows printed by notebook 15 from synthetic predictions

| System | Split | Metric | Score | Diff. to A [95% CI] | Runs |
|---|---|---|---|---|---|
| A: text-only | dev | macro-F1 | 0.549 | n/a | 1 run, seed 42 |
| B: multimodal | dev | macro-F1 | 0.535 | −0.014 [−0.045, +0.014] | 1 run, seed 42 |
| B: multimodal | official test | macro-F1 | pending | n/a | frozen config |

- Every row names its split. The official row says "pending" until scores are released.
- Anything you run after submitting goes in a separate, labelled table
- Print the rows from code. Do not type scores into LaTeX.

Notes: The template in SEMEVAL_PAPER.md has two more columns, for resource use and status. A missing official score is "pending", never zero and never a development number.

---
title: Per-system intervals overlap; the paired difference decides
subtitle: The two development rows as dots and whiskers
layout: split

- All development rows use the same items, so the systems can be compared item by item
- A: 0.549 [0.522, 0.574]. B: 0.535 [0.508, 0.559]. Each from 1,000 resamples.
- Overlapping bars settle nothing on their own
- The paired difference, −0.014 [−0.045, +0.014], contains zero: not separated

![](figures/15_dot_whisker.png)

Notes: Synthetic predictions from notebook 15, seed 42. The paired interval is the notebook's. The two per-system intervals are computed in the slide figures script with the same 2,000 items; the notebook does not print them. Two intervals can overlap while the paired difference excludes zero, so report the paired one.

---
title: Macro-F1 has no per-item score to average

$$
F_1^{(k)} = \frac{2\,TP_k}{2\,TP_k + FP_k + FN_k} \qquad \mathrm{macro\ F_1} = \frac{1}{K}\sum_{k=1}^{K} F_1^{(k)}
$$

Eight items, gold 1 1 1 1 0 0 0 0.

| System | Predictions | F1, class 1 | F1, class 0 | Macro-F1 |
|---|---|---|---|---|
| A | 1 1 1 0 0 0 0 1 | 6/8 = 0.750 | 6/8 = 0.750 | 0.750 |
| B | 1 1 0 0 0 0 0 0 | 4/6 = 0.667 | 8/10 = 0.800 | 0.733 |

Notes: Do system B on the board before the next slide. Task 12 ranks macro-F1 per language and then averaged; Task 9 ranks micro-F1.

---
title: Both systems get 6 of 8 right; macro-F1 tells them apart
subtitle: System B worked through
layout: split

- B, class 1: TP 2, FP 0, FN 2. F1 = 4/6 = 0.667.
- B, class 0: TP 4, FP 2, FN 0. F1 = 8/10 = 0.800.
- Both systems get 6 of 8 right. Accuracy ties and macro-F1 does not.
- An interval for macro-F1 must recompute the whole metric on each resample

![](figures/15_f1_grids.png)

Notes: The grids are the confusion matrices of the eight items, computed in the figures script. A makes one error of each kind. B never predicts class 1 wrongly but misses two class-1 items.

---
title: Paired bootstrap by hand: three resamples

Draw eight item numbers with replacement. Score **both** systems on that draw.

| Items drawn | Macro-F1 A | Macro-F1 B | B − A |
|---|---|---|---|
| All eight, once each | 0.750 | 0.733 | −0.017 |
| 1 1 3 4 4 6 7 8 | 0.619 | 0.619 | 0.000 |
| 2 3 3 4 5 5 7 8 | 0.750 | 0.564 | −0.186 |
| 1 2 3 4 4 4 6 8 | 0.467 | 0.500 | +0.033 |

- Repeat 1,000 times. Sort the differences. The 25th and 975th values are the 95% interval.
- Paired means one draw for both systems. Hard items then hurt both.
- Eight items give a useless interval. The method is the same at 2,000.

Notes: Work the third row with the class. Gold is 1 1 1 1 0 0 0 0. System B on that draw predicts 1 0 0 0 0 0 0 0: class 1 has TP 1 and FN 3, so 2/5; class 0 has TP 4 and FP 3, so 8/11. The mean is 0.564. The method is in Koehn 2004 and Berg-Kirkpatrick et al. 2012.

---
title: On 2,000 items a 0.014 gap is inside the noise
subtitle: Notebook result: 1,000 resamples of two synthetic systems
layout: stack

![](figures/15_bootstrap_hist.png)

- Paired interval −0.045 to +0.014. It contains zero, so the paper says "not separated".

Notes: Tutorial 15, seed 42. In the toy, B was built to be right about one point more often than A, and it measured 0.014 lower. A paragraph explaining why "the image hurts" would explain noise. The grey histogram is the unpaired mistake: its interval is 0.074 wide against 0.059. Four times the items roughly halves the width.

---
title: McNemar counts only the disagreements
layout: split

- b = items right only under condition 1. c = items right only under condition 2.
- If the conditions were equal, each disagreement would be a fair coin flip

$$
p = \sum_{k=b}^{b+c} \binom{b+c}{k} \left(\frac{1}{2}\right)^{b+c}
$$

- By hand, b = 7 and c = 1: p = (8 + 1) / 256 = 0.035
- Task 12 uses this test. A multimodal run must beat its own decoy-image run at p < 0.05.
- Notebook: b = 70, c = 39 gives p = 0.0019. The run passes.

![](figures/15_mcnemar.png)

Notes: One-sided, exact. C(8,7) = 8 and C(8,8) = 1. The bars are the binomial distribution of b when b + c = 8; the pink bars are the p-value. McNemar suits accuracy on paired items. For a difference in macro-F1 use the bootstrap. Dror et al. 2018 has a table of which test fits which metric.

---
title: Error analysis is a table with counts
layout: split

- Ten pasted examples show that errors exist
- A table shows where they are
  - choose categories: confusion pair, language, caption length
  - count every development error into one category
  - then read ten examples from the largest row
- Notebook: awe and contentment make up 26% of system B's 888 errors
- Ask a speaker of the language to read the ten. Is the system wrong, or the label?

![](figures/15_confusions.png)

Notes: Synthetic errors from tutorial 15. The confusions were built in, so the figure shows the form of the analysis and nothing about paintings. PROJECT.md asks for at least ten inspected errors. The SemEval guide suggests a confusion matrix or hand-tagging a small sample.

---
type: section
title: Part 2: Peer review
subtitle: Read a draft the way a stranger will

---
title: A review has five parts

| Part | What you write |
|---|---|
| A supported claim | Quote it. Name the table row that supports it. |
| A claim that needs evidence | Quote it. Say what run or number is missing. |
| A reproducibility gap | The first thing you could not rerun: seed, split, version, prompt |
| A results or error-analysis issue | A split label, an interval, an uncounted error category |
| Three revisions, in order | The most useful change first |

- Check every number you quote against the authors' `experiment_log.md`
- Review the paper. Say "the draft does not state", not "you forgot".
- Leave the grammar alone unless it hides the meaning

Notes: The five parts are the exchange in SEMEVAL_PAPER.md. The supported claim comes first because it tells the authors what to keep. In the room the review is five short paragraphs; the 300-to-500-word version is due tonight.

---
title: Answer every point: changed, or kept and why

| Reviewer wrote | Authors answer |
|---|---|
| "Table 2 does not name the split." | Changed. Caption now reads "development set, subtask 1, Hausa". |
| "The gain of 0.02 has no interval." | Changed. Added a paired bootstrap; the interval contains zero, and section 5 now says so. |
| "Add a second pretrained encoder." | Kept. Outside our compute limit. Added to limitations. |

- One line per point, in the reviewer's order
- "Kept" is a valid answer when you give the reason
- Hand in the response with the revised paper tonight

Notes: The rows are invented to show the form. Authors who answer every point in order get shorter second reviews.

---
title: Disclose AI help, and open every reference you cite

- ACL policy (2023): checking spelling and grammar needs no disclosure. Say where a model produced text or ideas. A model cannot be an author.
- The ACL Rolling Review checklist asks whether you used AI assistants in research, coding or writing
- In this course: record it in `contributions.md`, with the tool and what it did
- You answer for every sentence and every line of code in the defence this afternoon
- Open each paper you cite. Language models invent references that look real.
- Cite the task overview paper, the dataset, and each model and library you used

Notes: Sources: the ACL 2023 Policy on AI Writing Assistance and item E1 of the Responsible NLP Research checklist. SemEval-2027 may set its own rule; check the paper call. Task 12 teams also state the instructor's role as a co-organiser.

---
title: Peer review: 20 minutes
layout: split

- Minutes 0 to 2: swap drafts with the team you were paired with. Swap logs too.
- Minutes 2 to 14: read once, then write the five parts
  - trace two numbers from the paper to the log
- Minutes 14 to 18: hand the review back and talk it through. Authors listen first.
- Minutes 18 to 20: authors write their three revisions for tonight
- The full review, 300 to 500 words, is due tonight with the exercise sheet
- The reviewer's "claim that needs evidence" becomes a defence question this afternoon

![](figures/15_review_timeline.png)

Notes: Pair teams on different tasks where you can: a reader who does not know the task finds the gaps in the task description. Keep time strictly. Collect the three revisions from each team before the break; they are your defence questions.

---
type: section
title: Part 3: The defence and the concept check
subtitle: Six minutes, then two; then 25 minutes alone

---
title: Six minutes hold one result, one failure, one next experiment

| Time | Slide | You say |
|---|---|---|
| 0:00–1:00 | Task and question | Task, track, languages, one example |
| 1:00–2:30 | System | The baseline and your one change |
| 2:30–4:00 | **One result** | Metric, split, difference, interval |
| 4:00–5:00 | **One failure** | Largest error category, count, example |
| 5:00–6:00 | **Next experiment** | What you run first; submission status |

Notes: The three bold rows are the rubric of the talk. A team with a negative result presents it the same way: the comparison, the interval, what it rules out.

---
title: Each team has eight minutes: six to talk, two to answer
subtitle: The talk is stopped at 6:00
layout: stack

![](figures/15_talk_timeline.png)

- Five slides. The whole team stands; every member speaks.
- Say the split with every number: "on development"
  - Example: "On development, macro-F1 0.535 against 0.550 for text only"
- The talk is stopped at 6:00. The result, the failure and the next experiment get 3.5 of the 6 minutes.

Notes: Pink segments are the three rubric slides: 1.5 + 1 + 1 = 3.5 minutes. The example scores are the organisers' baselines from the After slide.

---
title: What examiners ask, and what a good answer holds

| Question | A good answer holds |
|---|---|
| Which split is that number from? | The split, the item count, the run ID |
| How do you know the gain is not noise? | The paired interval, or "we do not know yet" |
| What does your ablation show? | What was removed, what stayed fixed, what moved |
| What would change your conclusion? | One concrete result that would |
| What did you do yourself? | A file, a run or a section, matching `contributions.md` |
| Explain this line of your config. | What the setting does and why it has that value |

- Each member answers at least one question alone
- "I do not know. I would check it by running X" earns credit. A guess does not.
- The defence carries 5 of the capstone's 100 points

Notes: Draw questions from each team's review: the reviewer's "claim that needs evidence" is the best one. Ask the quietest member first.

---
title: Two checks to name in the talk: remove an input, then swap in a decoy

| Task | Removal check | Decoy check |
|---|---|---|
| 12 ArtEmotion | Text-only run against the multimodal run | The organisers' decoy paintings, McNemar at p < 0.05 |
| 6 MMCultureQA | The question without the image | The image with another item's question |
| 7 CLaS | Ablate the steering vector | A random direction of the same norm |
| 9 Framing | Subtask 2a against 2b | Another paragraph's image |

Notes: Day 10 introduced image interventions. Both checks run on the same items, so the comparison is paired. For a system that abstains, report coverage, selective accuracy and overall accuracy; notebook 15 section 5 and concept-check question 5 use those three numbers.

---
title: A decoy catches a system that ignores its input
subtitle: One Task 12 item, three runs
layout: split

- Removal is the easy test: a system can pass it by abstaining
- A decoy makes a system that reads the input change its answer. One that ignores it does not notice.
- An answer with a citation attached has not been shown to use the citation

![](figures/15_decoy.png)

Notes: The labels are illustrative. A system that reads the painting changes its answer when the painting changes. One that reads only the caption keeps "awe" and is caught. Both abstain without an image, so the removal check alone cannot tell them apart.

---
title: The concept check: 25 minutes, 20 points, alone

- Five questions, four points each, across the course:
  - causal language modelling
  - adaptation
  - grounded systems
  - multimodal reasoning
  - evaluation
- One handwritten reference sheet is allowed. No devices.
- Each question asks for a short calculation and a reason
  - show the working: a right method with an arithmetic slip keeps most of the marks
- Worth 10% of the course grade

Notes: The paper is CONCEPT_CHECK.md with the numbers changed. Collect the reference sheets with the scripts. Teams that did not present do notebook 15 during the talks; the stubs are tonight's work.

---
title: The package goes in tonight

| File | Check |
|---|---|
| `paper/system_description.pdf` and `paper/source/` | Title pattern, split labels, response to your review |
| `README.md`, `config.json`, `environment-lock.txt` | A stranger can train, predict, score and export |
| `results.csv`, `experiment_log.md` | Every number in the paper has a row and a run ID |
| `predictions/`, `submission/` | Organiser format, validated; development rehearsal if the test is not open |
| `participation.md` | Status, next action, date. No receipt unless you submitted. |
| `contributions.md` | Who did what; collaboration and AI assistance |

- Leave restricted data and model weights out. Give the access recipe.

Notes: The full tree, with `task_specification.md`, `data_statement.md` and `src/`, is in PROJECT.md. A missing official score is "pending". The grade does not depend on rank or acceptance.

---
title: The course ends today. The shared task does not.

| Date | What happens |
|---|---|
| 24 December 2026 – 5 January 2027 | AfriGuard test phase; paper due 10 January |
| 10–31 January 2027 | Official SemEval evaluation, Tasks 6, 7, 9 and 12 |
| 16 January, 23:59 UTC | Task 12 subtask 3 closes |
| 17 January | Task 12 test files for subtasks 1 and 2 released |
| February 2027 (tentative) | System papers due |
| 17–22 August 2027 | SemEval workshop at ACL 2027, Kyoto |

- One named person per team submits. Write that name in `participation.md` today.
- Task 7: two test submissions and one final per track. Do not spend them on tuning.
- Add official scores to the paper only after the organisers release them

Notes: Dates were read from the task sites on 16 November 2026 and the organisers' pages govern. Task 9 teams confirm their dates on the task page. Task 6 teams ask in the task's Slack channel for the test-phase platform.

---
type: big
title: Your paired interval for the main result contains zero. What does the abstract say?

Notes: It reports the comparison and says the two systems were not separated on this development set. Then it leads with what the paper did establish: an ablation, an error pattern, a cost saving. A careful negative result can earn full marks under the capstone rubric. It does not say "comparable performance" as if that were a win, and it does not drop the interval. Follow-up: which claim would you withdraw if one more seed disagreed? A team that can name it knows where its paper is thin.

---
title: Readings

### Before you submit in January
- SemEval. Guidelines for SemEval System Papers. Read all of it; it is one page.
- Your task's site and rules, again. The organisers' pages govern.

### For your results section
- Dror et al., 2018. The Hitchhiker's Guide to Testing Statistical Significance in NLP.
- Berg-Kirkpatrick et al., 2012. An Empirical Investigation of Statistical Significance in NLP.
- Dodge et al., 2019. Show Your Work: Improved Reporting of Experimental Results.

### For reviewing and disclosure
- ACL Rolling Review. Reviewer Guidelines.
- ACL 2023 Policy on AI Writing Assistance.

Notes: Links are in the lecture notes.

---
title: Exit ticket

Write three lines on the back of your concept-check script.

- The one result you defended today, with its number and split
- The claim in your paper that your reviewer could not trace to a run
- The date of your team's next action, and who does it

Thank you for three weeks of work. Send your January scores when they arrive.
