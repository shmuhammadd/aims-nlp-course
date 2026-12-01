# Lecture 14 — instructor guide

Keep this file private if the cohort can see the repository. Change the numbers in quiz questions 5 and 6 and exercise 1 before reusing them for marks.

## Teaching the session

- The day before the defence is a hard day to teach. Keep the slides to 55 minutes and the lab to 40. Let teams that finished the lab work on their Limitations section.
- Ask for predictions before slide 8 (the offset table) and slide 44 (the exact denoiser). Students who predict "every stride finds the marker" learn the most.
- Do the token budget and the IoU example on the board before showing slides 12 and 24.
- Spend no more than one slide on any named model. Model names and capabilities change monthly; the controls and the arithmetic do not.
- Common confusion: forward noising is mistaken for generation. Practical question 3 and slide 47 address it.
- Common confusion: an omni model is assumed to be better than a cascade. Slide 32 lists what each keeps; ask which one a reviewer can debug.
- Common confusion: contrastive models are thought to generate images. Slides 39 and 40 separate the three objectives.
- On consent and representation (slides 52–53), keep to the safety thread and the PLACES reading. Do not show generated images of real people.
- Remind every team before they leave: the full draft goes to the review partner tonight.

## Practical questions

**1.** Single-frame questions can be answered from any one frame, so they never test order, duration or brief events. A model can be a strong image model and ignore time. Test with a reversed or shuffled clip, and with a question set where one frame is not enough.

**2.** Any answer that links a spoken instruction to an action: "add the salt" lands on the stirring that followed it. Detect it by checking a clap, a cut or another sharp sound against its frame on a few clips, and by measuring the offset rather than assuming zero.

**3.** No. Forward noising only destroys information. Generation needs a trained denoiser (or noise predictor) and the reverse sampling loop. In the notebook the exact denoiser for two-point data plays the trained network's part.

## Notebook

Solutions for the two stub cells are in [solutions/14_video_omni.py](solutions/14_video_omni.py). `python scripts/run_notebooks.py --only 14_video_omni` runs the notebook with those solutions in place of the stubs.

Reference outputs (seed 42):

- Section 1: video shape (24, 16, 32, 3); event in the full clip True; direction right.
- Section 2: stride 1, 2, 4, 8 read 24, 12, 6, 3 frames and find the event at 1 of 1, 1 of 2, 1 of 4, 1 of 8 offsets. Reversed direction left.
- Section 3: 30 s at 1, 2, 4 fps with 196 tokens per frame: 5,880, 11,760, 23,520; pooled 2 × 2: 1,470, 2,940, 5,880. One minute at 1 fps and 256 per frame: 15,360.
- Section 4: IoU exact 1.000, one frame late 0.000, stride-4 window 0.125, whole clip 0.042.
- Section 5: forward noising at ᾱ = 0.99, 0.5, 0.01 gives mean squared distance 0.010, 0.598, 1.812 and sign agreement 1.000, 0.841, 0.556. Exact denoiser on (−2, −0.5, 0, 0.5, 2): at 0.99 (−1, −1, 0, 1, 1); at 0.5 (−0.993, −0.609, 0, 0.609, 0.993); at 0.05 (−0.439, −0.117, 0, 0.117, 0.439). After 25 reverse steps every sample is within 0.05 of a data point, 0.498 at +1.
- Section 6: event of 1, 2, 4, 8 frames read every 8th frame is caught at 0.125, 0.25, 0.5, 1.0 of offsets.

## Exercise sheet

**Exercise 1.** a. 5,880, 11,760, 23,520 tokens; pooled 1,470, 2,940, 5,880. Missing costs, any two: audio tokens, text and special tokens, the encoder's compute per frame, decoding the video file. One point. b. (11, 13): overlap 1, union 3, IoU 0.333. (8, 16): overlap 2, union 8, IoU 0.25. (0, 60): overlap 2, union 60, IoU 0.033. One point.

**Exercise 2.** The table is n/k for n ≤ k and 1 otherwise: every 2nd frame 0.5, 1, 1, 1; every 4th 0.25, 0.5, 1, 1; every 8th 0.125, 0.25, 0.5, 1. Moving the start to 0 changes nothing while the event fits in the clip, because every offset class still has the same share of event frames. At start 22 an event longer than 2 frames is cut by the end of the clip, so long events are caught less often: the slice stops at frame 23. Working code 2, the assertion 1, the explanation of the start-frame effect 1.

**Exercise 3.** Mark the table, not the opinion. Each row needs a section or table reference, what the evidence shows, and a concrete reason to doubt it (the prompt or decoding setup, the benchmark's language coverage, who ran it). Give credit for noting that a technical report is not independent replication. The two lines on the team's task should name a paired comparison on the same development items. No marks for numbers that are not in the report.

## Quiz 14 key

1. C: the event is read at 1 of 4 offsets. 2. B. 3. C. 4. C.

5. a. $20\times2\times256=10{,}240$. b. $10{,}240/4=2{,}560$. c. Pooling loses fine detail inside a frame (small text, faces); a lower frame rate loses brief events and smooth motion.

6. a. Overlap (5, 6) = 1, union (4, 7) = 3, IoU 0.333. b. Overlap 2, union 20, IoU 0.1. c. Interval IoU at a threshold (for example 0.5): the whole-clip answer scores about 0.1 on every item. Report IoU beside answer accuracy, and the share of answers that cover the whole clip.
