# Lecture 14 — Video, omni models and generative media

[Course home](../../README.md) · Week 3, day 4 · 120 minutes · [Slides](../slides/14_video_omni.pptx) · [Notebook](../tutorials/14_video_omni.ipynb) · [Exercises](../exercises/14_video_omni.md) · [Quiz](../quizzes/14_video_omni.md)

## Learning outcomes

- Measure how frame sampling loses brief events, and test whether a model uses order by reversing frames.
- Compute the token budget of a clip from duration, frame rate, tokens per frame and pooling.
- Score a temporal answer with interval IoU, and say why a whole-clip answer scores near zero.
- Explain what an omni model is, and compare a native model with a cascade on the same items.
- Write the forward diffusion formula, say what the trained network predicts, and explain why forward noising alone generates nothing.
- Name the consent and representation questions that generated media raises, and write a specific Limitations paragraph.

## Session plan

| Minutes | Activity |
|---|---|
| 0–10 | [Quiz 13](../quizzes/13_steering.md) on steering |
| 10–25 | Slides 1–16: video is images plus time. Sampling offsets, reversal, the token budget on the board, pooling across frames; check question (16) |
| 25–37 | Slides 17–27: video-language models. The five-step pipeline, time, synchronisation, interval IoU (worked example 24) |
| 37–47 | Slides 28–37: omni models. One token stream, native against cascade, cost, failures; check question (37) |
| 47–58 | Slides 38–54: generative media. Three objectives, diffusion forward, training, the exact toy denoiser, sampling (45), conditioning and guidance, evaluation, representation and consent; check question (54) |
| 58–65 | Slides 55–60: your paper. Where today touches each task, Limitations, reading a technical report |
| 65–70 | Break |
| 70–110 | [Notebook 14](../tutorials/14_video_omni.ipynb): sections 1–5 together, section 6 in pairs |
| 110–115 | Slide 60: the reviewer's question, then the practical questions in pairs |
| 115–120 | Slides 61–63 and the exit ticket. Remind teams to send the full draft to their review partner tonight. |

## Teaching notes

### Day 14 in the course
No shared task uses video. The session gives students the vocabulary to read the field, one more set of controls, and the material for a specific Limitations section. Tomorrow is the paper clinic and the defence, so keep the lab to time and let finished teams work on Limitations in the last 15 minutes.

### Video adds a time axis
A video is frames × height × width × 3. Models sample frames because encoding every frame is too expensive. Uniform sampling every k-th frame reads one phase of the clip; an event shorter than k frames is seen at only some offsets. In the notebook's 24-frame clip a one-frame marker at frame 7 is found at 1 of 4 offsets when reading every fourth frame, and at 1 of 8 when reading every eighth. Direction survives any stride because the square is in every frame. Reversing the frames flips it, so reversal is a free test of whether a model uses order. Shuffling is a second test.

### The token budget
A clip costs seconds × frames per second × tokens per frame. At 196 tokens per frame, 30 seconds at 2 frames a second is 11,760 tokens, and 2 × 2 pooling divides that by four to 2,940. One minute at one frame a second and 256 tokens a frame is 15,360 tokens. Every system trades frame rate (brief events), pooling within a frame (fine detail) and pooling across frames (fast order). Students should name the trade their system makes and test the loss it implies.

### Time, synchronisation and streaming
Time reaches the model as order only, as timestamps written as text, or as time embeddings. With order only, a 2-second gap and a 2-minute gap look the same. Audio and frames need one clock: a transcript one second late attaches a spoken instruction to the wrong action. A streaming model answers before the clip ends and may revise; report time to the first useful answer, not only final accuracy.

### Scoring temporal answers
A "when" answer is an interval. Interval IoU is the overlap divided by the union. On the notebook's true interval (7, 8): exact 1.000, one frame late 0.000, the stride-4 window (4, 12) 0.125, the whole clip 0.042. Report IoU at a threshold beside answer accuracy. The control table on slide 25 (single frame, shuffled, shifted offset, one stream removed) is day 9's intervention idea on the time axis.

### Omni models
An omni model reads text, image, audio and video into one token stream, each through its own encoder, and answers in text or speech. The middle is the day-3 decoder. Compare a native model with day 11's cascade: the cascade keeps a transcript to inspect and a WER to report; the native model keeps tone and sound and can fail silently on a language it barely saw. Today's reading is the Qwen3.5-Omni technical report. Treat it as the authors' claims and read it with the table on slide 59.

### Diffusion, in one dimension
The forward process $x_t=\sqrt{\bar\alpha}\,x_0+\sqrt{1-\bar\alpha}\,\epsilon$ is fixed arithmetic. Training teaches a network to predict $\epsilon$ from $x_t$ and the noise level with squared error (Ho et al., 2020). For data at −1 and +1 the best denoiser $E[x_0\mid x_t]$ can be written exactly: at $\bar\alpha=0.99$ it snaps to the nearest point; at $\bar\alpha=0.05$ it hedges towards 0. Sampling runs the schedule backwards from pure noise; in the notebook 25 deterministic steps put every sample within 0.05 of a data point, with 0.498 at +1. Nothing is trained in the lab. The exact denoiser stands in for the network.

Text conditioning gives the denoiser a text embedding, often from a CLIP-style encoder. Classifier-free guidance pushes the step towards the conditioned prediction; stronger guidance follows the prompt more and varies less. Latent diffusion runs the process on a compressed code. Flow matching learns a velocity field along a path from noise to data and is a close relative.

### Evaluating and governing generated media
No single number settles quality: prompt match, realism, variety, consistency over time and provenance are separate questions, and automatic scores use models with their own biases. For African languages and contexts, ask who is in the pictures, whether prompts in the language are understood, and whether safety filters fit local norms. The PLACES paper in [SAFETY.md](../SAFETY.md) is the reading. Consent rules come from the safety thread and the syllabus: no real person's likeness or voice without consent, synthetic media labelled as synthetic.

## Worked example

**Token budget.** A 30-second clip, 2 frames a second, 196 tokens a frame: $30\times2\times196=11{,}760$ tokens. Pooled 2 × 2: $11{,}760/4=2{,}940$.

**Interval IoU.** True interval (7, 8). Prediction (4, 12): overlap 1, union $1+8-1=8$, IoU $=0.125$. Prediction (0, 24): overlap 1, union 24, IoU $=0.042$.

**Sampling chance.** 8 frames over 60 seconds is one every 7.5 seconds. A 0.5-second event is hit with probability about $0.5/7.5\approx0.07$.

## Guided tutorial

**Question:** When does a model that reads sampled frames miss what happened, how many tokens does a clip cost, and what does a diffusion model learn?

The notebook builds a 24-frame clip with a moving square and a one-frame marker, sweeps sampling stride and offset, reverses the clip, computes token budgets, scores four temporal answers with interval IoU, and runs a one-dimensional diffusion toy forward and backward with the exact denoiser. Students write `detection_rate` and `event_lengths_rate` against tests. All data is synthetic with a known answer; nothing measures a real model.

**Model extension (optional):** the [extension guide](../extensions/README.md) runs SmolVLM2-256M-Video-Instruct on a permitted clip of at most ten seconds. Ask one temporal question, then repeat with reversed and shuffled frames.

## Practical questions

1. Why can a model score well on single-frame questions and badly on "what happened first"?
2. A transcript is one second late. Which answers about a cooking video does that corrupt, and how would you detect it?
3. Is forward noising alone a generative diffusion model?

## After class

Send your full draft to your review partner tonight; day 15 opens with the paper clinic and holds the defences. Complete the [exercise sheet](../exercises/14_video_omni.md) in 45–60 minutes. [Quiz 14](../quizzes/14_video_omni.md) opens day 15.

## Readings

**For today**
- [Qwen3.5-Omni Technical Report](https://arxiv.org/abs/2604.15804) (2026). Inputs, outputs, training stages and one results table.
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (Ho et al., 2020). Sections 1 and 2.

**Going deeper**
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) (Lipman et al., 2022).
- [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) (Rombach et al., 2022).
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) (Ho and Salimans, 2022).
- [Going PLACES: Participatory Localized Red Teaming for Text-to-Image Safety in the Global South](https://arxiv.org/abs/2605.19190) (FAccT 2026).
- [SmolVLM2 video model card](https://huggingface.co/HuggingFaceTB/SmolVLM2-256M-Video-Instruct), for the optional extension.
