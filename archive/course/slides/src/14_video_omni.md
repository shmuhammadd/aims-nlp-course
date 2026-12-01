type: title
title: Video, omni models and generative media
subtitle: Day 14 · Week 3
footer: Shamsuddeen Hassan Muhammad and Idris Abdulmumin | AIMS 2026

---
type: big
title: A model answers every question about single frames of a cooking video correctly. Can it tell you whether the onions went in before the oil?

Notes: Take answers for a minute. The honest answer is "we do not know": nothing in single-frame questions tests order. Today shows how order and brief events get lost, and how to test for it.

---
title: Where today sits
subtitle: Text, images, audio. Today: time, every input at once, and making media.

| Day | Input | What the model produces |
|---|---|---|
| 8 | Image and text, encoded separately | A similarity score |
| 9, 10 | Image, then text | Text about the image |
| 11 | Audio | A transcript, or an answer |
| **14** | **Video, audio, image and text together** | **Text, speech, images** |

- No shared task in this course uses video. Task 6 has images and spoken questions.
- Today is for reading the field and for the Limitations section of your paper

Notes: Day 12 was evaluation and day 13 steering. Tomorrow, day 15, is the paper clinic and the defence; the full draft goes to your review partner tonight.

---
title: Today
subtitle: Five parts, one lab

| Part | Question |
|---|---|
| 1 Video is images plus time | What does sampling frames lose, and what does a clip cost? |
| 2 Video-language models | How is a video turned into tokens a language model can read? |
| 3 Omni models | What changes when one model takes and makes every modality? |
| 4 Generative media | How does a diffusion model make an image? |
| 5 Your paper | What does any of this mean for a three-week project? |

- Lab: the clip, its token budget, interval scoring and a diffusion toy, all in NumPy

---
type: section
title: Part 1: Video is images plus time
subtitle: Frames, sampling and the token budget

---
title: A video is an array with a time axis
subtitle: Notebook section 1
layout: split

- One frame is height × width × 3 colour values. A video adds a frame axis: frames × height × width × 3.
- The lab's clip: 24 frames of 16 × 32 pixels. A white square moves right by one pixel per frame.
- Frame 7 alone holds a red marker in the corner: an event one frame long
- Two questions about it: which way does the square move, and did the marker appear?
- Direction needs at least two frames in order. The marker needs the one right frame.

![](figures/14_clip.png)

Notes: Real video runs at 24 to 60 frames a second. The lab keeps it small so every pixel can be checked by eye.

---
title: A video model reads a sample of frames
subtitle: Nobody encodes every frame
layout: split

- At 30 frames a second, one minute is 1,800 frames
- Each frame through an image encoder costs time and tokens
- So models sample: every k-th frame, or a fixed number spread over the clip
- Sampling every fourth frame reads frames 0, 4, 8, 12, 16, 20
- Frame 7 is never read. The marker does not exist for this model.

![](figures/14_stride.png)

Notes: Some systems pick frames by content (scene changes, motion). The lab uses uniform sampling because it is the common default and its failure is easy to see. The picture shows all four offsets at stride 4: dark cells are the frames read, and only offset 3 lands on frame 7.

---
title: The offset decides what you see
subtitle: Notebook section 2, the 24-frame clip

| Read every | Frames read | Offsets that see the marker |
|---|---|---|
| 1st frame | 24 | 1 of 1 |
| 2nd frame | 12 | 1 of 2 |
| 4th frame | 6 | 1 of 4 |
| 8th frame | 3 | 1 of 8 |

- Start at frame 3 and stride 4 reads frame 7. Start at frame 0 and it does not.
- One run with one offset is not evidence that a system catches brief events
- Report the rate over offsets, or over shifted copies of the clip

Notes: Ask the class to predict the stride-8 row before showing it. The direction answer is right at every stride because the square is in every frame.

---
title: Longer events are easier to catch
layout: split

- An event lasting n frames is caught at n of k offsets when reading every k-th frame (until n reaches k)
- Every 8th frame: a 1-frame event at 1/8 of offsets, a 4-frame event at 4/8, an 8-frame event always
- A clap, a goal, a word on a sign: brief events are what sampling loses first
- Your turn B in the lab computes this curve

![](figures/14_sampling.png)

Notes: The curve comes from the same clip as the lab, with the marker painted into n consecutive frames starting at frame 7.

---
title: Reversal is a free test of time
subtitle: Notebook section 2
layout: split

- Reverse the frames. The square now moves left.
- The lab's direction function flips its answer: it reads order
- A model that answers "what happened first?" the same way on a reversed clip is not using order
- Shuffling frames is a second test. Both cost nothing and need no labels.
- These are day 9's interventions on the image, applied on the time axis

![](figures/14_reversal.png)

Notes: Day 9 changed the image and checked whether the answer moved. Here the change is the frame order. The plot is the square's column in each frame of the lab clip, read forwards and backwards.

---
title: Every frame becomes tokens
subtitle: The image encoder from day 8, once per frame
layout: split

- A ViT cuts a frame into patches. A 224 × 224 image in 16 × 16 patches gives 14 × 14 = 196 tokens.
- A 256 × 256 image in 16 × 16 patches gives 256 tokens
- A clip costs seconds × frames per second × tokens per frame
- That is before the question, the answer, any audio, or the system prompt

![](figures/14_patches.png)

Notes: Many VLMs also add special tokens around each image; leave them out of the board arithmetic and say so.

---
title: Worked example: thirty seconds of video
subtitle: Notebook section 3, 196 tokens per frame

| Frames per second | Frames | Tokens | Pooled 2 × 2 |
|---|---|---|---|
| 1 | 30 | 5,880 | 1,470 |
| 2 | 60 | 11,760 | 2,940 |
| 4 | 120 | 23,520 | 5,880 |

- Doubling the frame rate doubles the cost
- Pooling 2 × 2 neighbouring patch tokens divides the cost by four

Notes: 30 × 2 × 196 = 11,760. The pooled column divides by four. These match the notebook output exactly.

---
title: A minute of video fills a context
layout: split

- One minute at 1 frame a second, 256 tokens a frame: 15,360 tokens
- At 4 frames a second it passes a 32k-token context on its own
- Long videos need fewer frames, fewer tokens per frame, or both
- Every choice loses something: brief events, or detail inside a frame

![](figures/14_budget.png)

Notes: The 32k line is a reference, not a claim about any one model. Context lengths differ by model; check yours.

---
title: Two ways to spend fewer tokens
subtitle: Sample less often, or say less about each frame

| Trade | Cost saved | What is lost |
|---|---|---|
| Lower frame rate | Linear in the rate | Brief events, smooth motion |
| Pool patch tokens in a frame | Factor k² | Small text, faces, fine detail |
| Pool across neighbouring frames | Factor in time | Exact order of fast changes |
| Pick frames by content | Depends on the video | Events the picker judges dull |

- Name the trade your system makes, and test the loss it implies

Notes: Content-based selection uses scene-change or motion detection. It needs its own evaluation: a picker that skips the event fails exactly like uniform sampling.

---
title: Pooling across frames forgets the order inside each window
subtitle: The third row of the table, worked through
layout: split

- Average the tokens of k neighbouring frames: k times fewer tokens
- Example: 8 frames × 196 tokens = 1,568. Pool pairs of frames: 4 × 196 = 784.
- The mean of frames 2 and 3 equals the mean of frames 3 and 2
- A model that pools across time cannot be trusted on "which came first" for fast events

![](figures/14_temporal_pool.png)

Notes: The bottom row uses frames 2 and 3 of the lab clip. Their mean shows the square smeared over two positions, with no sign of which came first. Pooling in pairs halves the frame tokens here; the 196 per frame stay as they were.

---
type: big
title: Check: your video model reads 8 frames from a 60-second clip. A question asks about something that happens for half a second. What is the chance a frame lands in it?

Notes: 8 frames over 60 seconds is one every 7.5 seconds. A half-second event is hit by a sampled frame with probability about 0.5 / 7.5 ≈ 0.07, assuming uniform spacing and a random start. Ask what they would change: more frames, or picking frames near motion.

---
type: section
title: Part 2: Video-language models
subtitle: From frames to tokens a language model reads

---
title: The pipeline has five steps
subtitle: Each step is a choice you can report
layout: stack

![](figures/14_pipeline.png)

| Step | What happens | Choice to record |
|---|---|---|
| 1 Decode | Video file to frames | Frame rate of the source |
| 2 Sample | Keep some frames | Rate or count, offset, method |
| 3 Encode | Image encoder per frame | Encoder, resolution, tokens per frame |
| 4 Add time | Mark each frame's position | Timestamps or position embeddings |
| 5 Condition | Frame tokens before the question | Pooling, order, template |

- The language model then writes the answer as on day 9

Notes: SmolVLM2-256M-Video-Instruct is the small model in the course extension guide; it reads 2 to 16 frames from a short clip. It is there for an optional experiment, not a requirement.

---
title: What changes from an image VLM
subtitle: Day 9's three parts, with a time axis added

| | Image VLM (day 9) | Video VLM |
|---|---|---|
| Vision encoder | One image | Many frames, often the same encoder |
| Bridge | Patch tokens to the LM | The same, plus pooling across frames |
| Position | Patch position in the image | Patch position and frame time |
| Training data | Image-caption and image-question pairs | Clip-caption and clip-question pairs |

- Most of the model is unchanged. The new parts are sampling, time and pooling.
- A strong image model on sampled frames is not a video model until it is tested on order

Notes: Some models encode short clips jointly with a video encoder that sees several frames at once. The questions about sampling and order still apply.

---
title: Time must reach the model somehow
subtitle: Three ways
layout: split

- **Order only.** Frames go in sequence. The model sees order, not spacing.
- **Timestamps as text.** "Frame at 12.5 s:" before each frame's tokens. The model can read spacing.
- **Time embeddings.** A learned or fixed vector added to each frame's tokens, as positions were on day 3
- With order only, a 2-second gap and a 2-minute gap look the same
- Questions about "how long" or "when" need the second or third way

![](figures/14_time_gap.png)

Notes: Which method a given model uses is in its technical report or model card. Read it before you claim the model can answer "when".

---
title: Audio and video must share one clock
subtitle: Synchronisation
layout: split

- A clip has two streams: frames and audio. Each has its own timestamps.
- A transcript one second late attaches "add the salt" to the wrong action
- Check: play a clip with a clap; the clap's frame and its sound should match
- When you build a dataset, record the offset you measured, not the one you assumed

![](figures/14_sync.png)

Notes: Subtitles and automatic transcripts drift. Day 11's ASR models give word timestamps; check them against the frames on a few clips before trusting them. The picture is synthetic and illustrative: a clap at 3.0 s, frames at 2 a second, and the same phrase placed on time and one second late.

---
title: Live video answers before the clip ends
subtitle: Streaming

- An offline model sees the whole clip, then answers
- A streaming model must answer as frames arrive, without the future
- It may revise an answer when new frames come in
- Example: a goal at 12 s. The model says "no goal" at 10 s and "goal" at 13 s: one revision, 1 s after the event.
- Report time to the first useful answer and how often it changes, not only final accuracy
- A score on complete clips says nothing about live use

Notes: The difference mirrors day 3's causal mask: a streaming model is causal in time.

---
title: A temporal answer is an interval
subtitle: "When did the marker appear?"
layout: split

- The true answer is an interval: frame 7, so from t = 7 to t = 8
- Score a predicted interval by intersection over union (IoU), as for boxes on day 9
- IoU = length of the overlap ÷ length of the union
- A prediction that covers the whole clip contains the event and still scores near zero

$$
\mathrm{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

![](figures/14_iou.png)

Notes: The bars are the lab's true interval (7, 8) and two predictions from the next slide. The pink cell inside each bar is the overlap: one frame in both cases.

---
title: Worked example: four answers to "when?"
subtitle: Notebook section 4, true interval (7, 8)

| Predicted interval | Overlap | Union | IoU |
|---|---|---|---|
| (7, 8) exact | 1 | 1 | 1.000 |
| (8, 9) one frame late | 0 | 2 | 0.000 |
| (4, 12) stride-4 window | 1 | 8 | 0.125 |
| (0, 24) the whole clip | 1 | 24 | 0.042 |

- A model reading every 4th frame can only say "between frames 4 and 12"
- Report IoU at a threshold, often 0.5, beside answer accuracy

Notes: The stride-4 window is what a model that sampled frames 4 and 8 could honestly say. One frame late scores zero: IoU is harsh on small offsets for short events.

---
title: Evaluate a video model with controls
subtitle: The same discipline as day 12

| Control | What it shows |
|---|---|
| One frame only | How much the question needs time at all |
| Shuffled or reversed frames | Whether the answer depends on order |
| Shifted sampling offset | Whether brief events are caught by luck |
| Audio removed, or video removed | Which stream carries the answer |

- A video benchmark where one frame scores as well as the full clip is an image benchmark
- Report the controls in the same table as the main result

Notes: The single-frame control is the video version of day 9's "answer without the image" test.

---
title: Building a test set for temporal questions
subtitle: What to record so the test means something

- Questions that need order ("before", "after") and questions that need a brief event
- The true interval for each answer, in seconds, from the source clip
- The frame rate and sampling the model will use
- One single-frame version of each question, as a control
- Who wrote the questions, in which language, and whether a speaker checked them

Notes: The same checklist applies to audio: a spoken question needs its recording conditions and speaker recorded, as day 11 required.

---
title: Lab result: what the toy clip shows
subtitle: Sections 1 to 4

- Direction: right on the clip, left reversed, at every stride
- Marker: found at 1 of 4 offsets when reading every 4th frame
- Budget: 30 seconds at 2 frames a second is 11,760 tokens, 2,940 pooled
- Timing: the stride-4 window scores IoU 0.125

Notes: These are synthetic arrays with known answers. They show the mechanism, not the behaviour of any real model.

---
type: section
title: Part 3: Omni models
subtitle: One model, every modality in and out

---
title: What "omni" means
subtitle: Text, images, audio and video in; text and speech out
layout: stack

- One model reads any mix of text, image, audio and video
- It can answer in text, and some answer in speech
- Inside, every input becomes tokens in one sequence
- The language model in the middle is the day-3 decoder

![](figures/14_stream.png)

Notes: Qwen3.5-Omni (2026) is the reading for today. Use its technical report to list inputs, outputs, training stages and the conditions of the reported results. A technical report is the authors' own claim, not an independent replication. The token row is a sketch: real images and audio give hundreds of tokens each, and the special tokens differ by model.

---
title: One stream of tokens
subtitle: Each modality has its own encoder, and all feed one sequence

| Segment | Encoder | Tokens |
|---|---|---|
| System prompt and question | Text tokenizer | Subwords |
| Image | Vision encoder | One per patch |
| Audio | Audio encoder | One per short window of time |
| Video | Vision encoder per frame, plus time | One per patch per frame |

- Special tokens mark where each segment starts and ends
- The decoder attends over all of them, as it attended over text alone

Notes: Day 11 showed the audio encoder: Whisper-style encoders turn about 20 to 30 milliseconds of audio into one vector. Exact rates depend on the model.

---
title: A cascade passes text between models; a native model passes nothing
subtitle: Day 11 compared the two for speech questions
layout: split

- A cascade: ASR writes a transcript, then a text or image model answers
- A native omni model reads the audio and the image directly
- The transcript is the one place you can read what the system heard

![](figures/14_native_cascade.png)

Notes: The picture uses Task 6 subtask 1: an image and a spoken question. The next slide compares the two in full.

---
title: Native or cascade?
subtitle: What each one keeps, and what each one hides

| | Cascade | Native omni model |
|---|---|---|
| Parts | ASR, then a text or image model | One model reads audio directly |
| Debugging | Read the transcript | No intermediate text |
| Errors | ASR errors carry forward | No transcript to get wrong |
| Keeps | The words | The words, and tone, speaker, sounds |
| Languages | Any language with an ASR model | Languages the model was trained on |

- A native model can use tone of voice and background sound
- It can also fail silently on a language it barely saw. The cascade at least shows you the transcript.

Notes: For Task 6 subtask 1, the advice from day 11 stands: start with the cascade, then compare an end-to-end model on the same human-recorded questions.

---
title: Speech out: the model talks back
subtitle: Generating audio tokens

- The decoder can predict audio tokens as well as text tokens
- A separate decoder turns those tokens into a waveform
- The answer can be spoken in the user's language, if the model learned that voice and language
- Latency matters: users notice delays of a fraction of a second in conversation

Notes: Keep this qualitative. How each model produces speech differs; read the report rather than assume.

---
title: What every modality costs
subtitle: Tokens add up
layout: split

- Text: a sentence of 20 words is a few dozen tokens
- One image: hundreds of tokens
- A minute of audio: on the order of a thousand or more tokens, depending on the encoder's rate
- A minute of video: thousands to tens of thousands
- Latency and memory grow with total tokens, and attention cost grows faster than linearly
- Example: 15,360 tokens instead of 7,680 is twice the tokens and four times the attention cost

![](figures/14_modality_cost.png)

Notes: The audio figure follows from day 11: one vector per 20 to 40 milliseconds is 1,500 to 3,000 vectors a minute before any pooling. Models compress this; check the report for the real rate. The plot's ranges: image 196 to 256 (slide 11); audio 60,000 ms ÷ 40 to 60,000 ÷ 20; video one minute at 1 frame a second pooled 2 × 2 (2,940) to 4 frames a second at 256 (61,440). The text range of 20 to 50 is illustrative. The example compares one minute at 1 frame a second and at half a frame a second, 256 tokens a frame; attention cost grows with the square of the length.

---
title: Training an omni model
subtitle: In stages, as the day-4 to day-6 pipeline was
layout: split

- Start from a pretrained language model and pretrained encoders
- Train the bridges on paired data: image-caption, audio-transcript, clip-caption
- Instruction-tune on mixed-modality conversations
- Align with preferences, as on day 6
- Each stage needs data in each language. African-language audio and video data is scarce.

![](figures/14_omni_stages.png)

Notes: This is the general pattern described in technical reports; individual models differ. Ask students which stage their language is most likely to be missing from.

---
title: Where omni models fail
subtitle: The failures you can test in a week

- Answering from the question alone, ignoring the audio or image (day 9's test)
- Following an instruction spoken or written inside the media (day 9's safety part)
- Weak speech recognition in low-resource languages, hidden because there is no transcript
- Hallucinated sounds or events that are not in the clip
- Long inputs truncated without warning

Notes: Each failure has a control from Part 2 or from day 9. A team that uses an omni model should run at least the "media removed" control.

---
type: big
title: Check: a native omni model and a cascade score the same on your Swahili spoken questions. Which would you submit, and what would you report?

Notes: Same score, different evidence. The cascade gives a transcript and a WER, so errors can be traced. Report both, on the same items, with a paired test from day 12, and the WER of the cascade's ASR step. Pick on development data; if they tie, the one you can explain is the better paper.

---
type: section
title: Part 4: Generative media
subtitle: From reading images to making them

---
title: Three ways to train on images and text
subtitle: Three objectives you have met or will meet today

| Family | What it learns | Course day |
|---|---|---|
| Contrastive | Which image goes with which caption | 8, CLIP and SigLIP |
| Autoregressive | The next token, where tokens can be image pieces | 3 to 6, and VLM decoders |
| Diffusion | How to remove noise from an image | Today |

Notes: Flow matching is a close relative of diffusion that learns a velocity field along a path from noise to data. The reading list has the paper.

---
title: Only two of the three objectives make images
subtitle: What goes in, and what the model is trained to put out
layout: split

- Contrastive: score a goat photo against "a goat" and against "a car". It cannot draw either.
- Autoregressive: from "a goat on the", predict the next token. Image pieces work the same way.
- Diffusion: from a noisy goat photo, predict the noise that was added
- Contrastive models score pairs; they do not make images. Autoregressive and diffusion models generate.

![](figures/14_objectives.png)

---
title: Diffusion, forward: add noise
subtitle: Notebook section 5
layout: split

$$
x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)
$$

- x₀ is a clean image; x_t is the same image with noise mixed in
- ᾱ near 1: almost clean. ᾱ near 0: almost pure noise.
- No learning happens here. The forward process is fixed arithmetic.

![](figures/14_forward_image.png)

Notes: In images, x₀ is every pixel at once. The lab uses one number so that the whole distribution fits on a histogram. The picture applies the formula to a 24 × 24 ring whose pixels are −1 or +1, with one noise draw (seed 42) at four values of ᾱ.

---
title: The toy: data that is either −1 or +1
subtitle: Notebook section 5, 2,000 samples
layout: stack

![](figures/14_forward.png)

- At ᾱ = 0.99 the two peaks are sharp. At 0.5 they blur. At 0.01 the noise hides which side a point came from.

Notes: The notebook prints the sign agreement: 1.000 at 0.99, 0.841 at 0.5, 0.556 at 0.01. Near zero the sample says almost nothing about its origin.

---
title: Diffusion, training: learn to remove the noise
subtitle: The part that needs a network
layout: split

- Pick a clean x₀, a noise level, and a noise draw ε
- Make x_t with the forward formula
- Train a network to predict ε from x_t and the noise level
- Loss: squared error between true and predicted noise

$$
L = \mathbb{E}\,\|\epsilon - \epsilon_\theta(x_t, t)\|^2
$$

![](figures/14_train_step.png)

Notes: This is the DDPM objective (Ho et al., 2020). Predicting the noise and predicting x₀ are two views of the same thing: one gives the other through the forward formula.

---
title: The best denoiser for the toy
subtitle: Notebook section 5: E[x₀ | x_t], computed exactly
layout: split

| Noise level ᾱ | x_t = −0.5 | x_t = 0.5 | x_t = 2 |
|---|---|---|---|
| 0.99 | −1.000 | 1.000 | 1.000 |
| 0.50 | −0.609 | 0.609 | 0.993 |
| 0.05 | −0.117 | 0.117 | 0.439 |

- Little noise: the denoiser snaps to the nearest data point
- Much noise: it hedges towards 0, the mean of the data
- A trained network approximates this function for images, where nobody can write it down

![](figures/14_denoiser.png)

Notes: The exact formula exists here because the data is two points. For images the data distribution is unknown, which is why a network is trained on millions of examples. The dots on the curves are the table's nine values.

---
title: Diffusion, sampling: run the noise backwards
subtitle: Notebook section 5, 25 steps

- Start from pure noise
- Estimate the clean x₀ with the denoiser
- Step to a slightly less noisy level, keeping the noise estimate
- Repeat until the noise level is zero

![](figures/14_reverse.png)

Notes: After 25 steps all 500 samples sit within 0.05 of −1 or +1, about half on each side (0.498 at +1 in the notebook). The step used is a deterministic one in the style of DDIM. Nothing was trained: the toy shows what sampling does once a denoiser exists.

---
title: Lab result: the toy in numbers
subtitle: Notebook section 5

| Noise level ᾱ | Mean squared distance from clean | Sign still matches x₀ |
|---|---|---|
| 0.99 | 0.010 | 1.000 |
| 0.50 | 0.598 | 0.841 |
| 0.01 | 1.812 | 0.556 |

- After 25 reverse steps: every sample within 0.05 of −1 or +1, 0.498 of them at +1
- The data had half at each point. Sampling recovered both the points and the shares.

Notes: Numbers from the notebook output with seed 42. A sampler that put every sample on +1 would look clean and be wrong; the share check catches that, like a diversity check on generated images.

---
title: Forward noising alone generates nothing
subtitle: A common confusion
layout: split

- The forward formula only destroys information
- Generation needs the trained denoiser and the reverse loop
- Most of the compute is in sampling: one network pass per step
- Fewer steps are faster and usually lose quality; research on samplers trades the two

![](figures/14_reverse_image.png)

Notes: Practical question 3 in the notes asks exactly this. Students who answer "yes" have mixed up the data-corruption step with the model. The picture runs the lab's 25-step sampler on 24 × 24 images, with the exact denoiser for data that is either a ring or a cross. Two noise draws (seed 42) end on the two different images. The denoiser did the work, not the forward formula.

---
title: Text to image: conditioning the denoiser
subtitle: Where the caption comes in

- The denoiser also reads a text embedding: ε_θ(x_t, t, text)
- The text encoder is often a CLIP-style encoder from day 8
- Latent diffusion runs the whole process on a compressed image code, not on pixels, to save compute
- The text steers every denoising step, not only the first

Notes: Latent diffusion is Rombach et al., 2022. It is in the readings.

---
title: Guidance pushes each step past the text-conditioned prediction
subtitle: Classifier-free guidance
layout: split

- Classifier-free guidance: run the denoiser with and without the text, then push the step further towards the text-conditioned one
- Example, one pixel: 0.20 without text, 0.50 with it. With s = 3: 0.20 + 3 × 0.30 = 1.10.
- Stronger guidance follows the prompt more closely and gives less varied images

$$
\hat\epsilon = \epsilon_\theta(x_t, \varnothing) + s\,(\epsilon_\theta(x_t, \mathrm{text}) - \epsilon_\theta(x_t, \varnothing))
$$

![](figures/14_cfg.png)

Notes: Classifier-free guidance is Ho and Salimans, 2022, in the readings. They write the same rule as (1 + w) times the conditioned prediction minus w times the unconditioned one, so their w is s − 1. With s = 1 the step is the plain text-conditioned prediction. The pixel values 0.20 and 0.50 are illustrative.

---
title: Video generation adds the time axis back
subtitle: Part 1's problem, in the other direction

- The denoiser works on a stack of frames, not one image
- It must keep objects, faces and physics consistent from frame to frame
- A fluent single frame says nothing about whether frames agree
- Long clips multiply the cost, as the token budget did in Part 1

Notes: Keep model names and capabilities out of the slide: they change monthly. The principle that consistency over time must be tested holds for any model.

---
title: How do you evaluate generated media?
subtitle: No single number settles it

| Question | How people measure it |
|---|---|
| Does it match the prompt? | A CLIP-style similarity, or human judges |
| Does it look real? | Distance between feature statistics of real and generated sets, or human judges |
| Is it varied? | Spread across many samples of one prompt |
| Is it consistent over time? | Object and identity tracking across frames |
| Where did it come from? | Provenance marks and records |

- An automatic score uses a model with its own biases. Day 12's warning about model judges applies.

Notes: FID is the common "distance between feature statistics" score; it compares Inception-network features of two image sets. Do not report it without the reference set it was computed against.

---
title: Who is in the pictures?
subtitle: Generated media and African representation

- Text-to-image models trained on web data reproduce the web's picture of Africa
- Prompts in African languages may be misread or ignored
- Safety filters built on one region's norms can block harmless local content and pass harmful content
- PLACES (FAccT 2026): participatory, localized red teaming of text-to-image safety in the Global South

Notes: The PLACES paper is in the safety thread, SAFETY.md, under the session on vision-language models. It is the one reading on this slide; the other points are framed as questions to test, not findings.

---
title: Consent, likeness and voice
subtitle: From the course safety thread

- Use permitted data and consented media only
- A person's face or voice is personal data. Do not generate a real person's likeness or voice without consent.
- Pay native-speaker annotators, obtain consent, add content warnings, and let them skip items
- Keep private recordings out of public repositories
- Label synthetic media as synthetic, as every lab in this course labels its data

Notes: Each line is from SAFETY.md or the syllabus working rules. Point students to SAFETY.md for the full list.

---
type: big
title: Check: a text-to-image model scores well on prompt match for English prompts. What three things would you test before saying it works for Hausa prompts?

Notes: Good answers: prompt match on Hausa prompts written by speakers, not translated; whether the images show the culture the prompt names or a generic stereotype; refusal and over-refusal on safe and unsafe Hausa prompts; who judged the images. Day 7's per-language reporting and day 12's controls apply.

---
type: section
title: Part 5: What this means for your paper
subtitle: Three weeks, one task, and a Limitations section

---
title: None of the shared tasks uses video
subtitle: Your system stays the one you built

| Task | Inputs | Where today touches it |
|---|---|---|
| 6 MMCultureQA | Image and spoken or written question | The cascade or native choice for spoken questions |
| 7 CLaS | Text | None directly |
| 9 Framing | News text and images | Image controls from Part 2's table |
| 12 ArtEmotion-28 | Painting and caption | The "media removed" control |
| AfriGuard | Text | Generated-media safety as related work only |

- Do not add a modality tonight. Finish the comparison you planned on day 11.

Notes: Inputs are from the task cards. A team tempted to switch to an omni model now should be told: compare it on development data first, and only if the plan already listed it.

---
title: Where an omni model could help Task 6
subtitle: A spoken question about an image

- Subtask 1 gives an image and a spoken question
- A cascade: ASR, then your subtask 2 system on the transcript
- A native model: image and audio straight in
- Compare them on the same human-recorded questions, on development data, with a paired test
- Report the cascade's WER beside both answer scores

Notes: This repeats day 11's advice with today's terms. The evaluation is the same BERTScore F1 used for the task.

---
title: What to write in Limitations
subtitle: Short, specific, true

- Which modalities your system uses, and which it ignores
- The languages tested, and how the test data was made (recorded, synthetic, translated)
- For any media input: resolution, sampling, and what the model might miss
- What you did not run: a native model, human evaluation, more speakers
- Any generated or synthetic data, and how it was labelled
- Example: "The spoken test questions were read by 12 speakers, all from one city."

Notes: Tomorrow's reviewers will look for exactly these lines. A limitation that names a number ("12 speakers, all from one city") is worth more than a general one.

---
title: Read a technical report like a reviewer
subtitle: Today's reading, Qwen3.5-Omni

| Look for | Why |
|---|---|
| Inputs and outputs | What the model actually takes and makes |
| Training stages and data | Which languages and modalities each stage saw |
| Evaluation setup | Prompts, decoding, which split, which judge |
| Who ran the numbers | The authors, or an independent group |
| One limitation they state | And one they do not |

- Write a claim-evidence table: one claim, the table or figure behind it, and what would make you doubt it

Notes: Exercise 3 asks for this table. Do not treat a technical report as independent validation.

---
type: big
title: Your system reads one image per question. A reviewer asks why you did not use a video or omni model. What do you answer?

Notes: Good answers: the task gives images, not video; an omni model was not in the frozen plan and would be a new comparison; if tested, it would need the same items, the same metric and a paired test; the limitation says so. A paper is judged on whether its comparison is fair, not on the newest model.

---
title: Lab: 40 minutes

- Open `course/tutorials/14_video_omni.ipynb`. NumPy only.
- Sections 1 to 5, together: the clip, sampling offsets, the token budget, interval IoU, diffusion forward and backward
  - Predict each output before you run the cell
- Section 6, in pairs: write two functions until the tests pass
  - `detection_rate`: the share of offsets that see the event
  - `event_lengths_rate`: the same for events of n frames
- Teams who finished their draft: spend the last 15 minutes on Limitations

---
title: Readings

### Before tomorrow
- Your own draft, and your review partner's draft

### For today
- Qwen3.5-Omni Technical Report, 2026. Inputs, outputs, training stages, one results table.
- Ho et al., 2020. Denoising Diffusion Probabilistic Models. Sections 1 and 2.

### Going deeper
- Lipman et al., 2022. Flow Matching for Generative Modeling.
- Rombach et al., 2022. High-Resolution Image Synthesis with Latent Diffusion Models.
- Ho and Salimans, 2022. Classifier-Free Diffusion Guidance.
- Going PLACES, FAccT 2026. Localized red teaming for text-to-image safety.

Notes: Links are in the lecture notes.

---
title: Exit ticket

Write three lines and hand them in.

- The share of offsets that catch a 2-frame event when reading every 8th frame
- One control you would run on any media input to your system
- One line for your Limitations section that names a number

Quiz 14 opens day 15: six questions, ten minutes. Send your full draft to your review partner tonight.
