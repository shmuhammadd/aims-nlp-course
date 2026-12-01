# Quiz 14 — Video, omni models and generative media

[Course home](../../README.md) · [Lecture notes](../lectures/14_video_omni.md) · Sat at the start of day 15 · 10 minutes · 10 points · closed book

**1. (1 point)** A 24-frame clip has an event in frame 9 only. A model reads every 4th frame, starting at a random offset. In what share of offsets does it see the event?

- A. 1/24
- B. 1/6
- C. 1/4
- D. 1

**2. (1 point)** A model gives the same answer to "did the person sit down or stand up?" on a clip and on the same clip reversed. What does this show?

- A. The model is robust.
- B. The answer does not depend on the frame order the model read.
- C. The clip is too short.
- D. The model used the audio.

**3. (1 point)** In diffusion training, what does the network learn to predict from the noisy input and the noise level?

- A. The caption.
- B. The next frame.
- C. The noise that was added.
- D. The noise level.

**4. (1 point)** Which of these is a generative model?

- A. CLIP, trained with a contrastive loss.
- B. The forward noising process on its own.
- C. A diffusion model with a trained denoiser and a sampling loop.
- D. An image encoder with pooled patch tokens.

**5. (3 points)** A clip lasts 20 seconds. A model samples 2 frames a second at 256 tokens a frame.

a. Compute the visual tokens. (1)
b. Compute them after 2 × 2 pooling of patch tokens within each frame. (1)
c. Name one thing the pooling can lose and one thing a lower frame rate can lose. (1)

**6. (3 points)** The true interval of an event is (4, 6) seconds.

a. Compute the interval IoU of the prediction (5, 7). (1)
b. Compute the interval IoU of the prediction (0, 20). (1)
c. A system answers (0, 20) for every question and is "right" every time, because the event is always inside. Which metric exposes it, and what should the paper report? (1)
