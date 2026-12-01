type: title
title: Speech, multilingual ASR and audio-language models
subtitle: Day 11 · Week 3
footer: Shamsuddeen Hassan Muhammad and Idris Abdulmumin | AIMS 2026

---
type: big
title: A machine read your training questions aloud. People will read the test questions. What breaks?

Notes: This is the situation in Task 6 subtask 1. Take answers: accents, noise, hesitation, speed, microphones. Keep the list on the board and return to it at the lab result.

---
title: Task 6 subtask 1: a spoken question about an image
subtitle: MMCultureQA, SemEval-2027

| | |
|---|---|
| Input | An image and a spoken question |
| Output | A short text answer |
| Tracks | One per language. Kiswahili and Amharic are open; Afaan Oromo and Somali are announced. |
| Data | Up to 10,000 training and 1,000 development items per track |
| Audio | Synthetic in train and dev. Human recordings at test. |
| Ranked on | BERTScore F1 |

- Subtask 2 is the same task with a written question
- Two decisions for a subtask 1 team: cascade or end-to-end, and how to prepare for human audio

Notes: All rows are from SEMEVAL_TASK.md. The rules on external data and LLM APIs were not stated on the task page; teams should ask in the task's Slack channel.

---
title: Where today sits
subtitle: The third input type, after text and images

| Day | Input | Encoder output |
|---|---|---|
| 7 | Text in many languages | One vector per subword |
| 8, 9 | Image | One vector per patch |
| 10 | Images of documents and charts | One vector per patch, read by an LLM |
| **11** | **Audio** | **One vector per 10 or 20 milliseconds** |
| 12 | Any of them | Evaluation |

- The pattern from days 8 to 10 repeats: an encoder, then a decoder or a classifier on top
- New today: the input is far longer than the output, and nobody tells you which part matches which word

---
type: section
title: Part 1: Signal
subtitle: From air pressure to frames

---
title: Audio is a list of numbers and a sample rate
layout: split

- A microphone measures pressure. Sampling keeps 16,000 measurements per second for most speech models.
- A rate of 16 kHz can represent frequencies up to 8 kHz
- Example: sampled at 16 kHz, a 10 kHz tone gives exactly the samples of a 6 kHz tone
- The sample rate is not stored in the samples. Get it wrong and everything shifts.
- Check the rate, the number of channels, clipping and silence before any modelling

![](figures/11_aliasing.png)

Notes: Half the sample rate is the highest frequency that survives sampling. A tone above it folds back: 16 − 10 = 6 kHz. The figure computes both tones and checks that their samples are equal. A resampler filters out content above the new limit for this reason. Speech keeps most of its information below 8 kHz.

---
title: Relabelling is not resampling
subtitle: Lab: a 440 Hz tone recorded for 1 second at 48 kHz
layout: split

- Read as 48 kHz: 1.0 s at 440 Hz
- Relabelled as 16 kHz: 3.0 s at 146.7 Hz
- Resampled to 16 kHz: 1.0 s at 440 Hz
- Relabelling makes speech slow and low. A model trained at 16 kHz fails with no error message.
- Resample with a library function, which filters before it drops samples

![](figures/11_relabel.png)

Notes: Notebook section 2.

---
title: Short windows turn a waveform into frames
subtitle: The short-time Fourier transform
layout: stack

![](figures/11_stft.png)

- A 25 ms window every 10 ms gives 100 frames per second. Each frame says how much of each frequency is present.

Notes: Lab numbers: 1 second, frame 400 samples, hop 160 samples, 98 full frames, 201 bins from 0 to 8 kHz, 40 Hz apart. The window fades the edges so that cutting the signal does not add false frequencies.

---
title: Mel and log: what a speech model reads
layout: split

- **Mel filters** pool the 201 frequency bins into fewer channels, narrow at low frequencies and wide at high ones
- Example: 1,000 Hz is 1,000 mel, 4,000 Hz is 2,146 mel, 8,000 Hz is 2,840 mel. The top half of the mel range covers 1,800 to 8,000 Hz.
- **Log** compresses loud and quiet into a similar range
- The lab stops at the log-magnitude STFT and has no mel step

![](figures/11_mel.png)

Notes: Mel = 2595 log10(1 + f / 700), the common formula; 1,420 mel, half of 2,840, is about 1,800 Hz. The figure is a synthetic sound drawn by the slide script (seed 42): a gliding pitch with harmonics, two syllables and a noise burst, as 80 mel channels from 0 to 8 kHz with 25 ms windows every 10 ms. wav2vec 2.0 skips hand-built features: a convolutional encoder reads the raw waveform and outputs one vector about every 20 ms.

---
title: Whisper's input, counted
subtitle: Radford et al., 2022
layout: split

- 16 kHz audio in 30-second windows
- 25 ms frames every 10 ms, 80 mel channels
- 30 s × 100 frames = 3,000 frames
- Two convolution layers halve that to 1,500 encoder positions
- A 3-second question uses a tenth of the window. The rest is padding.

![](figures/11_whisper_window.png)

Notes: 3 s × 100 = 300 frames, halved to 150 positions. The figure draws the same counts.

---
type: section
title: Part 2: Models
subtitle: Two ways to get text out of frames

---
title: Frames outnumber characters, and the alignment is hidden
layout: split

- A 3-second question is 300 frames
- Its transcript is perhaps 8 words, or 40 characters
- The training data gives audio and text. It does not say which frames belong to which character.
- Two answers:
  - **CTC**: let every frame vote for a character or a blank, and sum over all the ways the votes can spell the text
  - **Encoder-decoder**: let a text decoder attend over the frames and write one token at a time

![](figures/11_alignments.png)

Notes: The figure shows two of the valid alignments of 12 frames; the slide script checks that both collapse to "sannu". NATIVE SPEAKER CHECK: "sannu" as the Hausa greeting. Draw 12 frames and the word "sannu" on the board and ask the class to assign frames to letters. Every student gives a different answer. All are valid alignments.

---
title: CTC needs a blank and a collapse rule
subtitle: Merge repeated symbols, then remove blanks

| Frame outputs | After merging repeats | After removing blanks |
|---|---|---|
| s s a _ n n _ n u u | s a _ n _ n u | sannu |
| s s a n n n u u | s a n u | sanu |
| _ s _ a n _ n u _ _ | _ s _ a n _ n u _ | sannu |

- The blank separates the two n's of "sannu" (Hausa: hello). Without it they merge.
- Many frame sequences give the same text
- Order matters: merge first, then delete blanks

Notes: Do row 1 on the board. Then ask what "a a _ a b b _" gives: aab. Students write this function in the lab.

---
title: CTC adds up every path that spells the text
layout: split

$$
p(y \mid x) = \sum_{\pi \,:\, \mathrm{collapse}(\pi) = y} \;\prod_{t=1}^{T} p_t(\pi_t)
$$

- Lab: 4 frames, 3 symbols, 81 paths
- Best path: 0.8 × 0.6 × 0.7 × 0.5 = 0.168
- 15 paths collapse to "ab"
- Their total is 0.604
- Each frame is predicted on its own, given the audio. CTC has no language model unless you add one at decoding.

![](figures/11_ctc.png)

Notes: The 15 and the 0.604 are printed by the notebook's test cell. Training uses a dynamic programme over the frames, the forward algorithm, and never lists the paths. Graves et al. 2006.

---
title: Encoder-decoder ASR: Whisper
subtitle: Radford et al., 2022
layout: split

- An audio encoder reads the mel frames. A text decoder attends to them and writes subword tokens.
- The decoder conditions on what it has written, so it is a language model of transcripts
- Trained with supervision on 680,000 hours of audio with transcripts from the web
  - 117,000 of those hours cover 96 languages other than English
- A language token and a task token at the start of the output choose the language and transcription or translation
- The paper reports its own failure modes on long audio: repeat loops, and text that was never spoken

![](figures/11_whisper.png)

Notes: The figure's tokens are written <sw> and <transcribe> for short; Whisper's real special tokens have longer names, see the model card. NATIVE SPEAKER CHECK: "habari ya asubuhi" (Swahili, good morning). The hours are from the Whisper abstract and section 2. The failure modes are in its limitations section. The paper also shows that error rate per language falls as the hours of training audio for that language rise.

---
title: Self-supervised speech: wav2vec 2.0
subtitle: Baevski et al., 2020
layout: split

- Most languages have far more untranscribed audio than transcribed audio
- Pretraining: mask spans of the encoder's latent frames and train the model to pick the true latent among distractors. A contrastive loss, as on day 8.
- Fine-tuning: add a linear layer and train with CTC on a small transcribed set
- The paper's headline: 10 minutes of transcribed English with 53,000 hours of untranscribed audio gives WER 4.8 on clean test speech and 8.2 on the harder set

![](figures/11_wav2vec.png)

Notes: The figure shows three masked frames and two distractors for the drawing; the paper's mask spans and number of distractors differ. The 4.8 and 8.2 are LibriSpeech test-clean and test-other in the wav2vec 2.0 abstract.

---
title: Its multilingual descendants

- **XLS-R**: the same model, pretrained on speech in 128 languages
- **MMS**: one ASR model for 1,107 languages, built on readings of religious texts
- Both give you an encoder that heard many voices and languages before it saw your transcripts
- A language in the pretraining set still needs transcribed speech to fine-tune on

Notes: XLS-R is Babu et al. 2021; MMS is Pratap et al. 2023. MMS's data is read speech in one register.

---
title: Which family for your language?

| | CTC on a self-supervised encoder | Encoder-decoder (Whisper) |
|---|---|---|
| Output | One symbol per frame, collapsed | Tokens, one at a time |
| Language model | None built in | The decoder |
| Typical error | Misspelt words that sound right | Fluent words that were not said |
| Starting point | Pretrained on untranscribed audio, then fine-tuned on a small transcribed set | Trained on transcribed audio. Usable without fine-tuning. |
| Long audio | Any length | 30-second windows |

- These are tendencies that follow from the design. Measure both on your own audio.
- A language on a model's list was seen in training. The list says nothing about its error rate.

Notes: Whisper's language list includes Swahili, Amharic, Hausa, Yoruba and Somali. Check the model card for any other language.

---
type: big
title: Check: a transcript contains a fluent sentence the speaker never said. Which family produced it, and how would you catch it?

Notes: Most likely the encoder-decoder: its decoder is a language model and can write text the audio does not support, as Whisper's limitations section reports for long audio. Catch it by listening to a sample, by flagging transcripts much longer than the audio allows, and by comparing with a CTC system on the same clips.

---
type: section
title: Part 3: Measure and build
subtitle: Error rates, speakers and the data you have

---
title: Worked example: WER by alignment
layout: split

$$
\mathrm{WER} = \frac{S + D + I}{N_{\mathrm{ref}}}
$$

- One deletion, one insertion, one substitution over 4 reference words: WER = 3/4 = 0.75
- Other alignments with 3 edits exist. The total is what the edit distance fixes.
- Reference "yes", hypothesis "yes yes yes": 2 insertions over 1 word. WER = 2.0.

![](figures/11_wer_align.png)

Notes: The slide script computes the edit distance, 3, and checks the coloured alignment against it. Align on the board first. WER above 1 surprises students: the denominator is the reference length and insertions are unbounded.

---
title: WER alone hides what went wrong

| Reference | Hypothesis | WER | CER |
|---|---|---|---|
| habari ya asubuhi | habari za asubuhi | 0.333 | 0.059 |
| ninakupenda | nakupenda | 1.000 | 0.182 |
| Habari ya asubuhi | habari ya asubuhi | 0.333 | 0.059 |
| ƙofa | kofa | 1.000 | 0.250 |

- Swahili packs subject, tense and object into one word, so one slip costs a whole word. Report CER beside WER.
- Row 3 is a capital letter. Lower-casing both sides is a fair rule.
- Row 4 is Hausa "ƙofa" (door) with a plain k. Mapping ƙ to k would hide a consonant the language distinguishes.
- Write the normalisation rules before scoring. Report raw and normalised numbers.

Notes: NATIVE SPEAKER CHECK: the Swahili rows (habari ya/za asubuhi, ninakupenda, nakupenda) and the Hausa ƙofa. All numbers are printed in notebook sections 4 and 6. "Ninakupenda" is "I love you"; "nakupenda" is its common short form. A low WER can still get names, numbers and negation wrong, so count those separately.

---
title: African-language ASR, 1: what the audio carries

- **Tone.** In Yoruba, ọkọ (husband) and ọkọ̀ (vehicle) differ in tone alone. Yoruba spelling marks tone. Standard Hausa spelling does not, so the audio carries what the text omits.
- **Code-switching.** Speakers mix languages inside a sentence, such as Swahili with English. Whisper takes one language token per 30-second window.
- Report your tone-mark policy, and the language of each utterance

Notes: NATIVE SPEAKER CHECK: ọkọ (husband) and ọkọ̀ (vehicle), with their tone marks. If a Yoruba speaker is in the room, ask them to say both words.

---
title: African-language ASR, 2: how much, and from whom
layout: split

- **Hours.** FLEURS has about 12 hours of transcribed speech per language for 102 languages. Whisper trained on 680,000 hours in total.
- **Who is recorded.** Read speech from a few speakers is the easiest to collect and the least like a question asked aloud in a market.
- Report hours and the number of speakers behind every number

![](figures/11_hours.png)

Notes: The figure's 1,219 hours is 117,000 / 96, a mean; Whisper's real hours per language are very uneven. FLEURS: Conneau et al. 2022, abstract. MMS's data is readings of religious texts, which is read speech in one register. Keep claims at this level; the course has measured none of these models.

---
title: Lab result: one training voice does not cover new voices
layout: split

- Toy: three "words", each a pair of tones. A "voice" scales the pitch.
- Trained on one voice:
  - 1.00 on that voice
  - 0.36 on new voices, near chance
- Trained on six voices: 0.69 and 0.50. The model is too simple to hold six voices.
- A feature that ignores the voice: 1.00 on both
- Your dev score on synthetic audio is the first blue bar

![](figures/11_shift.png)

Notes: Notebook 11 section 5, seed 42, 300 clips per bar. The recogniser stores one mean spectrum per word. The voice-invariant feature is the ratio of the two strongest peaks. Pretrained speech encoders that heard many speakers are the learned version of that feature.

---
title: Split by speaker
layout: split

- Two clips from one speaker share a voice, a microphone and a room
- Put them on both sides of a split and the test measures the first bar of the last slide
- Split by speaker, and by recording session where you can
- Report results by language and recording condition, with the number of clips and speakers behind each

![](figures/11_speaker_split.png)

Notes: The figure draws 4 speakers with 3 clips each. A random clip split (seed 42) puts two speakers on both sides.

---
title: Record with consent

- A voice identifies a person. Treat every recording as personal data.
- Ask for consent and say what the audio will be used for
- Record how it may be shared
- Transcribe only. Do not infer identity, emotion or other personal attributes from a voice.

Notes: This includes recordings of classmates made for the exercise.

---
type: section
title: Part 4: Audio-language models
subtitle: A speech encoder in front of an LLM

---
title: The same recipe as day 9, with audio in place of the image

| Part | Day 9: vision-language model | Today: audio-language model |
|---|---|---|
| Encoder | A ViT, one vector per patch | A speech encoder, such as Whisper's, one vector per 20 ms |
| Bridge | A projection into the LLM's embedding space | The same, often with pooling to shorten the sequence |
| Decoder | An LLM that writes text | The same |
| Training | Image-caption pairs, then instructions | Audio-transcript pairs, then spoken instructions |

- Qwen-Audio (Chu et al., 2023) puts a Whisper encoder in front of a language model
- Whisper's 1,500 positions for 30 s are many tokens for an LLM. Pooling trades detail for length.

Notes: The pattern is from the deck's earlier note: Qwen-Audio uses a Whisper encoder with a language model. Ask what the bridge must learn: to map sound into the space the LLM reads words in.

---
title: What one audio-language model is asked to do
layout: split

- Transcribe: the ASR task, with a prompt in place of a task token
- Translate speech into text in another language
- Answer a question asked aloud, with or without an image (Task 6 subtask 1)
- Describe a sound that is not speech
- Each is a different prompt to the same model. Each needs its own evaluation, per language.

![](figures/11_alm.png)

Notes: The prompts in the figure are examples, not any model's fixed wording. The list follows the design, not a measured ranking. Whether any audio-language model handles Kiswahili or Amharic is for the team to measure.

---
title: Speech translation, two ways

| | Cascade: ASR then text translation | Direct: audio to target-language text |
|---|---|---|
| Parts | An ASR model and an MT model | One model |
| Whisper | Transcribe with the transcription task token | The translation task token writes English text from any of its languages |
| Errors | ASR errors pass into translation | No transcript to inspect |
| Data | Transcribed speech and parallel text | Speech paired with translations, which is rarer |

- For a language with little parallel speech, the cascade is often the only route

Notes: Whisper's task tokens are on the encoder-decoder slide. Its translation task produces English only.

---
title: Text-to-speech, in one slide

- The reverse direction: text in, waveform out
- Usually two stages: text to acoustic frames, then a vocoder from frames to waveform
- Task 6's training questions were spoken by a machine. That is why train and test audio differ.
- A synthetic voice is clean, steady and one speaker. Human questions are none of these.
- Synthetic speech can add training data. It cannot stand in for a human test set.

Notes: Keep this short: no shared task asks for speech output. The point is to know where the synthetic training audio came from and what it lacks.

---
title: Cascade or end-to-end?
subtitle: The design choice in Task 6 subtask 1

| | Cascade: ASR, then visual QA on text | End-to-end: audio and image into one model |
|---|---|---|
| Parts | An ASR model and your subtask 2 system | An audio-language model |
| Debugging | Read the transcript | No intermediate text |
| Errors | An ASR error reaches the answer stage | No transcript to get wrong |
| Keeps | Words only | Words, and how they were said |
| Languages | Any language with an ASR model | Languages the audio model was trained on |

- Start with the cascade. It gives you a transcript to inspect and a WER to report.

Notes: Unified audio-language models put a speech encoder in front of an LLM, as day 9 did with images.

---
title: Errors multiply through a cascade
layout: stack

![](figures/11_cascade.png)

- ASR right on 90% of questions; answers right 60% of the time after a right transcript and 20% after a wrong one: 0.9 × 0.6 + 0.1 × 0.2 = 0.56

Notes: The 0.6 and 0.2 are assumed for the example. At 70% the result is 0.48. Right panel: 0.95 to the power 8 is 0.66, so a 5% word error rate leaves a third of 8-word questions with an error. Not every word error changes the answer; that is what the 0.2 stands for.

---
title: Worked example: accuracy and latency, side by side
subtitle: Invented numbers, to show the comparison. Measure your own.
layout: split

- Ceiling: the text system on the written question
- The cascade loses 0.04 to ASR errors: the gap to the ceiling
- The end-to-end model is faster here and less accurate. Neither number says why.
- Report all three rows on the same human-recorded questions, with intervals from day 12

![](figures/11_latency.png)

Notes: Every number in this table is invented for the example; only the 0.56 follows from the previous slide's assumptions. Latency adds across a cascade's stages.

---
title: Speech data for African languages you can start from

- **FLEURS** (Conneau et al., 2022): about 12 hours of read speech per language, 102 languages, the same sentences in each
- **Common Voice** (Ardila et al., 2019): crowdsourced, consented recordings with a documented licence
- **MMS** (Pratap et al., 2023): readings of religious texts for 1,107 languages
- Check each one for your language, the number of speakers and the register before you rely on it
- All three are read speech. A spoken question is not.

Notes: All three sources are in the lecture readings. Coverage per language changes; check the current release.

---
title: A plan for synthetic training audio and human test audio

- Record 30 to 50 development questions with consenting speakers. This is your only estimate of test conditions.
- Score three systems on those recordings:
  - the text system on the written question (the ceiling)
  - the cascade
  - the end-to-end model, if you have one
- Measure WER and CER on synthetic and on human audio. The gap is the shift.
- Prefer an ASR model pretrained on human speech to one trained on the synthetic audio
- If you fine-tune on synthetic audio, vary speed and add noise, and check on the human set that it helped
- Freeze this plan on day 12 with the rest of your experiment plan

Notes: The first sub-bullet gives the answer rate with a perfect transcript. The difference between it and the cascade is the cost of ASR errors.

---
type: big
title: Your cascade has a transcript to score. Your end-to-end model has none. How do you compare them fairly?

Notes: Compare on the task metric, BERTScore F1 of the final answer, on the same human-recorded questions. WER is a diagnostic for the cascade only. Add the text-question ceiling as a third row. Ask what sample size makes a difference believable: day 12 covers paired tests and intervals.

---
title: Lab: 40 minutes

- Open `course/tutorials/11_speech.ipynb`. NumPy only.
- Sections 1 to 5, together:
  - STFT of a tone; relabel and resample
  - read a CTC output; align a transcript and count S, D, I
  - train on one voice, test on new voices; cascade arithmetic
- Section 6, in pairs: write two functions until the tests pass
  - `ctc_collapse(path, blank)`
  - `cer(ref, hyp)` with a rule for an empty reference
- The audio is synthetic tones. The lab transcribes no speech.

---
title: Readings

### Before the next session (20 minutes)
- Radford et al., 2022. Whisper. Sections 1 and 2, and the limitations.

### For Task 6 teams
- Baevski et al., 2020. wav2vec 2.0. Pratap et al., 2023. MMS.
- Conneau et al., 2022. FLEURS. Ardila et al., 2019. Common Voice.
- Chu et al., 2023. Qwen-Audio.

### Going deeper
- Graves et al., 2006. Connectionist Temporal Classification.
- Babu et al., 2021. XLS-R.

Notes: Links are in the lecture notes. Day 14 returns to audio inside omni models that read video and sound together.

---
title: Exit ticket

Write three lines and hand them in.

- One number from the lab and what it shows
- One way the tone toy differs from human speech
- For Task 6 teams: cascade or end-to-end first, and why. For others: where a train-test shift could hide in your own task.

Quiz 11 opens the next session: six questions, ten minutes.
