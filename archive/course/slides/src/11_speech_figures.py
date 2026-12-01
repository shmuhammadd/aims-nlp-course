"""Figures for lecture 9. Same tone, CTC matrix and voice toy as tutorial 9 (seed 42, same order of random draws)."""
from figstyle import *

rng = np.random.default_rng(42)
sr = 16000; t = np.arange(sr) / sr
wave = .5 * np.sin(2 * np.pi * 440 * t) + .01 * rng.normal(size=sr)
frame_length, hop = 400, 160
frames = np.stack([wave[i:i + frame_length] for i in range(0, len(wave) - frame_length + 1, hop)])
spectrum = np.abs(np.fft.rfft(frames * np.hanning(frame_length), axis=1))
freqs = np.fft.rfftfreq(frame_length, 1 / sr)

# 1. One 25 ms frame under its window, and the spectrum it gives.
fig, axes = new_fig(wide=True, ncols=2, height=4.2)
ms = np.arange(frame_length) / sr * 1000
axes[0].plot(ms, frames[0], color=GREY, linewidth=1.5, label="samples")
axes[0].plot(ms, frames[0] * np.hanning(frame_length), color=BLUE, label="after the window")
axes[0].set_xlabel("time in one frame (ms)"); axes[0].set_ylabel("amplitude"); axes[0].legend(loc="upper right"); axes[0].set_ylim(-0.6, 0.95)
axes[0].set_title("400 samples = 25 ms")
axes[1].plot(freqs[:60], np.log(spectrum.mean(0) + 1e-8)[:60], color=PINK)
axes[1].axvline(440, color=GREY, linestyle=":", linewidth=1.5); axes[1].text(480, 2.5, "440 Hz", color=GREY, fontsize=14)
axes[1].set_xlabel("frequency (Hz), bins 40 Hz apart"); axes[1].set_ylabel("log magnitude"); axes[1].set_title(f"{spectrum.shape[0]} frames of {spectrum.shape[1]} bins")
save(fig, "11_stft")

# 2. CTC frame probabilities from the notebook, with the best symbol in each frame outlined.
symbols = ["_", "a", "b"]
P = np.array([[.1, .8, .1], [.6, .3, .1], [.2, .1, .7], [.5, .1, .4]])
fig, ax = new_fig(height=4.2)
ax.imshow(P.T, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for f in range(4):
    for k in range(3):
        ax.text(f, k, f"{P[f, k]:.1f}", ha="center", va="center", fontsize=15, color="white" if P[f, k] > .5 else "black")
    ax.add_patch(plt.Rectangle((f - .5, P[f].argmax() - .5), 1, 1, fill=False, edgecolor=PINK, linewidth=3))
ax.set_xticks(range(4), [f"frame {f + 1}" for f in range(4)]); ax.set_yticks(range(3), ["blank", "a", "b"])
for s in ax.spines.values(): s.set_visible(False)
ax.set_title(r"Best path a _ b _  $\rightarrow$  ab")
save(fig, "11_ctc")

# 3. One voice in training, new voices at test (the notebook's section 5, same draws).
ratios = [1.5, 2.0, 2.5]; clip_t = np.arange(4000) / sr
def magnitude(word, voice):
    f0 = 200 * voice
    x = np.sin(2 * np.pi * f0 * clip_t) + np.sin(2 * np.pi * f0 * ratios[word] * clip_t) + .3 * rng.normal(size=len(clip_t))
    return np.abs(np.fft.rfft(x * np.hanning(len(x))))
def clip(word, voice):
    s = np.log(magnitude(word, voice) + 1e-3); return s - s.mean()
def ratio_guess(word, voice):
    m = magnitude(word, voice); i = int(m.argmax()); m[max(i - 5, 0):i + 6] = 0; j = int(m.argmax())
    return int(np.abs(np.array(ratios) - max(i, j) / min(i, j)).argmin())
def ratio_accuracy(voices, n=300):
    w = rng.integers(0, 3, n); v = rng.choice(voices, n); return float(np.mean([ratio_guess(a, b) == a for a, b in zip(w, v)]))
def dataset(voices, n):
    w = rng.integers(0, 3, n); v = rng.choice(voices, n); return np.array([clip(a, b) for a, b in zip(w, v)]), w
def train(voices, n=150):
    F, w = dataset(voices, n); return np.array([F[w == k].mean(0) for k in range(3)])
def accuracy(centroids, voices, n=300):
    F, w = dataset(voices, n); return float(((F @ centroids.T / np.linalg.norm(centroids, axis=1)).argmax(1) == w).mean())
new_voices = np.linspace(.8, 1.3, 11)
one_voice = train([1.0]); many_voices = train(np.linspace(.8, 1.3, 6))
rows = [(accuracy(one_voice, [1.0]), accuracy(one_voice, new_voices)), (accuracy(many_voices, [1.0]), accuracy(many_voices, new_voices)),
        (ratio_accuracy([1.0]), ratio_accuracy(new_voices))]
print("voice toy", rows)
fig, ax = new_fig()
x = np.arange(3)
ax.bar(x - .2, [r[0] for r in rows], .38, color=BLUE, label="training voice"); ax.bar(x + .2, [r[1] for r in rows], .38, color=PINK, label="new voices")
for i, r in enumerate(rows):
    ax.text(i - .2, r[0] + .02, f"{r[0]:.2f}", ha="center", fontsize=13); ax.text(i + .2, r[1] + .02, f"{r[1]:.2f}", ha="center", fontsize=13)
ax.axhline(1 / 3, color=GREY, linestyle=":", linewidth=1.5); ax.text(2.6, 1 / 3 + .02, "chance", color=GREY, fontsize=13, ha="right")
ax.set_xticks(x, ["trained on\none voice", "trained on\nsix voices", "voice-invariant\nfeature"]); ax.set_ylabel("accuracy on 300 toy clips")
ax.set_ylim(0, 1.3); ax.set_yticks([0, .5, 1]); ax.legend(loc="upper left", ncols=2)
save(fig, "11_shift")

# 4. Cascade arithmetic: answers correct = p*0.6 + (1-p)*0.2 (assumed rates), and whole-question accuracy (1-w)^L.
fig, axes = new_fig(wide=True, ncols=2, height=4.3)
p = np.linspace(0, 1, 101)
axes[0].plot(p, p * .6 + (1 - p) * .2, color=BLUE)
for q in [.9, .7]:
    axes[0].plot(q, q * .6 + (1 - q) * .2, "o", color=PINK, markersize=9); axes[0].text(q - .03, q * .6 + (1 - q) * .2 + .03, f"{q * .6 + (1 - q) * .2:.2f}", ha="right", fontsize=14)
axes[0].set_xlabel("share of questions transcribed correctly"); axes[0].set_ylabel("share of answers correct"); axes[0].set_ylim(0, .7)
axes[0].set_title("Assumed: 0.6 after a right transcript, 0.2 after a wrong one", fontsize=13)
L = np.arange(1, 16)
for w, colour in [(.05, BLUE), (.10, VIOLET), (.20, PINK)]:
    axes[1].plot(L, (1 - w) ** L, color=colour, marker="o", markersize=4, label=f"word error rate {w:.2f}")
axes[1].set_xlabel("words in the question"); axes[1].set_ylabel("whole question correct"); axes[1].set_ylim(0, 1.05); axes[1].legend(loc="upper right")
axes[1].set_title(r"$(1-w)^L$ if word errors are independent", fontsize=13)
save(fig, "11_cascade")


# Figures added for the slides of Parts 1 to 4. A fresh seed-42 generator keeps the notebook's draws above unchanged.
from matplotlib.patches import Rectangle

g = np.random.default_rng(42)

# 5. Slide 6: sampled at 16 kHz, a 10 kHz tone gives the same samples as a 6 kHz tone (aliasing).
n = np.arange(17); ts = n / 16000; tc = np.linspace(0, 1e-3, 2000)
hi, lo = np.cos(2 * np.pi * 10000 * ts), np.cos(2 * np.pi * 6000 * ts)
assert np.allclose(hi, lo)
fig, ax = new_fig(height=4.4)
ax.plot(tc * 1000, np.cos(2 * np.pi * 10000 * tc), color=PINK, lw=1.5, label="10 kHz tone")
ax.plot(tc * 1000, np.cos(2 * np.pi * 6000 * tc), color=BLUE, lw=2, ls="--", label="6 kHz tone")
ax.plot(ts * 1000, hi, "o", color="black", markersize=8, label="16 kHz samples")
ax.set_xlabel("time (ms)"); ax.set_ylabel("amplitude"); ax.set_ylim(-1.2, 1.9); ax.set_yticks([-1, 0, 1])
ax.legend(loc="upper center", ncols=2, fontsize=13)
save(fig, "11_aliasing")

# 6. Slide 7: the first 10 ms of the 48 kHz tone read three ways (notebook section 2).
wave48 = .5 * np.sin(2 * np.pi * 440 * np.arange(48000) / 48000)
fig, axes = new_fig(nrows=3, height=5.0, sharex=True)
for ax, (label, x, rate, colour) in zip(axes, [("read as 48 kHz: 440 Hz", wave48, 48000, BLUE),
                                              ("relabelled 16 kHz: 146.7 Hz", wave48, 16000, PINK),
                                              ("resampled 16 kHz: 440 Hz", wave48[::3], 16000, GREEN)]):
    k = int(0.010 * rate)
    ax.plot(np.arange(k) / rate * 1000, x[:k], color=colour)
    ax.set_yticks([]); ax.set_ylim(-0.6, 0.9); ax.text(0, 0.62, label, fontsize=14, color=colour)
axes[-1].set_xlabel("time the code believes (ms)")
save(fig, "11_relabel")

# 7. Slide 9: a synthetic voiced sound (gliding pitch with harmonics, two syllables, a noise burst), its waveform and log-mel spectrogram.
sr = 16000; T = np.arange(int(1.2 * sr)) / sr
f0 = 120 + 80 * T / T[-1]; phase = 2 * np.pi * np.cumsum(f0) / sr
voiced = sum(np.sin(h * phase) / h for h in range(1, 15))
env = np.exp(-((T - 0.3) / 0.12) ** 2) + np.exp(-((T - 0.95) / 0.12) ** 2)
burst = (np.abs(T - 0.62) < 0.06) * g.normal(size=len(T)) * 0.6
signal = voiced * env * 0.4 + burst + 0.01 * g.normal(size=len(T))
fr = np.stack([signal[i:i + 400] * np.hanning(400) for i in range(0, len(signal) - 400 + 1, 160)])
power = np.abs(np.fft.rfft(fr, axis=1)) ** 2
mel = lambda f: 2595 * np.log10(1 + f / 700)
inv = lambda m: 700 * (10 ** (m / 2595) - 1)
edges = inv(np.linspace(0, mel(8000), 82)); bins = np.fft.rfftfreq(400, 1 / sr)
fb = np.array([np.clip(np.minimum((bins - edges[i]) / (edges[i + 1] - edges[i]), (edges[i + 2] - bins) / (edges[i + 2] - edges[i + 1])), 0, None) for i in range(80)])
logmel = np.log(power @ fb.T + 1e-6)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.0, 5.0), gridspec_kw={"height_ratios": [1, 2]})
a1.plot(T, signal, color=GREY, lw=0.6); a1.set_xlim(0, T[-1]); a1.set_yticks([]); a1.set_ylabel("wave"); a1.set_xticks([])
a2.imshow(logmel.T, origin="lower", aspect="auto", cmap="magma", extent=(0, T[-1], 0, 80))
a2.set_xlabel("time (s)"); a2.set_ylabel("mel channel"); a2.set_yticks([0, 40, 80])
a2.text(0.62, 82, "noise burst", color="black", va="bottom", ha="center", fontsize=14)
save(fig, "11_mel")

# 8. Slide 10: Whisper's 30-second window, counted.
fig, ax = diagram(wide=False, height=4.6, xlim=(0, 12), ylim=(0, 10))
ax.add_patch(Rectangle((0.5, 7.4), 11, 1.3, fc="white", ec=GREY, lw=2))
ax.add_patch(Rectangle((0.5, 7.4), 1.1, 1.3, fc=PINK))
ax.text(1.05, 9.1, "3 s", ha="center", fontsize=14, color=PINK); ax.text(6.6, 8.05, "padding, 27 s", ha="center", fontsize=14, color=GREY)
ax.text(6, 9.1, "30 s at 16 kHz", ha="center", fontsize=14)
box(ax, 2, 4.6, 8, 1.4, "80 mel × 3,000 frames", BLUE, size=15)
box(ax, 2, 1.7, 8, 1.4, "1,500 encoder positions", NAVY, size=15)
arrow(ax, 6, 7.35, 6, 6.05); arrow(ax, 6, 4.55, 6, 3.15, text="")
ax.text(6.3, 3.85, "2 conv layers halve it", fontsize=14, color=GREY, va="center")
ax.text(6, 0.6, "question: 300 frames, 150 positions", ha="center", fontsize=14, color=PINK)
save(fig, "11_whisper_window")


# 9. Slide 12: two alignments of 12 frames that both collapse to "sannu".
def collapse(path, blank="_"):
    out = [c for k, c in enumerate(path) if k == 0 or c != path[k - 1]]
    return "".join(c for c in out if c != blank)


paths = ["ssaa_nn_nnuu", "_sa__n_nnu__"]
assert all(collapse(p) == "sannu" for p in paths)
colours = {"s": BLUE, "a": VIOLET, "n": NAVY, "u": GREEN, "_": GREY}
fig, ax = diagram(wide=False, height=4.4, xlim=(0, 12.6), ylim=(0, 9))
for r, p in enumerate(paths):
    y = 6.2 - r * 3.4
    ax.text(0.1, y + 1.2, f"path {r + 1}", fontsize=14, color=GREY)
    for k, c in enumerate(p):
        ax.add_patch(Rectangle((0.1 + k * 0.85, y), 0.8, 0.8, fc=colours[c], ec="white"))
        ax.text(0.5 + k * 0.85, y + 0.4, c, ha="center", va="center", color="white", fontsize=15, weight="bold")
    arrow(ax, 5.2, y - 0.1, 5.2, y - 0.7, color=GREY)
    ax.text(5.5, y - 0.45, '"sannu"', fontsize=15, va="center", color=NAVY, weight="bold")
ax.text(0.1, 8.6, "12 frames, one symbol each; _ is the blank", fontsize=14)
save(fig, "11_alignments")

# 10. Slide 15: Whisper as an encoder-decoder; special tokens choose language and task.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
box(ax, 0.3, 0.6, 4.6, 1.3, "log-mel, 30 s", GREY, size=14)
box(ax, 0.3, 3.0, 4.6, 3.6, "audio\nencoder", BLUE, size=16)
box(ax, 6.6, 3.0, 5.1, 3.6, "text\ndecoder", NAVY, size=16)
arrow(ax, 2.6, 1.95, 2.6, 2.95); arrow(ax, 4.95, 4.8, 6.55, 4.8, text="attend", size=13)
ax.text(6.6, 8.6, "<sw> <transcribe>", fontsize=14, color=PINK)
ax.text(6.6, 7.6, "habari ya asubuhi", fontsize=14)
arrow(ax, 9.1, 6.65, 9.1, 7.35)
ax.text(6.6, 1.6, "pink: language and task", fontsize=13, color=PINK)
save(fig, "11_whisper")

# 11. Slide 16: wav2vec 2.0 pretraining. Masked latent frames; the context vector must pick the true latent.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
x = np.linspace(0.3, 11.7, 600); ax.plot(x, 0.9 + 0.4 * np.sin(x * 9) * np.sin(x * 0.9) ** 2, color=GREY, lw=1)
ax.text(0.3, 0.1, "raw waveform", fontsize=13, color=GREY)
box(ax, 0.3, 2.0, 11.4, 1.0, "convolutional encoder", BLUE, size=14)
masked = {3, 4, 5}
for k in range(8):
    box(ax, 0.4 + k * 1.42, 3.6, 1.2, 1.0, "mask" if k in masked else "z", GREY if k in masked else VIOLET, size=13)
ax.text(11.7, 4.85, "one per 20 ms", fontsize=13, ha="right", color=VIOLET)
box(ax, 0.3, 5.5, 11.4, 1.0, "Transformer", NAVY, size=14)
arrow(ax, 6.1, 6.55, 6.1, 7.3)
ax.text(6.1, 7.55, "which z was masked here?", ha="center", fontsize=14)
for k, (lab, c) in enumerate([("true z", GREEN), ("distractor", PINK), ("distractor", PINK)]):
    box(ax, 1.6 + k * 3.2, 8.4, 2.8, 1.0, lab, c, size=13)
save(fig, "11_wav2vec")

# 12. Slide 21: the WER alignment, coloured by operation, checked against the edit distance.
ref, hyp = "the lab opens today".split(), "lab opens on monday".split()
D = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=int); D[:, 0] = np.arange(len(ref) + 1); D[0, :] = np.arange(len(hyp) + 1)
for i in range(1, len(ref) + 1):
    for j in range(1, len(hyp) + 1):
        D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
cols = [("the", "", "D"), ("lab", "lab", "ok"), ("opens", "opens", "ok"), ("", "on", "I"), ("today", "monday", "S")]
assert sum(o != "ok" for *_, o in cols) == D[-1, -1] == 3
opc = {"D": PINK, "I": VIOLET, "S": ORANGE, "ok": GREEN}
fig, ax = diagram(wide=False, height=4.4, xlim=(0, 12), ylim=(0, 7))
for c, lab in enumerate(["reference", "hypothesis", "operation"]):
    ax.text(0.2 + c * 4.0, 6.4, lab, fontsize=15, weight="bold")
for k, (a, b, o) in enumerate(cols):
    y = 5.0 - k * 1.15
    ax.add_patch(Rectangle((0, y), 12, 1.0, fc=opc[o], alpha=0.18 if o == "ok" else 0.3, ec="none"))
    ax.text(0.2, y + 0.5, a or "–", va="center", fontsize=16)
    ax.text(4.2, y + 0.5, b or "–", va="center", fontsize=16)
    ax.text(8.2, y + 0.5, {"D": "deletion", "I": "insertion", "S": "substitution", "ok": "match"}[o], va="center",
            fontsize=16, color=opc[o], weight="bold")
save(fig, "11_wer_align")

# 13. Slide 24: hours of transcribed speech, from FLEURS (Conneau et al., 2022) and Whisper (Radford et al., 2022).
rows = [("FLEURS,\nper language", 12, PINK), ("Whisper, mean per\nnon-English language", 117000 / 96, VIOLET),
        ("Whisper,\nnon-English", 117000, BLUE), ("Whisper,\nall", 680000, NAVY)]
fig, ax = new_fig(height=4.8)
for i, (lab, h, c) in enumerate(rows):
    ax.barh(i, h, color=c); ax.text(h * 1.3, i, f"{h:,.0f} h", va="center", fontsize=14)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=13); ax.invert_yaxis()
ax.set_xscale("log"); ax.set_xlim(1, 3e8); ax.set_xticks([10, 1e3, 1e5], ["10", "1,000", "100,000"])
ax.set_xlabel("hours of transcribed audio (log scale)")
save(fig, "11_hours")

# 14. Slide 26: a clip-level split against a speaker-level split. Four speakers, three clips each.
spk = {"A": BLUE, "B": VIOLET, "C": PINK, "D": GREEN}
clips = [s for s in "ABCD" for _ in range(3)]
row_test = set(g.choice(12, 3, replace=False).tolist())
fig, ax = diagram(wide=False, height=4.4, xlim=(0, 12), ylim=(0, 9))
for r, (title, test) in enumerate([("split by clip", row_test), ("split by speaker", {9, 10, 11})]):
    y = 6.6 - r * 4.0
    ax.text(0.2, y + 1.3, title, fontsize=15, weight="bold")
    for side, (xs, members) in enumerate([(0.2, [k for k in range(12) if k not in test]), (8.0, sorted(test))]):
        for m, k in enumerate(members):
            ax.add_patch(Rectangle((xs + m * 0.82, y), 0.72, 0.8, fc=spk[clips[k]]))
            ax.text(xs + m * 0.82 + 0.36, y + 0.4, clips[k], ha="center", va="center", color="white", fontsize=14, weight="bold")
        ax.text(xs, y - 0.55, ["train", "test"][side], fontsize=14, color=GREY)
both = sorted({clips[k] for k in row_test} & {clips[k] for k in range(12) if k not in row_test})
ax.text(0.2, 1.0, f"by clip: speakers {', '.join(both)} on both sides", fontsize=14, color=RED)
save(fig, "11_speaker_split")

# 15. Slide 30: one audio-language model, many prompts.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
box(ax, 0.3, 0.5, 3.4, 1.2, "audio", GREY, size=15)
box(ax, 0.3, 2.6, 3.4, 1.6, "speech\nencoder", BLUE, size=15)
box(ax, 0.3, 5.1, 3.4, 1.2, "bridge, pool", VIOLET, size=14)
box(ax, 4.9, 5.1, 3.0, 3.8, "LLM", NAVY, size=17)
arrow(ax, 2.0, 1.75, 2.0, 2.55); arrow(ax, 2.0, 4.25, 2.0, 5.05); arrow(ax, 3.75, 5.7, 4.85, 5.7)
ax.text(2.0, 7.0, "1,500 positions\nper 30 s", ha="center", fontsize=13, color=GREY)
for k, (prompt) in enumerate(["Transcribe.", "Translate to English.", "Answer the question.", "Describe the sound."]):
    ax.text(4.9, 3.6 - k * 0.95, prompt, fontsize=14, color=PINK)
arrow(ax, 6.4, 4.3, 6.4, 5.05, color=PINK)
arrow(ax, 7.95, 7.0, 8.7, 7.0); ax.text(8.8, 7.0, "text", fontsize=15, va="center")
save(fig, "11_alm")

# 16. Slide 35: the latency table as timelines. Invented numbers from the slide.
fig, ax = diagram(wide=False, height=4.4, xlim=(0, 12), ylim=(0, 9))
scale = 4.0  # x units per second
rows = [("ceiling, written question", [("text 1.2 s", 1.2, NAVY)], "0.60"), ("cascade", [("ASR 0.6", 0.6, PINK), ("text 1.2 s", 1.2, NAVY)], "0.56"),
        ("end-to-end audio-language model", [("ALM 1.4 s", 1.4, BLUE)], "0.52")]
for r, (lab, parts, acc) in enumerate(rows):
    y = 6.6 - r * 2.3
    ax.text(0.1, y + 1.2, f"{lab}: accuracy {acc}", fontsize=14)
    x0 = 0.1
    for name, s, c in parts:
        box(ax, x0, y, s * scale - 0.05, 0.9, name, c, size=13); x0 += s * scale
    ax.text(x0 + 0.15, y + 0.45, f"{sum(p[1] for p in parts):.1f} s", fontsize=14, va="center")
ax.text(0.1, 0.3, "invented numbers, as on the slide", fontsize=13, color=GREY)
save(fig, "11_latency")
