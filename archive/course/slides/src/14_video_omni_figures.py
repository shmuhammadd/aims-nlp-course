"""Figures for lecture 14. The clip, the token arithmetic and the 1-D diffusion toy repeat tutorial 14 (seed 42)."""
from figstyle import *

# The tutorial's clip: a 24-frame video whose marker event starts at frame 7.
def caught(length, stride, start=7, frames=24):
    event = set(range(start, min(start + length, frames)))
    return sum(bool(event & set(range(o, frames, stride))) for o in range(stride)) / stride

# 1. Share of sampling offsets that see an event, by event length and stride.
fig, ax = new_fig()
lengths = np.arange(1, 9)
for stride, colour in [(2, BLUE), (4, VIOLET), (8, PINK)]:
    ax.plot(lengths, [caught(n, stride) for n in lengths], marker="o", color=colour, label=f"every {stride}th frame")
ax.set_xlabel("event length (frames)"); ax.set_ylabel("share of offsets that see it")
ax.set_ylim(0, 1.05); ax.set_title("Short events fall between samples"); ax.legend(loc="lower right")
save(fig, "14_sampling")

# 2. Tokens for one minute of video, by frame rate and pooling.
fig, ax = new_fig()
fps = np.array([0.5, 1, 2, 4, 8])
for per_frame, pool, colour, label in [(256, 1, PINK, "256 per frame"), (196, 1, BLUE, "196 per frame"), (196, 2, VIOLET, "196, pooled 2x2")]:
    ax.plot(fps, 60 * fps * per_frame / pool ** 2, marker="o", color=colour, label=label)
ax.axhline(32768, color=GREY, linestyle="--", linewidth=1.5)
ax.text(0.55, 36000, "a 32k-token context", color=GREY, fontsize=13)
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks(fps, ["0.5", "1", "2", "4", "8"])
ax.set_xlabel("frames per second"); ax.set_ylabel("visual tokens, one minute")
ax.set_title("A minute of video fills a context"); ax.legend(loc="upper left")
save(fig, "14_budget")

# 3. The 1-D diffusion toy: data at -1 and +1, noised forward, sampled backward with the exact denoiser.
rng = np.random.default_rng(42)

def denoise(xt, ab, means=np.array([-1.0, 1.0])):
    logw = -(xt[:, None] - np.sqrt(ab) * means[None, :]) ** 2 / (2 * (1 - ab))
    w = np.exp(logw - logw.max(axis=1, keepdims=True)); w /= w.sum(axis=1, keepdims=True)
    return w @ means

x0 = rng.choice([-1.0, 1.0], size=2000)
fig, axes = new_fig(wide=True, ncols=3, height=4.2, sharey=True)
bins = np.linspace(-3.5, 3.5, 60)
for ax, ab in zip(axes, [.99, .5, .01]):
    xt = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * rng.normal(size=x0.shape)
    ax.hist(xt, bins=bins, color=BLUE); ax.set_title(f"forward, ᾱ = {ab}"); ax.set_xlabel("x")
axes[0].set_ylabel("samples")
save(fig, "14_forward")

schedule = np.linspace(0.02, 0.98, 25)
x = rng.normal(size=500)
snapshots = {0: x.copy()}
for i, ab in enumerate(schedule):
    x0_hat = denoise(x, ab)
    eps_hat = (x - np.sqrt(ab) * x0_hat) / np.sqrt(1 - ab)
    ab_next = schedule[i + 1] if i + 1 < len(schedule) else 1.0
    x = np.sqrt(ab_next) * x0_hat + np.sqrt(1 - ab_next) * eps_hat
    if i + 1 in (12, 25):
        snapshots[i + 1] = x.copy()
assert np.mean(np.minimum(abs(x - 1), abs(x + 1)) < 0.05) > 0.95
fig, axes = new_fig(wide=True, ncols=3, height=4.2, sharey=True)
for ax, (step, xs) in zip(axes, snapshots.items()):
    ax.hist(xs, bins=bins, color=VIOLET); ax.set_title(f"reverse, after {step} of 25 steps"); ax.set_xlabel("x")
axes[0].set_ylabel("samples")
save(fig, "14_reverse")


# Figures added for the slides on every part. Numbers come from the tutorial's arrays (seed 42) or from the slides' own
# arithmetic; anything else is labelled "illustrative" in the figure.
from matplotlib.patches import Rectangle

video = np.zeros((24, 16, 32, 3))   # the tutorial's clip: a white square moving right, a red marker in frame 7
for f in range(24):
    video[f, 6:10, f:f + 4, :] = 1
video[7, 0:4, 0:4] = [1, 0, 0]


def strip(ax, x, y, w, h, colour, text="", size=13, tc="white"):
    ax.add_patch(Rectangle((x, y), w, h, fc=colour, ec="white", lw=1.5))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=tc, weight="bold")


# 5. The whole clip, frame by frame: the marker is in frame 7 only.
fig, axes = plt.subplots(6, 4, figsize=(6.0, 5.0))
for f, ax in enumerate(axes.flat):
    ax.imshow(video[f] * 0.85 + 0.1 * (video[f].sum(-1, keepdims=True) == 0), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(f == 7); s.set_color(RED); s.set_linewidth(3)
    ax.set_title(f"frame {f}", fontsize=13, color=RED if f == 7 else "black", weight="bold" if f == 7 else "normal", pad=2)
save(fig, "14_clip")

# 6. Which frames each sampling offset reads at stride 4, against the one-frame event.
fig, ax = diagram(wide=False, height=4.2, xlim=(-4.2, 24.5), ylim=(-1.6, 4.6))
for offset in range(4):
    y = 3 - offset
    read = set(range(offset, 24, 4))
    for f in range(24):
        strip(ax, f, y, 1, 0.8, (RED if f == 7 else BLUE) if f in read else "#D9D9F3")
    ax.text(-0.3, y + 0.4, f"offset {offset}", ha="right", va="center", fontsize=13)
ax.add_patch(Rectangle((7, 0), 1, 3.8, fill=False, ec=RED, lw=2.5))
ax.text(7.5, 4.0, "event", ha="center", fontsize=13, color=RED, weight="bold")
for f in range(0, 24, 4):
    ax.text(f + 0.5, -0.35, str(f), ha="center", va="top", fontsize=13)
ax.text(12, -1.1, "frame", ha="center", va="top", fontsize=13)
save(fig, "14_stride")

# 7. Where the square is in each frame, for the clip and for the clip reversed.
def centre(frames):
    return [np.where(im.min(axis=-1) > .9)[1].mean() for im in frames]

fig, ax = new_fig(height=4.4)
ax.plot(range(24), centre(video), color=BLUE, marker="o", markersize=5, label="clip: moves right")
ax.plot(range(24), centre(video[::-1]), color=PINK, marker="o", markersize=5, label="reversed: moves left")
ax.set_xlabel("position in the sequence"); ax.set_ylabel("square's column (pixels)")
ax.legend(loc="upper center")
ax.set_ylim(0, 34)
save(fig, "14_reversal")

# 8. One 224 x 224 frame in 16 x 16 patches gives a 14 x 14 grid: 196 tokens.
fig, ax = diagram(wide=False, height=4.6, xlim=(0, 12), ylim=(0, 10))
side = 5.6
for i in range(15):
    ax.plot([0.5, 0.5 + side], [3 + i * side / 14] * 2, color="white", lw=1)
    ax.plot([0.5 + i * side / 14] * 2, [3, 3 + side], color="white", lw=1)
ax.add_patch(Rectangle((0.5, 3), side, side, fc=VIOLET, ec=NAVY, lw=2, zorder=0))
ax.add_patch(Rectangle((0.5, 3 + side - side / 14), side / 14, side / 14, fc=PINK, ec="white", zorder=1))
ax.text(0.5 + side / 2, 2.4, "224 × 224 frame", ha="center", va="top", fontsize=14)
ax.text(0.5 + side / 2, 1.5, "one patch: 16 × 16", ha="center", va="top", fontsize=14, color=PINK)
arrow(ax, 6.5, 5.8, 8.0, 5.8, color=NAVY)
for k in range(8):
    strip(ax, 8.6, 8.4 - k * 0.75, 2.6, 0.6, PINK if k == 0 else BLUE)
ax.text(9.9, 2.2, "...", ha="center", fontsize=20, rotation=90)
ax.text(9.9, 1.2, f"{14 * 14} tokens", ha="center", va="top", fontsize=15, weight="bold", color=NAVY)
ax.text(9.9, 9.3, "tokens", ha="center", fontsize=14)
save(fig, "14_patches")

# 9. Pooling across neighbouring frames: 8 frames of 196 tokens become 4, and the mean of frames 2 and 3 forgets their order.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for k in range(8):
    strip(ax, 0.3 + k * 1.45, 8.2, 1.25, 1.0, BLUE, f"f{k}")
for k in range(4):
    strip(ax, 0.3 + k * 2.9 + 0.7, 5.6, 1.45, 1.0, VIOLET, "196")
    for j in range(2):
        arrow(ax, 0.3 + (2 * k + j) * 1.45 + 0.62, 8.15, 0.3 + k * 2.9 + 1.42, 6.65, color=GREY, lw=1.5)
ax.text(12, 9.5, f"8 × 196 = {8 * 196:,}", ha="right", fontsize=13, color=BLUE)
ax.text(12, 4.95, f"4 × 196 = {4 * 196}", ha="right", fontsize=13, color=VIOLET)
pooled = (video[2] + video[3]) / 2
assert np.allclose(pooled, (video[3] + video[2]) / 2)
for x0, im, name in [(0.3, video[2], "frame 2"), (4.4, video[3], "frame 3"), (8.5, pooled, "mean")]:
    ax.imshow(im, extent=(x0, x0 + 3.2, 1.4, 3.4), interpolation="nearest", aspect="auto")
    ax.text(x0 + 1.6, 0.75, name, ha="center", va="top", fontsize=13)
ax.text(3.95, 2.4, "+", ha="center", va="center", fontsize=20); ax.text(8.05, 2.4, "→", ha="center", va="center", fontsize=20)
ax.set_xlim(0, 12); ax.set_ylim(0, 10)
save(fig, "14_temporal_pool")

# 10. The five-step video-language pipeline.
fig, ax = diagram(wide=True, height=1.25, xlim=(0, 12.4), ylim=(0, 1.25))
steps = [("1 decode", NAVY), ("2 sample", BLUE), ("3 encode", BLUE), ("4 add time", VIOLET), ("5 condition", VIOLET), ("LM answers", PINK)]
for k, (name, colour) in enumerate(steps):
    box(ax, 0.1 + k * 2.08, 0.1, 1.7, 1.05, name, colour, size=14)
    if k:
        arrow(ax, 0.1 + k * 2.08 - 0.36, 0.62, 0.1 + k * 2.08 - 0.02, 0.62, color=GREY)
save(fig, "14_pipeline")

# 11. Order only: a 2-second gap and a 2-minute gap give the same input; timestamps tell them apart.
fig, ax = diagram(wide=False, height=4.6, xlim=(0, 12), ylim=(0, 10))
ax.text(3.0, 9.3, "2-second gap", ha="center", fontsize=14, weight="bold")
ax.text(9.0, 9.3, "2-minute gap", ha="center", fontsize=14, weight="bold")
ax.text(0.1, 7.7, "order only", fontsize=14, color=NAVY)
ax.text(0.1, 3.7, "timestamps as text", fontsize=14, color=NAVY)
for cx, stamp in [(3.0, "2 s"), (9.0, "120 s")]:
    strip(ax, cx - 1.6, 6.0, 1.4, 1.2, BLUE, "frame"); strip(ax, cx + 0.2, 6.0, 1.4, 1.2, BLUE, "frame")
    for k, (t, c) in enumerate([("0 s", GREY), ("frame", BLUE), (stamp, GREY), ("frame", BLUE)]):
        strip(ax, cx - 2.7 + k * 1.35, 2.0, 1.3, 1.2, c, t, size=13)
ax.text(6.0, 5.1, "same input", ha="center", fontsize=14, color=PINK, weight="bold")
ax.text(6.0, 1.0, "different input", ha="center", fontsize=14, color=GREEN, weight="bold")
ax.plot([6, 6], [1.8, 8.9], color=GREY, lw=1, ls=":")
save(fig, "14_time_gap")

# 12. Audio and frames on one clock. Illustrative: a synthetic 6-second clip with a clap at 3.0 s, seed 42.
r = np.random.default_rng(42)
t = np.linspace(0, 6, 3000)
wave = 0.08 * r.normal(size=t.size) + np.exp(-((t - 3.0) / 0.03) ** 2) * np.sin(2 * np.pi * 40 * t) * 0.9
fig, ax = new_fig(height=4.6)
for ft in np.arange(0, 6, 0.5):
    ax.add_patch(Rectangle((ft + 0.04, 3.1), 0.42, 0.6, fc=PINK if ft == 3.0 else BLUE, ec="none"))
ax.plot(t, 2.4 + 0.5 * wave, color=NAVY, lw=1)
ax.add_patch(Rectangle((3.5, 1.2), 1.4, 0.5, fc=GREEN)); ax.text(4.2, 1.45, "add the salt", ha="center", va="center", fontsize=13, color="white")
ax.add_patch(Rectangle((4.5, 0.3), 1.4, 0.5, fc=ORANGE)); ax.text(5.2, 0.55, "add the salt", ha="center", va="center", fontsize=13, color="white")
ax.axvline(3.0, color=PINK, ls="--", lw=1.5)
ax.set_yticks([3.4, 2.4, 1.45, 0.55], ["frames", "audio", "on time", "1 s late"])
ax.set_xlabel("seconds"); ax.set_xlim(0, 6); ax.set_ylim(0, 4.1)
ax.text(3.08, 3.85, "clap", fontsize=13, color=PINK)
ax.text(0.05, 3.95, "illustrative", fontsize=13, color=GREY, va="center")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
save(fig, "14_sync")

# 13. Interval IoU on the tutorial's true interval (7, 8).
def interval_iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    return inter / ((a[1] - a[0]) + (b[1] - b[0]) - inter)

truth = (7, 8)
fig, ax = new_fig(height=4.4)
rows = [("truth", truth, PINK), ("stride-4\nwindow", (4, 12), BLUE), ("whole clip", (0, 24), VIOLET)]
for k, (name, (a, b), colour) in enumerate(rows):
    y = 2 - k
    ax.add_patch(Rectangle((a, y - 0.25), b - a, 0.5, fc=colour, alpha=0.85))
    if k:
        ax.add_patch(Rectangle((7, y - 0.25), 1, 0.5, fc=PINK, ec="white", lw=1.5))
        ax.text(min(b + 0.3, 24), y + 0.42, f"IoU = 1 / {b - a} = {interval_iou(truth, (a, b)):.3f}", fontsize=13,
                ha="right" if b > 20 else "left", va="bottom")
ax.set_yticks([2, 1, 0], [r[0] for r in rows]); ax.set_ylim(-0.6, 2.8)
ax.set_xlim(0, 24.5); ax.set_xticks([0, 4, 7, 8, 12, 24]); ax.set_xlabel("frame time")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
save(fig, "14_iou")

# 14. An omni model's input: one row of tokens from four sources. Token counts are illustrative.
fig, ax = diagram(wide=True, height=2.2, xlim=(0, 12.4), ylim=(0, 2.2))
row = [("S", NAVY)] + [("", BLUE)] * 4 + [("<img>", GREY)] + [("", VIOLET)] * 9 + [("<aud>", GREY)] + [("", PINK)] * 7 + [("", BLUE)] * 3
w = 12.2 / len(row)
for k, (txt, c) in enumerate(row):
    strip(ax, 0.1 + k * w, 1.0, w, 0.7, c, "")
for name, first, last, c in [("question (text)", 1, 4, BLUE), ("image: one per patch", 6, 14, VIOLET),
                             ("audio: one per window", 16, 22, PINK), ("text", 23, 25, BLUE)]:
    ax.text(0.1 + (first + last + 1) / 2 * w, 0.75, name, ha="center", va="top", fontsize=13, color=c, weight="bold")
for k in (5, 15):
    ax.text(0.1 + (k + 0.5) * w, 1.95, "start", ha="center", fontsize=13, color=GREY)
ax.text(12.3, 1.95, "illustrative counts", ha="right", fontsize=13, color=GREY)
save(fig, "14_stream")

# 15. Cascade and native omni model for a spoken question about an image (Task 6, subtask 1).
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
ax.text(0.2, 9.4, "cascade", fontsize=15, weight="bold", color=NAVY)
box(ax, 0.2, 6.9, 1.7, 1.2, "audio", PINK, size=13)
box(ax, 2.4, 6.9, 1.5, 1.2, "ASR", GREY, size=13)
box(ax, 4.4, 6.9, 2.2, 1.2, "transcript", BLUE, size=13, fill=False)
box(ax, 7.1, 6.9, 1.4, 1.2, "LM", NAVY, size=13)
box(ax, 6.8, 4.9, 2.0, 1.0, "image", VIOLET, size=13)
for x0, x1 in [(1.9, 2.4), (3.9, 4.4), (6.6, 7.1)]:
    arrow(ax, x0, 7.5, x1, 7.5, color=GREY)
arrow(ax, 7.8, 5.9, 7.8, 6.9, color=GREY)
arrow(ax, 8.5, 7.5, 9.2, 7.5, color=GREY); ax.text(9.4, 7.5, "answer", va="center", fontsize=13)
ax.text(5.5, 8.35, "you can read it", ha="center", fontsize=13, color=BLUE)
ax.text(0.2, 3.6, "native omni model", fontsize=15, weight="bold", color=NAVY)
box(ax, 0.2, 1.8, 2.2, 1.0, "audio", PINK, size=13)
box(ax, 0.2, 0.4, 2.2, 1.0, "image", VIOLET, size=13)
box(ax, 4.2, 0.9, 4.2, 1.4, "one model", NAVY, size=14)
arrow(ax, 2.4, 2.3, 4.2, 1.8, color=GREY); arrow(ax, 2.4, 0.9, 4.2, 1.4, color=GREY)
arrow(ax, 8.4, 1.6, 9.4, 1.6, color=GREY); ax.text(9.6, 1.6, "answer", va="center", fontsize=13)
save(fig, "14_native_cascade")

# 16. Tokens per item by modality, from the slides' arithmetic. Text range is illustrative.
items = [("20-word sentence", 20, 50, GREY), ("one image", 196, 256, VIOLET),
         ("1 min audio", 60_000 // 40, 60_000 // 20, PINK), ("1 min video", 60 * 1 * 196 // 4, 60 * 4 * 256, BLUE)]
fig, ax = new_fig(height=4.4)
for k, (name, lo, hi, c) in enumerate(items):
    ax.plot([lo, hi], [k, k], color=c, lw=10, solid_capstyle="butt")
    ax.text(hi * 1.4, k, f"{lo:,}–{hi:,}", va="center", fontsize=13)
ax.set_yticks(range(4), [i[0] for i in items]); ax.invert_yaxis()
ax.set_xscale("log"); ax.set_xlim(10, 2e6); ax.set_xticks([10, 100, 1000, 10000, 100000], ["10", "100", "1k", "10k", "100k"])
ax.set_xlabel("tokens")
ax.text(12, 0.42, "illustrative", fontsize=13, color=GREY)
save(fig, "14_modality_cost")

# 17. Training stages of an omni model and the data each needs.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
stages = [("pretrained LM\n+ encoders", NAVY, "text; images; audio"), ("train bridges", BLUE, "image-caption, audio-transcript,\nclip-caption pairs"),
          ("instruction-tune", VIOLET, "mixed-modality\nconversations"), ("align", PINK, "preferences, as day 6")]
for k, (name, c, data) in enumerate(stages):
    y = 8.0 - k * 2.5
    box(ax, 0.2, y, 4.4, 1.6, name, c, size=14)
    ax.text(5.0, y + 0.8, data, va="center", fontsize=13)
    if k:
        arrow(ax, 2.4, y + 2.5, 2.4, y + 1.6, color=GREY)
save(fig, "14_omni_stages")

# 18. The three objectives side by side: what goes in, what comes out.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for y, title, ins, out, c in [(7.0, "contrastive", "image + caption", "match score", BLUE),
                              (3.9, "autoregressive", "tokens so far", "next token", VIOLET),
                              (0.8, "diffusion", "noisy image", "the noise", PINK)]:
    ax.text(0.2, y + 1.75, title, fontsize=15, weight="bold", color=c)
    box(ax, 0.2, y, 5.0, 1.3, ins, GREY, size=14)
    arrow(ax, 5.4, y + 0.65, 6.6, y + 0.65, color=GREY)
    box(ax, 6.8, y, 4.6, 1.3, out, c, size=14)
save(fig, "14_objectives")

# 19-20. Diffusion on a small synthetic image. Data: two 24 x 24 images with pixels at -1 or +1, a ring and a cross.
n = 24
yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
ring = np.where(np.abs(np.hypot(yy, xx) - 7) < 2, 1.0, -1.0)
cross = np.where((np.abs(yy) < 2) | (np.abs(xx) < 2), 1.0, -1.0)
data = np.stack([ring.ravel(), cross.ravel()])
r = np.random.default_rng(42)


def show(ax, v, label):
    ax.imshow(v.reshape(n, n), cmap="Greys_r", vmin=-2, vmax=2, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(label, fontsize=14, pad=3)


fig, axes = plt.subplots(2, 2, figsize=(6.0, 5.4))
eps = r.normal(size=ring.size)
for ax, ab in zip(axes.flat, [0.99, 0.7, 0.3, 0.01]):
    show(ax, np.sqrt(ab) * ring.ravel() + np.sqrt(1 - ab) * eps, f"ᾱ = {ab}")
save(fig, "14_forward_image")


def denoise_img(x, ab):
    logw = -((x[None, :] - np.sqrt(ab) * data) ** 2).sum(1) / (2 * (1 - ab))
    wts = np.exp(logw - logw.max()); wts /= wts.sum()
    return wts @ data


def sample(x):
    snaps = [x.copy()]
    for i, ab in enumerate(schedule):
        x0_hat = denoise_img(x, ab)
        eps_hat = (x - np.sqrt(ab) * x0_hat) / np.sqrt(1 - ab)
        ab_next = schedule[i + 1] if i + 1 < len(schedule) else 1.0
        x = np.sqrt(ab_next) * x0_hat + np.sqrt(1 - ab_next) * eps_hat
        if i + 1 in (8, 16, 25):
            snaps.append(x.copy())
    return snaps


runs = {}
while len(runs) < 2:  # keep drawing starting noise until one run lands on each image
    s = sample(r.normal(size=ring.size))
    runs.setdefault(int(np.abs(s[-1] - data[1]).max() < 0.05), s)
fig, axes = plt.subplots(2, 4, figsize=(6.0, 3.6))
for row, key in enumerate([0, 1]):
    for ax, v, step in zip(axes[row], runs[key], [0, 8, 16, 25]):
        show(ax, v, f"step {step}" if row == 0 else "")
assert all(min(np.abs(runs[k][-1] - d).max() for d in data) < 0.05 for k in runs)
save(fig, "14_reverse_image")

# 21. The training step: mix x0 with noise, ask the network for the noise, score the guess.
fig, ax = diagram(wide=False, height=4.4, xlim=(0, 12), ylim=(0, 9))
box(ax, 0.2, 6.8, 2.6, 1.3, "clean $x_0$", NAVY, size=14)
box(ax, 0.2, 4.6, 2.6, 1.3, "noise $\\epsilon$", GREY, size=14)
box(ax, 4.0, 5.7, 2.8, 1.3, "$x_t$", BLUE, size=14)
box(ax, 4.0, 2.7, 2.8, 1.5, "network\n($x_t$, $t$)", VIOLET, size=14)
box(ax, 8.4, 2.8, 3.2, 1.3, r"guess $\hat\epsilon$", VIOLET, size=14, fill=False)
box(ax, 8.4, 0.3, 3.2, 1.3, r"$(\epsilon - \hat\epsilon)^2$", PINK, size=14)
arrow(ax, 2.8, 7.4, 4.0, 6.6, color=GREY); arrow(ax, 2.8, 5.2, 4.0, 6.1, color=GREY)
ax.text(5.4, 7.25, "mixed by the formula", ha="center", fontsize=13, color=GREY)
arrow(ax, 5.4, 5.7, 5.4, 4.2, color=GREY); arrow(ax, 6.8, 3.45, 8.4, 3.45, color=GREY)
arrow(ax, 10.0, 2.8, 10.0, 1.6, color=GREY)
ax.plot([1.5, 1.5, 8.4], [4.6, 0.95, 0.95], color=GREY, lw=2); arrow(ax, 8.0, 0.95, 8.4, 0.95, color=GREY)
save(fig, "14_train_step")

# 22. The exact denoiser E[x0 | xt] for the two-point toy, at three noise levels.
fig, ax = plt.subplots(figsize=(5.4, 2.7))  # sits under a table, so drawn near its shown size
xs = np.linspace(-3, 3, 300)
for ab, c in [(0.99, NAVY), (0.5, BLUE), (0.05, PINK)]:
    ax.plot(xs, denoise(xs, ab), color=c, label=f"ᾱ = {ab}")
    ax.plot([-0.5, 0.5, 2], denoise(np.array([-0.5, 0.5, 2.0]), ab), "o", color=c)
ax.set_xlabel("noisy value $x_t$", fontsize=14); ax.set_ylabel("guess of $x_0$", fontsize=14); ax.legend(loc="lower right", fontsize=13)
ax.axhline(0, color=GREY, lw=1, ls=":")
save(fig, "14_denoiser")

# 23. Classifier-free guidance on one pixel. Illustrative predictions: 0.20 without the text, 0.50 with it.
u, c = 0.20, 0.50
fig, ax = diagram(wide=False, height=3.6, xlim=(-0.1, 1.35), ylim=(0, 3))
ax.plot([0, 1.25], [1.2, 1.2], color=GREY, lw=2)
for v in np.arange(0, 1.3, 0.25):
    ax.plot([v, v], [1.12, 1.28], color=GREY, lw=1.5); ax.text(v, 0.95, f"{v:.2f}", ha="center", va="top", fontsize=13, color=GREY)
for s, colour, lab, dy in [(0, GREY, "no text", 1.9), (1, BLUE, "with text", 1.9), (3, PINK, "guided, s = 3", 1.9)]:
    v = u + s * (c - u)
    ax.plot(v, 1.2, "o", color=colour, markersize=13)
    ax.text(v, dy, f"{lab}\n{v:.2f}", ha="center", fontsize=13, color=colour, weight="bold")
ax.annotate("", xy=(u + 3 * (c - u), 1.45), xytext=(c, 1.45), arrowprops=dict(arrowstyle="-|>", color=PINK, lw=2))
ax.text(1.3, 0.25, "illustrative", ha="right", fontsize=13, color=GREY)
save(fig, "14_cfg")
