"""Figures for lecture 14. Computed figures repeat tutorial 14 (seed 42, same draw order), so slide numbers match the notebook."""
import re
from collections import Counter

from matplotlib.patches import FancyBboxPatch

from figstyle import *

rng = np.random.default_rng(42)


def box(ax, x, y, w, h, text, colour=BLUE, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", edgecolor=colour, facecolor=fill, linewidth=2.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=15, color="#000000")


def arrow(ax, start, end, colour="#000000", style="-|>"):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle=style, color=colour, linewidth=2.2))


def blank(ax, xmax, ymax):
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.axis("off")


# 1. The pipeline, with the measurement that belongs to each stage.
fig, ax = new_fig(wide=True, height=3.6)
blank(ax, 12.4, 3.6)
stages = [(0.2, "Question"), (2.7, "Retriever\n(index of chunks\nwith source IDs)"), (5.6, "Top-k chunks"), (8.1, "Reader\n(language model)"), (10.5, "Answer + source,\nor abstain")]
widths = [1.9, 2.3, 1.9, 1.9, 1.8]
for (x, text), w in zip(stages, widths):
    box(ax, x, 1.7, w, 1.5, text, fill="white" if "Retriever" not in text and "Reader" not in text else "#E6E6FA")
for (x, _), w, (nx, _) in zip(stages, widths, stages[1:]):
    arrow(ax, (x + w + 0.03, 2.45), (nx - 0.03, 2.45))
ax.text(4.4, 0.75, "Score retrieval here:\nhit@k, recall@k, MRR", ha="center", color=BLUE, fontsize=15)
ax.text(9.9, 0.75, "Score the answer here: correct?\nsupported by the cited source? abstained?", ha="center", color=PINK, fontsize=15)
arrow(ax, (5.9, 1.25), (6.4, 1.68), BLUE); arrow(ax, (10.9, 1.25), (11.3, 1.68), PINK)
save(fig, "x1_pipeline")

# The tutorial's TF-IDF index (sections 1 to 4).
docs = {"D1": "The library opens at eight on weekdays.", "D2": "The computing lab closes at eighteen on weekdays.",
        "D3": "Borrowed books must be returned within seven days.", "D4": "The study room contains a projector and a whiteboard."}
tokens = lambda s: re.findall(r"\w+", s.lower())
vocab = sorted(set(t for d in docs.values() for t in tokens(d))); vid = {t: i for i, t in enumerate(vocab)}


def bow(s):
    x = np.zeros(len(vocab))
    for t, c in Counter(tokens(s)).items():
        if t in vid: x[vid[t]] = c
    return x


counts = np.stack([bow(d) for d in docs.values()])
idf = np.log((1 + len(docs)) / (1 + (counts > 0).sum(0))) + 1
X = counts * idf; X /= np.linalg.norm(X, axis=1, keepdims=True)
docids = list(docs)


def scores(q):
    v = bow(q) * idf; v /= max(np.linalg.norm(v), 1e-12)
    return dict(zip(docids, X @ v))


all_q = [("When does the library open?", "D1"), ("When does the lab close?", "D2"), ("How long may books be borrowed?", "D3"),
         ("What equipment is in the study room?", "D4"), ("What time can I start reading in the building with books?", "D1"),
         ("Until what hour can I use the computers?", "D2"), ("When must I bring back what I borrowed?", "D3"),
         ("Is there a screen for presentations?", "D4"), ("Where can I project slides?", "D4"), ("Maktaba inafunguliwa saa ngapi?", "D1")]
conditions = {"retrieved": lambda g: set(docids), "oracle": lambda g: {g},
              "shuffled": lambda g: {docids[(docids.index(g) + 1) % 4]}, "missing": lambda g: set(docids) - {g}}

# 2. Four evidence conditions: correct, abstained, wrong source, out of ten questions.
fig, ax = new_fig()
for n, (name, allowed) in enumerate(conditions.items()):
    cited = []
    for q, gold in all_q:
        s = scores(q); best = max(allowed(gold), key=lambda d: (s[d], -docids.index(d)))
        cited.append(best if s[best] >= 0.2 else None)
    correct = sum(c == g for c, (_, g) in zip(cited, all_q)); abstained = sum(c is None for c in cited); wrong = 10 - correct - abstained
    for bottom, value, colour, label in [(0, correct, BLUE, "correct source"), (correct, abstained, GREY, "abstained"), (correct + abstained, wrong, PINK, "wrong source")]:
        ax.bar(name, value, bottom=bottom, color=colour, label=label if n == 0 else None)
        if value: ax.text(n, bottom + value / 2, str(value), ha="center", va="center", color="white", fontsize=16, fontweight="bold")
ax.set_ylabel("questions (of 10)"); ax.set_ylim(0, 13.5); ax.set_yticks([0, 5, 10]); ax.legend(loc="upper center", ncols=3, fontsize=12, columnspacing=0.8, handlelength=1)
ax.set_title("Same questions, four contexts")
save(fig, "x1_ablation")

# 3. The bounded loop: every call crosses the dispatcher; observations come back as data.
fig, ax = new_fig(height=5.2)
blank(ax, 6, 5.2)
box(ax, 0.3, 3.9, 2.3, 1.0, "Controller\n(model)", fill="#E6E6FA")
box(ax, 3.4, 3.9, 2.3, 1.0, "Dispatcher\nchecks the call", colour=PINK)
box(ax, 3.4, 1.9, 2.3, 1.0, "Tool or\nretriever")
box(ax, 0.3, 1.9, 2.3, 1.0, "Observation\n(data only)")
arrow(ax, (2.65, 4.4), (3.35, 4.4)); arrow(ax, (4.55, 3.85), (4.55, 2.95)); arrow(ax, (3.35, 2.4), (2.65, 2.4)); arrow(ax, (1.45, 2.95), (1.45, 3.85))
ax.text(3.0, 4.62, "call", ha="center", fontsize=13); ax.text(4.7, 3.4, "if valid", fontsize=13, color=PINK)
ax.text(3.0, 0.95, "Stop when the answer is ready\nor the step budget is spent", ha="center", fontsize=15, color=NAVY)
ax.text(3.0, 0.2, "Log every call and observation", ha="center", fontsize=14, color=GREY)
save(fig, "x1_loop")

# 4. KV cache of Llama-3.1-8B (32 layers, head dimension 128, 16-bit) against context length. Tutorial section 6.
T = 2 ** np.arange(10, 18)
fig, ax = new_fig()
for heads, colour, name in [(32, GREY, "32 KV heads (no sharing)"), (8, BLUE, "8 KV heads (as built)")]:
    ax.plot(T, 2 * T * 32 * heads * 128 * 2 / 2 ** 30, "o-", color=colour, label=name)
ax.plot(4096, 0.5, "o", color=PINK, markersize=11); ax.text(5200, 0.3, "4,096 tokens: 0.5 GiB", color=PINK, fontsize=14)
ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
ax.set_xticks([1024, 4096, 16384, 131072], ["1k", "4k", "16k", "128k"]); ax.set_yticks([0.125, 0.5, 2, 16, 64], ["0.125", "0.5", "2", "16", "64"])
ax.set_xlabel("tokens in context"); ax.set_ylabel("KV cache (GiB), batch 1"); ax.legend(loc="upper left")
ax.set_title("The cache grows with the context")
save(fig, "x1_kv")

# 5. Tutorial section 7: a 64 x 32 matrix whose output channel 0 is 30 times larger; weight error per tensor and per channel.
W = rng.normal(size=(64, 32)); W[:, 0] *= 30


def quantize(W, bits, per_channel=True):
    qmax = 2 ** (bits - 1) - 1
    maxabs = np.max(np.abs(W), axis=0, keepdims=True) if per_channel else np.max(np.abs(W))
    scale = np.where(maxabs == 0, 1, maxabs / qmax)
    return np.clip(np.rint(W / scale), -qmax, qmax) * scale


fig, ax = new_fig()
for i, (pc, colour, name) in enumerate([(False, PINK, "one scale for the matrix"), (True, BLUE, "one scale per channel")]):
    mse = [np.mean((W - quantize(W, b, pc)) ** 2) for b in (4, 8)]
    bars = ax.bar(np.arange(2) + (i - 0.5) * 0.38, mse, 0.38, color=colour, label=name)
    for b, m in zip(bars, mse):
        ax.text(b.get_x() + b.get_width() / 2, m * 1.25, f"{m:.2g}", ha="center", fontsize=14)
ax.set_yscale("log"); ax.set_ylim(1e-4, 30); ax.set_xticks([0, 1], ["4 bits", "8 bits"]); ax.set_ylabel("weight mean squared error")
ax.legend(loc="upper right"); ax.set_title("One large channel ruins a shared scale")
save(fig, "x1_quant")
