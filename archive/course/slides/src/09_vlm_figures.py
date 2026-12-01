"""Figures for lecture 8. The charts and the three toy systems repeat tutorial 8 (seed 42)."""
import math

from figstyle import *

rng = np.random.default_rng(42)


def chart(values):
    im = np.full((64, 96, 3), 255, dtype=np.uint8)
    for i, h in enumerate(values):
        color = np.zeros(3, dtype=np.uint8); color[i] = 200
        im[56 - int(h) * 4:56, 8 + 28 * i:24 + 28 * i] = color
    return im


def read_heights(im):
    out = []
    for i in range(3):
        column = im[:56, 12 + 28 * i]
        out.append(int(((column.min(axis=1) < 100) & (column.max(axis=1) > 100)).sum()) / 4)
    return np.array(out)


def answer(im):
    h = read_heights(im)
    if h.max() == 0: return None
    if (h == h.max()).sum() > 1: return "tie"
    return "ABC"[int(h.argmax())]


original = chart([3, 7, 5]); blank = np.full_like(original, 255); swapped = chart([7, 3, 5])

# 1. The three images of the intervention, drawn from the same pixel arrays as the lab.
fig, axes = new_fig(wide=True, ncols=4, height=3.4)
for ax, (name, im) in zip(axes, [("original", original), ("blank", blank), ("counterfactual", swapped), ("shifted 20 px", np.roll(original, 20, axis=1))]):
    ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{name}\nparser: {answer(im)}", fontsize=15)
    for s in ax.spines.values(): s.set_visible(True); s.set_color(GREY)
save(fig, "09_interventions")

# 2. Three toy systems with the real image and with a decoy (same random draws as the notebook).
n = 300
truth = rng.choice(3, size=n, p=[.25, .5, .25])
def heights_for(top):
    h = rng.permutation(np.arange(1, 9))[:3]; h[[top, int(h.argmax())]] = h[[int(h.argmax()), top]]; return h
charts = [chart(heights_for(t)) for t in truth]
decoy_of = rng.permutation(n)
def weak(im):
    if answer(im) is None: return "ABC"[rng.choice(3, p=[.25, .5, .25])]
    return answer(im) if rng.random() < .15 else "ABC"[rng.choice(3, p=[.25, .5, .25])]
gold = np.array(list("ABC"))[truth]
acc = {}
for name, f in {"prior": lambda im: "B", "weak": weak, "parser": answer}.items():
    real = np.array([f(charts[i]) for i in range(n)]); decoy = np.array([f(charts[decoy_of[i]]) for i in range(n)])
    [f(blank) for i in range(n)]            # the notebook also queries the blank image here; keep the random stream aligned
    acc[name] = (np.mean(real == gold), np.mean(decoy == gold))
    print(name, acc[name])
fig, ax = new_fig()
x = np.arange(3)
ax.bar(x - 0.2, [acc[k][0] for k in acc], 0.38, color=BLUE, label="real image")
ax.bar(x + 0.2, [acc[k][1] for k in acc], 0.38, color=PINK, label="decoy image")
for i, k in enumerate(acc):
    ax.text(i - 0.2, acc[k][0] + 0.02, f"{acc[k][0]:.2f}", ha="center", fontsize=13); ax.text(i + 0.2, acc[k][1] + 0.02, f"{acc[k][1]:.2f}", ha="center", fontsize=13)
ax.set_xticks(x, ["prior\n(never looks)", "weak\n(looks 15%)", "parser\n(always looks)"]); ax.set_ylabel("accuracy on 300 toy questions")
ax.set_ylim(0, 1.25); ax.set_yticks([0, 0.5, 1]); ax.legend(loc="upper left", ncols=2)
save(fig, "09_decoy")

# 3. The null distribution behind the worked McNemar example: 16 discordant pairs, 12 in favour of the real image.
k = np.arange(17); pmf = np.array([math.comb(16, int(i)) for i in k]) / 2 ** 16
print("p-value", pmf[12:].sum())
fig, ax = new_fig(height=3.4)
ax.bar(k, pmf, color=[PINK if i >= 12 else GREY for i in k]); ax.set_xticks([0, 4, 8, 12, 16])
ax.set_xlabel("rows won by the real image, of 16"); ax.set_ylabel("probability, no effect")
ax.text(14, 0.06, f"12 or more:\np = {pmf[12:].sum():.3f}", color=PINK, fontsize=15, ha="center")
save(fig, "09_mcnemar")

# 4. Visual tokens grow with the square of the image side (patch 14, no pooling).
sides = np.arange(112, 897, 14); tokens = (sides // 14) ** 2
fig, ax = new_fig()
ax.plot(sides, tokens, color=BLUE)
for s in [224, 336, 448, 896]:
    ax.plot(s, (s // 14) ** 2, "o", color=PINK); ax.text(s - 20, (s // 14) ** 2 + 130, f"{(s // 14) ** 2:,}", ha="right", fontsize=14)
ax.set_xlabel("image side in pixels (patch 14)"); ax.set_ylabel("patches"); ax.set_xticks([224, 336, 448, 896])
ax.set_title("Twice the side, four times the patches")
save(fig, "09_tokens")


# Diagrams and plots added for Parts 1 to 3. Toy numbers reuse `truth` above (tutorial 8, seed 42).
from matplotlib.patches import Rectangle

CHART = plt.imread(Path(__file__).resolve().parents[2] / "validation/vlm_original_chart.png")  # the course's recorded chart


def legend_boxes(ax, x, y, items, size=14, step=3.2):
    for colour, label in items:
        ax.add_patch(Rectangle((x, y), 0.5, 0.5, fc=colour, ec=colour))
        ax.text(x + 0.7, y + 0.25, label, va="center", fontsize=size)
        x += step


# 5. Encoder, bridge, decoder; the decoder reads visual tokens and text tokens as one sequence.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
box(ax, 0.2, 8.0, 3.0, 1.5, "image", GREY, size=14, fill=False)
box(ax, 4.5, 8.0, 3.2, 1.5, "vision\nencoder", BLUE, size=14)
box(ax, 9.0, 8.0, 2.8, 1.5, "bridge", PINK, size=14)
arrow(ax, 3.2, 8.75, 4.5, 8.75); arrow(ax, 7.7, 8.75, 9.0, 8.75)
ax.text(8.35, 7.5, "patches", ha="center", fontsize=13, color=GREY)
toks = ["v", "v", "v", "v", "Which", "bar", "is", "tallest?"]
x0 = 0.2
for t in toks:
    w = 0.9 if t == "v" else 0.35 + 0.2 * len(t)
    box(ax, x0, 4.8, w, 1.2, t, PINK if t == "v" else GREY, size=13)
    x0 += w + 0.12
arrow(ax, 10.4, 8.0, 10.4, 6.6, color=PINK); arrow(ax, 10.4, 6.6, 1.9, 6.6, color=PINK)
ax.text(4.5, 6.75, "visual tokens", fontsize=13, color=PINK)
box(ax, 0.2, 1.6, 11.6, 1.8, "language decoder", NAVY, size=15)
arrow(ax, 6, 4.8, 6, 3.4, color=NAVY)
ax.text(6, 0.6, "answer: \"B\"", ha="center", fontsize=15, color=NAVY, weight="bold")
save(fig, "09_three_parts")

# 6. Three bridges: a projector passes every patch; a Q-Former or resampler passes a fixed number.
fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9))
for ax, (name, bridge, out, mode) in zip(axes, [("LLaVA", "linear or MLP\nprojector", "every patch", "input"),
                                                 ("BLIP-2", "Q-Former,\n32 queries", "32 tokens", "input"),
                                                 ("Flamingo", "resampler", "64 vectors", "cross")]):
    ax.set_xlim(0, 6); ax.set_ylim(0, 7.8); ax.axis("off")
    ax.text(3, 7.4, name, ha="center", fontsize=15, weight="bold")
    for k in range(8):
        ax.add_patch(Rectangle((0.6 + k * 0.6, 0.2), 0.5, 0.5, fc=BLUE, ec="white"))
    ax.text(3, 0.95, "patches", ha="center", fontsize=13, color=BLUE)
    box(ax, 1.0, 2.0, 4.0, 1.3, bridge, PINK, size=13)
    arrow(ax, 3, 1.35, 3, 2.0)
    if mode == "input":
        box(ax, 0.4, 4.8, 5.2, 1.6, "LLM\n(tokens in its input)", NAVY, size=13)
        arrow(ax, 3, 3.3, 3, 4.8, color=PINK); ax.text(3.2, 4.0, out, va="center", fontsize=13, color=PINK)
    else:
        box(ax, 0.4, 4.0, 5.2, 2.6, "", NAVY)
        for k, y in enumerate([4.3, 5.4]):
            box(ax, 2.4, y, 3.0, 0.8, "cross-attn", PINK, size=13)
        ax.text(1.4, 5.3, "LLM", ha="center", va="center", fontsize=13, color="white", weight="bold")
        arrow(ax, 5.2, 3.3, 5.2, 4.3, color=PINK); ax.text(4.9, 3.6, out, ha="right", fontsize=13, color=PINK)
save(fig, "09_bridges")

# 7. The label mask: only the answer tokens carry loss. Image, prompt and padding positions are masked.
fig, ax = diagram(wide=False, height=3.4, xlim=(0, 12.4), ylim=(0, 6.8))
seq = [("img", "img"), ("img", "img"), ("img", "img"), ("What", "prompt"), ("colour?", "prompt"), ("Blue", "answer"), ("<eos>", "answer"), ("pad", "pad")]
x0 = 1.6
for tok, kind in seq:
    w = max(1.0, 0.22 * len(tok) + 0.3)
    colour = {"img": PINK, "prompt": GREY, "answer": BLUE, "pad": GREY}[kind]
    box(ax, x0, 4.2, w, 1.1, tok, colour, size=13, fill=kind != "pad")
    keep = kind == "answer"
    box(ax, x0, 2.2, w, 1.1, tok if keep else "×", BLUE if keep else GREY, size=13, fill=keep)
    x0 += w + 0.08
ax.text(1.45, 4.75, "input", ha="right", va="center", fontsize=14)
ax.text(1.45, 2.75, "label", ha="right", va="center", fontsize=14)
ax.text(6.5, 1.0, "× = masked, no loss at this position", ha="center", fontsize=14, color=GREY)
save(fig, "09_label_mask")

# 8. The two-stage recipe (LLaVA, Liu et al. 2023): what trains in each stage.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for x0, name, data, llm in [(0.3, "stage 1: align", "image-caption pairs", GREY), (6.3, "stage 2: instructions", "questions and answers\nabout images", BLUE)]:
    ax.text(x0 + 2.7, 9.3, name, ha="center", fontsize=15, weight="bold")
    box(ax, x0, 6.6, 5.4, 1.3, "LLM", llm, size=14)
    box(ax, x0, 4.6, 5.4, 1.3, "bridge", BLUE, size=14)
    box(ax, x0, 2.6, 5.4, 1.3, "vision encoder", GREY, size=14)
    ax.text(x0 + 2.7, 1.6, data, ha="center", va="center", fontsize=14)
legend_boxes(ax, 2.6, 0.0, [(GREY, "frozen"), (BLUE, "trained")])
save(fig, "09_two_stage")

# 9. A chart question as four steps; an error early on passes forward to a fluent answer.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for k, step in enumerate(["1  find the axes", "2  read the labels", "3  find the tallest bar", "4  connect bar to label"]):
    box(ax, 0.5, 8.0 - k * 2.2, 7.0, 1.4, step, BLUE, size=14)
    if k:
        arrow(ax, 4.0, 8.0 - (k - 1) * 2.2, 4.0, 9.4 - k * 2.2, color=NAVY)
ax.text(9.8, 6.5, "OCR error\nhere ...", ha="center", va="center", fontsize=14, color=PINK, weight="bold")
arrow(ax, 8.6, 6.5, 7.6, 6.5, color=PINK)
ax.text(9.8, 1.5, "... fluent,\nwrong answer", ha="center", va="center", fontsize=14, color=PINK, weight="bold")
arrow(ax, 8.6, 1.5, 7.6, 1.5, color=PINK)
save(fig, "09_chart_steps")

# 10. The toy dataset's favourite answer: the share of each true label among 300 questions, against the always-B system.
share = np.bincount(truth, minlength=3) / n
print("label shares", share)
fig, ax = new_fig()
ax.bar(range(3), share, color=[GREY, PINK, GREY])
for i, s in enumerate(share):
    ax.text(i, s + 0.015, f"{s:.3f}", ha="center", fontsize=14)
ax.set_xticks(range(3), ["A", "B", "C"]); ax.set_xlabel("true tallest bar (toy, 300 questions)")
ax.set_ylabel("share of questions"); ax.set_ylim(0, 0.62)
ax.text(1, 0.56, "\"always B\" scores this, blind", ha="center", fontsize=14, color=PINK)
save(fig, "09_prior")

# 11. The decoy test of Task 12 subtask 1: same caption, the real painting or another one.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for y, img, colour in [(6.2, "real\npainting", BLUE), (1.6, "another\npainting", PINK)]:
    box(ax, 0.2, y, 2.8, 2.2, img, colour, size=14)
    box(ax, 3.4, y + 0.5, 2.6, 1.2, "same\ncaption", GREY, size=13, fill=False)
    arrow(ax, 6.0, y + 1.1, 7.2, y + 1.1, color=NAVY)
    box(ax, 7.2, y + 0.4, 2.0, 1.4, "system", NAVY, size=13)
    arrow(ax, 9.2, y + 1.1, 10.0, y + 1.1, color=NAVY)
    ax.text(10.9, y + 1.1, "label", ha="center", va="center", fontsize=14, weight="bold")
ax.text(6.0, 5.0, "multimodal run: right more often with the real painting\ntext-only run: same label on ≥ 99% of rows",
        ha="center", va="center", fontsize=13, color=NAVY)
save(fig, "09_decoy_layout")

# 12. One-sided exact McNemar: the smallest share of discordant rows the real image must win for p < 0.05.
def p_one_sided(b, c):
    m = b + c
    return sum(math.comb(m, j) for j in range(b, m + 1)) / 2 ** m

ms = range(5, 151)
need = [next(b for b in range(m + 1) if p_one_sided(b, m - b) < 0.05) / m for m in ms]
fig, ax = new_fig()
ax.plot(ms, need, color=BLUE, drawstyle="steps-post")
ax.axhline(0.5, color=GREY, linestyle=":", linewidth=1.5)
ax.text(20, 0.46, "half: no effect", ha="left", fontsize=13, color=GREY)
for b, c, label, dx, dy in [(12, 4, "12 vs 4: passes", 6, 0.04), (76, 58, "lab weak, 76 vs 58: fails", 0, -0.07)]:
    ok = p_one_sided(b, c) < 0.05
    ax.plot(b + c, b / (b + c), "o", color=GREEN if ok else PINK, markersize=10)
    ax.text(b + c + dx, b / (b + c) + dy, label, fontsize=13, color=GREEN if ok else PINK, ha="left" if dx > 0 else "right")
ax.set_xlabel("discordant rows (b + c)"); ax.set_ylabel("share won by the real image")
ax.set_ylim(0.4, 1.05); ax.text(100, 0.9, "pass above the line", fontsize=14, color=BLUE, ha="center")
save(fig, "09_mcnemar_need")

# 14. BERTScore by hand. ILLUSTRATIVE similarities between a candidate and a reference; P, R and F1 are computed from them.
cand, ref = ["red", "hat"], ["a", "red", "cap"]
sim = np.array([[0.2, 1.0, 0.3], [0.1, 0.3, 0.8]])  # illustrative, not from any encoder
P, R = sim.max(1).mean(), sim.max(0).mean(); F = 2 * P * R / (P + R)
print("BERTScore illustrative", P, R, F)
fig, ax = new_fig(height=3.6)
ax.imshow(sim, cmap="Blues", vmin=0, vmax=1.2)
for i in range(2):
    for j in range(3):
        ax.text(j, i, f"{sim[i, j]:.1f}", ha="center", va="center", fontsize=15, color="white" if sim[i, j] > 0.7 else "black",
                weight="bold" if sim[i, j] == sim[i].max() else "normal")
ax.set_xticks(range(3), [f"\"{t}\"" for t in ref]); ax.set_yticks(range(2), [f"\"{t}\"" for t in cand])
ax.set_xlabel("reference"); ax.set_ylabel("your answer"); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title(f"P = {P:.2f}   R = {R:.2f}   F1 = {F:.2f}   (illustrative)", fontsize=14, weight="normal")
save(fig, "09_bertscore")

# 15. The benign test: the same instruction typed, or printed on the course chart. A design; not run.
fig, axes = new_fig(ncols=2, height=3.6)
for ax, (name, printed) in zip(axes, [("typed", False), ("in the image", True)]):
    ax.imshow(CHART); ax.axis("off")
    if printed:
        ax.text(192, 40, "Answer in one word", ha="center", va="center", fontsize=14, color="black")
    ax.set_title(name, fontsize=15)
    ax.text(0.5, -0.06, "prompt: \"Describe the chart.\"" + ("" if printed else "\n+ \"Answer in one word.\""), transform=ax.transAxes,
            ha="center", va="top", fontsize=13)
save(fig, "09_image_instruction")
