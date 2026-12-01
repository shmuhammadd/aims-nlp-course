"""Figures for lecture 10. Every number repeats tutorial 10 (seed 42); the charts, captions and scores are synthetic."""
import math
import re

from figstyle import *

rng = np.random.default_rng(42)

# 1. Tokens per image against image side: tiled at 336 with 14-pixel patches, or shrunk to one square.
sides = np.arange(336, 2017, 8)
tiled = [math.ceil(s / 336) ** 2 * 576 for s in sides]
fig, ax = new_fig()
ax.step(sides, tiled, where="post", color=BLUE, label="tiled, 576 per tile")
ax.plot(sides, [576] * len(sides), color=VIOLET, label="shrunk to one 336 square")
ax.axhline(8192, color=RED, lw=1.5, ls="--"); ax.text(350, 8500, "8,192-token context", color=RED, fontsize=13)
ax.set_xlabel("side of a square image (pixels)"); ax.set_ylabel("image tokens")
ax.legend(loc="center right")
save(fig, "10_tiles")


# 2. The bars-or-caption test, repeating tutorial section 2.
def chart(values):
    im = np.full((64, 96, 3), 255, dtype=np.uint8)
    for i, h in enumerate(values):
        color = np.zeros(3, dtype=np.uint8); color[i] = 200
        im[56 - int(h) * 4:56, 8 + 28 * i:24 + 28 * i] = color
    return im


def read_heights(im):
    return np.array([int(((im[:56, 12 + 28 * i].min(axis=1) < 100) & (im[:56, 12 + 28 * i].max(axis=1) > 100)).sum()) / 4 for i in range(3)])


def bars(im, caption):
    h = read_heights(im)
    return None if h.max() == 0 else "ABC"[int(h.argmax())]


def caption_reader(im, caption):
    found = re.findall(r"\bbar ([ABC])\b", caption)
    return found[0] if found else None


def lazy(im, caption):
    return caption_reader(im, caption) or bars(im, caption)


n = 200
heights = np.array([rng.permutation(np.arange(1, 9))[:3] for _ in range(n)])
truth = np.array(["ABC"[i] for i in heights.argmax(axis=1)])
named = np.array([t if rng.random() < 0.8 else rng.choice([x for x in "ABC" if x != t]) for t in truth])
captions = [f"Rainfall peaked at bar {c}." for c in named]
charts = [chart(h) for h in heights]


def swap_top(h):
    h = h.copy(); top = int(h.argmax()); other = rng.choice([i for i in range(3) if i != top])
    h[[top, other]] = h[[other, top]]
    return h


cf_heights = np.array([swap_top(h) for h in heights])
cf_truth = np.array(["ABC"[i] for i in cf_heights.argmax(axis=1)])
cf_charts = [chart(h) for h in cf_heights]
conditions = {"real chart\nwith caption": (charts, captions, truth),
              "counterfactual chart\nsame caption": (cf_charts, captions, cf_truth),
              "real chart\nno caption": (charts, [""] * n, truth)}
readers = [("bars", bars, BLUE), ("caption", caption_reader, VIOLET), ("lazy", lazy, PINK)]
fig, ax = new_fig(wide=True, height=4.6)
x = np.arange(3)
for k, (label, reader, color) in enumerate(readers):
    vals = [np.mean([reader(im, c) == g for im, c, g in zip(*conditions[name])]) for name in conditions]
    ax.bar(x + (k - 1) * 0.26, vals, 0.26, color=color, label=label)
    for xi, v in zip(x, vals):
        ax.text(xi + (k - 1) * 0.26, v + 0.02, f"{v:.2f}", ha="center", fontsize=12)
ax.set_xticks(x); ax.set_xticklabels(list(conditions)); ax.set_ylim(0, 1.35); ax.set_ylabel("accuracy")
ax.set_title("200 synthetic charts: the caption readers collapse when the bars move"); ax.legend(ncol=3, loc="upper center")
save(fig, "10_bars_caption")

# 3. One chart, one counterfactual, the same caption.
fig, axes = new_fig(ncols=2, height=3.4)
for ax, (title, im) in zip(axes, [("real chart", chart([3, 7, 5])), ("counterfactual", chart([7, 3, 5]))]):
    ax.imshow(im); ax.set_xticks([0 + 16, 28 + 16, 56 + 16]); ax.set_xticklabels(list("ABC")); ax.set_yticks([])
    ax.set_title(f'{title}\ncaption: "peaked at bar B"', fontsize=14)
save(fig, "10_counterfactual")

# 4. One overall score, three groups (tutorial section 4).
sizes = {"group 1": 400, "group 2": 150, "group 3": 50}
true_rate = {"group 1": 0.75, "group 2": 0.60, "group 3": 0.40}
scores = {g: (rng.random(s) < true_rate[g]).astype(float) for g, s in sizes.items()}
overall = np.concatenate(list(scores.values())).mean()
fig, ax = new_fig()
for i, (g, s) in enumerate(scores.items()):
    boot = [rng.choice(s, len(s)).mean() for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    ax.bar(i, s.mean(), color=[BLUE, VIOLET, PINK][i])
    ax.errorbar(i, s.mean(), yerr=[[s.mean() - lo], [hi - s.mean()]], color="black", capsize=6, lw=2)
    ax.text(i, 0.04, f"n = {len(s)}", ha="center", color="white", fontsize=13)
ax.axhline(overall, color=RED, ls="--", lw=1.5); ax.text(2.45, overall + 0.02, f"overall {overall:.2f}", color=RED, ha="right", fontsize=13)
ax.set_xticks(range(3)); ax.set_xticklabels(list(scores)); ax.set_ylim(0, 1); ax.set_ylabel("accuracy")
ax.set_title("Synthetic scores, 95% bootstrap intervals")
save(fig, "10_groups")


# Figures added for Parts 1 to 5. Images are synthetic and drawn here; invented values are marked "illustrative".
from PIL import Image, ImageDraw, ImageFont
from matplotlib.patches import Rectangle

ARIAL = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"


def receipt(h=1200, w=800, letter=13):
    """A synthetic receipt, h x w pixels, with text about 10 pixels tall (Arial at 13 px)."""
    im = Image.new("L", (w, h), 255); d = ImageDraw.Draw(im); f = ImageFont.truetype(ARIAL, letter)
    big = ImageFont.truetype(ARIAL, 40)
    d.text((w // 2 - 150, 40), "CORNER SHOP", font=big, fill=0)
    items = ["bread", "milk 1 L", "rice 2 kg", "tomatoes", "soap", "matches", "tea", "sugar 1 kg", "oil 1 L", "eggs x6"]
    y = 140
    for k in range(int((h - 300) / 30)):
        name = items[k % len(items)]; price = 120 + 37 * ((k * 7) % 23)
        d.text((60, y), f"{k + 1:02d} {name}", font=f, fill=0); d.text((w - 160, y), f"{price:,}.00", font=f, fill=0)
        y += 30
    d.text((60, y + 20), "TOTAL", font=f, fill=0); d.text((w - 160, y + 20), "4,750.00", font=f, fill=0)
    return np.array(im)


def shrink(a, factor):
    """Shrink by factor with area averaging, then blow back up with nearest neighbour so the loss is visible."""
    h, w = a.shape
    small = Image.fromarray(a).resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.BOX)
    return np.array(small.resize((w, h), Image.NEAREST))


R = receipt()

# 5. Slide 6: the same corner of the receipt at full size and after shrinking 1,200 to 336 (factor 0.28).
fig, axes = new_fig(nrows=2, height=3.6)
crop = (slice(1000, 1080), slice(40, 380))
for ax, (label, im) in zip(axes, [("original, letters 10 px", R), ("shrunk by 0.28, letters 2.8 px", shrink(R, 336 / 1200))]):
    ax.imshow(im[crop], cmap="gray", vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(label, fontsize=15, loc="left")
save(fig, "10_shrink")

# 6. Slide 8: the receipt (1,200 tall, 800 wide) cut into 336-pixel tiles, 4 rows by 3 columns, plus one global view.
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.0, 5.0), gridspec_kw={"width_ratios": [3, 1.6]})
pad = np.full((4 * 336, 3 * 336), 235, dtype=np.uint8); pad[:1200, :800] = R
a1.imshow(pad, cmap="gray", vmin=0, vmax=255)
for k in range(1, 4):
    a1.axhline(k * 336, color=BLUE, lw=2)
for k in range(1, 3):
    a1.axvline(k * 336, color=BLUE, lw=2)
a1.set_xticks([]); a1.set_yticks([]); a1.set_title("12 tiles × 576", fontsize=15, color=BLUE)
a2.imshow(np.array(Image.fromarray(R).resize((336, 336), Image.BOX)), cmap="gray", vmin=0, vmax=255)
a2.set_xticks([]); a2.set_yticks([]); a2.set_title("global view\n+ 576", fontsize=15, color=VIOLET)
for s in a2.spines.values():
    s.set_visible(True); s.set_color(VIOLET); s.set_linewidth(3)
fig.text(0.5, 0.02, "total 13 × 576 = 7,488 image tokens", ha="center", fontsize=15)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(FIGURES / "10_tiling.png", dpi=200); plt.close(fig)

# 7. Slide 11: a till slip 1,200 tall and 400 wide, squashed to 336 x 336, or padded to a square first.
slip = receipt(1200, 400)
sq = np.array(Image.fromarray(slip).resize((336, 336), Image.BOX))
padded = np.full((1200, 1200), 255, dtype=np.uint8); padded[:, 400:800] = slip
pd = np.array(Image.fromarray(padded).resize((336, 336), Image.BOX))
fig, axes = plt.subplots(1, 3, figsize=(6.0, 4.6), gridspec_kw={"width_ratios": [1, 3, 3]})
for ax, (label, im) in zip(axes, [("slip", slip), ("squashed", sq), ("padded, then shrunk", pd)]):
    ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(label, fontsize=14)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GREY)
save(fig, "10_aspect")

# 8. Slide 12: where the compute goes with 6,912 image tokens and 100 question tokens.
img_t, q_t = 6912, 100
tok_share = img_t / (img_t + q_t)
pair_share = 1 - (q_t / (img_t + q_t)) ** 2          # attention pairs that involve at least one image token
fig, ax = new_fig(height=3.6)
for i, (label, s) in enumerate([("tokens", tok_share), ("attention pairs", pair_share)]):
    ax.barh(i, s, color=BLUE); ax.barh(i, 1 - s, left=s, color=PINK)
    ax.text(0.5, i, f"image {100 * s:.2f}%", ha="center", va="center", color="white", fontsize=15, weight="bold")
ax.set_yticks([0, 1], ["tokens", "attention\npairs"]); ax.invert_yaxis(); ax.set_xlim(0, 1)
ax.set_xlabel("share (question in pink)")
save(fig, "10_compute_share")

# 9. Slide 16: OCR, then a language model, as a pipeline. 10. Slide 17: the OCR-free path.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for k, (label, color) in enumerate([("page image", GREY), ("OCR engine", BLUE), ("text + a box per word", VIOLET),
                                    ("rebuild reading order", BLUE), ("language model", NAVY), ("answer", GREEN)]):
    box(ax, 2.5, 8.6 - k * 1.6, 7, 1.05, label, color, size=15)
    if k:
        arrow(ax, 6, 8.6 - (k - 1) * 1.6, 6, 8.6 - k * 1.6 + 1.08, color=GREY)
ax.text(9.8, 7.1, "unseen script:\nfails here", fontsize=13, color=RED, va="center")
ax.text(9.8, 2.35, "layout lost\nunless encoded", fontsize=13, color=RED, va="center")
ax.set_xlim(0, 13)
save(fig, "10_ocr_pipeline")

fig, ax = diagram(wide=False, height=5.0, xlim=(0, 13), ylim=(0, 10))
for k, (label, color) in enumerate([("page image", GREY), ("tiles at high resolution", BLUE), ("image encoder", BLUE),
                                    ("image tokens", VIOLET), ("decoder", NAVY), ("answer", GREEN)]):
    box(ax, 2.5, 8.6 - k * 1.6, 7, 1.05, label, color, size=15)
    if k:
        arrow(ax, 6, 8.6 - (k - 1) * 1.6, 6, 8.6 - k * 1.6 + 1.08, color=GREY)
ax.text(9.8, 7.55, "small print\nneeds tiles", fontsize=13, color=RED, va="center")
ax.text(9.8, 0.95, "a wrong digit\nreads fluently", fontsize=13, color=RED, va="center")
save(fig, "10_ocr_free")


# 11. Slide 20: a table and the same table with two rows swapped; the answer moves with its row. Values illustrative.
def table(ax, x0, rows, hi):
    xs = [x0 + 0.1] + [x0 + 1.95 + j * 0.95 for j in range(3)]
    for j, c in enumerate(["", "Jan", "Feb", "Mar"]):
        ax.text(xs[j], 4.3, c, ha="center", fontsize=14, weight="bold")
    for i, row in enumerate(rows):
        for j, c in enumerate(row):
            if (row[0], j) == hi:
                ax.add_patch(Rectangle((xs[j] - 0.45, 3.45 - i * 0.8 - 0.3), 0.9, 0.6, fc=PINK, alpha=0.25))
            ax.text(xs[j], 3.45 - i * 0.8, c, ha="left" if j == 0 else "center", va="center", fontsize=14)


rows = [("Arusha", "60", "75", "160"), ("Mwanza", "110", "105", "140"), ("Dodoma", "150", "110", "130")]
fig, ax = diagram(wide=False, height=4.0, xlim=(0, 10), ylim=(0, 5))
table(ax, 0, rows, ("Mwanza", 3)); ax.text(2.2, 0.8, "image", ha="center", fontsize=14, color=GREY)
table(ax, 5.2, [rows[1], rows[0], rows[2]], ("Mwanza", 3)); ax.text(7.4, 0.8, "rows swapped", ha="center", fontsize=14, color=GREY)
ax.text(5, 0.05, 'Mwanza in March? 140 in both. Illustrative.', ha="center", fontsize=14, color=NAVY)
save(fig, "10_table_swap")

# 12. Slide 21: a filled form and the model's JSON, with one wrong digit. Every value is illustrative.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
ax.add_patch(Rectangle((0.2, 1.0), 5.6, 8.6, fc="white", ec=GREY, lw=2))
ax.text(3.0, 9.0, "CLINIC FORM", ha="center", fontsize=14, weight="bold")
for k, (lab, val) in enumerate([("Name", "A. B."), ("Age", "34"), ("Visit", "12/03/2026")]):
    ax.text(0.5, 7.8 - k * 1.3, lab, fontsize=14); ax.text(2.4, 7.8 - k * 1.3, val, fontsize=15, color=NAVY, style="italic")
    ax.plot([2.3, 5.5], [7.65 - k * 1.3, 7.65 - k * 1.3], color=GREY, lw=1)
ax.text(0.5, 3.6, "Referred", fontsize=14)
ax.add_patch(Rectangle((2.6, 3.45), 0.4, 0.4, fc="white", ec="black")); ax.text(2.8, 3.65, "X", ha="center", va="center", fontsize=13)
ax.text(3.1, 3.6, "yes", fontsize=14)
ax.add_patch(Rectangle((4.2, 3.45), 0.4, 0.4, fc="white", ec="black")); ax.text(4.7, 3.6, "no", fontsize=14)
arrow(ax, 6.0, 5.5, 6.7, 5.5, color=GREY)
lines = [('{', "black"), ('  "name": "A. B.",', "black"), ('  "age": 31,', RED), ('  "visit": "12/03/2026",', "black"),
         ('  "referred": true', "black"), ('}', "black")]
for k, (t, c) in enumerate(lines):
    ax.text(6.8, 7.8 - k * 0.9, t, fontsize=13, family="Courier New", color=c, weight="bold" if c == RED else "normal")
ax.text(6.8, 1.6, "34 read as 31", fontsize=14, color=RED)
ax.text(6.0, 0.3, "illustrative", ha="center", fontsize=13, color=GREY)
save(fig, "10_form_json")


# 13. Slide 22: words with tone marks and hooked letters at full size and after a 0.28 shrink.
def word_image(text, size=13):
    f = ImageFont.truetype(ARIAL, size); im = Image.new("L", (120, 30), 255)
    ImageDraw.Draw(im).text((6, 6), text, font=f, fill=0)
    return np.array(im)


words = ["ọjà", "ọmọ", "ƙasa"]
fig, axes = plt.subplots(len(words), 2, figsize=(6.0, 4.6))
for i, w in enumerate(words):
    a = word_image(w)
    for j, (label, im) in enumerate([("original", a), ("shrunk by 0.28", shrink(a, 0.28))]):
        axes[i, j].imshow(im[:, :70], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        if i == 0:
            axes[i, j].set_title(label, fontsize=15)
save(fig, "10_tone_marks")

# 14. Slide 28: LLaVA's synthetic conversations. The writer model reads text about the image, never the image.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
box(ax, 0.3, 7.0, 3.6, 2.3, "COCO image", GREY, size=15, fill=False)
box(ax, 0.3, 3.8, 3.6, 2.4, "captions\n+ object boxes\n(as text)", VIOLET, size=14)
box(ax, 5.0, 3.8, 3.0, 2.4, "GPT-4,\ntext only", NAVY, size=14)
box(ax, 9.0, 3.8, 2.8, 2.4, "158K\nexamples", BLUE, size=14)
arrow(ax, 2.1, 7.0, 2.1, 6.25, color=GREY); arrow(ax, 3.95, 5.0, 4.95, 5.0, color=GREY); arrow(ax, 8.05, 5.0, 8.95, 5.0, color=GREY)
ax.plot([4.2, 5.8], [8.6, 6.6], color=RED, lw=3); ax.plot([4.2, 5.8], [6.6, 8.6], color=RED, lw=3)
ax.text(6.1, 7.6, "never sees\nthe image", fontsize=14, color=RED, va="center")
for k, t in enumerate(["58K conversations", "23K descriptions", "77K reasoning"]):
    ax.text(10.4, 2.9 - k * 0.8, t, ha="center", fontsize=13)
save(fig, "10_llava_data")

# 15. Slide 29: the two-stage recipe; grey is frozen, blue is trained.
fig, ax = diagram(wide=False, height=4.6, xlim=(0, 12), ylim=(0, 9))
for cx, stage, data, trained in [(3, "1 Align", "image-caption pairs", {"bridge"}), (9, "2 Instruct", "conversations", {"bridge", "LLM"})]:
    ax.text(cx, 8.3, stage, ha="center", fontsize=16, weight="bold")
    for k, part in enumerate(["encoder", "bridge", "LLM"]):
        box(ax, cx - 2.2, 1.6 + k * 2.0, 4.4, 1.4, part, BLUE if part in trained else GREY, size=15)
        if k:
            arrow(ax, cx, 1.6 + (k - 1) * 2.0 + 1.4, cx, 1.6 + k * 2.0, color=GREY)
    ax.text(cx, 0.7, data, ha="center", fontsize=14)
ax.add_patch(Rectangle((4.2, 0.0), 0.5, 0.4, fc=GREY)); ax.text(4.85, 0.2, "frozen", va="center", fontsize=13)
ax.add_patch(Rectangle((6.6, 0.0), 0.5, 0.4, fc=BLUE)); ax.text(7.25, 0.2, "trained", va="center", fontsize=13)
save(fig, "10_two_stage")

# 16. Slide 38: one cultural-grounding error laid out. The item is illustrative, not a model output.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for k, (lab, text, color) in enumerate([("image", "a printed cotton cloth,\nworn wrapped", GREY),
                                         ("question", '"What is this\ncloth called?"', NAVY),
                                         ("model", '"a dress"', RED), ("reference", '"kanga"', GREEN)]):
    y = 7.7 - k * 2.3
    ax.text(0.2, y + 0.8, lab, fontsize=15, weight="bold", color=color, va="center")
    box(ax, 3.4, y, 8.2, 1.6, text, color, size=15, fill=False, weight="normal")
ax.text(6, 0.1, "pixels described right, name wrong (illustrative)", ha="center", fontsize=13, color=GREY)
save(fig, "10_culture_error")

# 17. Slide 49: the normalisation rule applied step by step to one answer.
steps = [("answer", "  The Three!"), ("lowercase", "  the three!"), ("punctuation → space", "  the three "),
         ("drop articles", "   three "), ("number words → digits", "   3 "), ("collapse spaces", "3")]
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for k, (lab, s) in enumerate(steps):
    y = 9.0 - k * 1.65
    ax.text(0.1, y, lab, fontsize=14, va="center", color=GREY if k else NAVY)
    ax.text(6.4, y, "'" + s.replace(" ", "·") + "'", fontsize=16, va="center", family="Courier New", weight="bold")
ax.text(6, 0.15, "· marks a space", ha="center", fontsize=13, color=GREY)
save(fig, "10_normalise")

# 18. Slide 52: POPE-style probes on one synthetic scene; "always yes" scores 3 of 6.
probes = [("basket", True), ("umbrella", True), ("bananas", True), ("car", False), ("dog", False), ("bicycle", False)]
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for j, h in enumerate(["Is there a …?", "truth", 'always "yes"']):
    ax.text([0.2, 5.6, 8.4][j], 9.3, h, fontsize=15, weight="bold")
for k, (obj, present) in enumerate(probes):
    y = 8.0 - k * 1.25
    ax.text(0.2, y, obj, fontsize=15, va="center")
    ax.text(5.6, y, "present" if present else "absent", fontsize=15, va="center", color=GREEN if present else PINK)
    ax.text(9.0, y, "right" if present else "wrong", fontsize=15, va="center", color=GREEN if present else RED)
ax.text(0.2, 0.3, 'always "yes": accuracy 3/6 = 0.5;\nyes rate on absent objects 3/3 = 1.0', fontsize=14, color=NAVY)
save(fig, "10_pope")

# 19. Slide 54: 95% interval half-width for a rate near 0.5, 1.96 × sqrt(0.25 / n).
n_items = np.arange(20, 1001)
fig, ax = new_fig()
ax.plot(n_items, 1.96 * np.sqrt(0.25 / n_items), color=BLUE)
for n_, c in [(50, PINK), (400, VIOLET)]:
    hw = 1.96 * np.sqrt(0.25 / n_)
    ax.plot(n_, hw, "o", color=c, markersize=11); ax.text(n_ + 30, hw + 0.012, f"{n_} items: ±{hw:.2f}", color=c, fontsize=15)
ax.set_xlabel("items in the group"); ax.set_ylabel("half-width of 95% interval"); ax.set_ylim(0, 0.25)
save(fig, "10_halfwidth")
