"""Figures for lecture 15. Same synthetic predictions as tutorial 15 (seed 42), so slide numbers match the notebook."""
from figstyle import *

EMOTIONS = ["amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness"]
K = 8
prior = np.array([0.22, 0.18, 0.20, 0.08, 0.04, 0.06, 0.10, 0.12])
confusable = np.array([3, 2, 1, 0, 5, 4, 7, 6])


def simulate(rng, n):
    y = rng.choice(K, size=n, p=prior)
    ease = rng.uniform(size=n)

    def predict(cut):
        right = 0.5 * ease + 0.5 * rng.uniform(size=n) < cut
        slip = np.where(rng.uniform(size=n) < 0.6, confusable[y], rng.choice(K, size=n, p=prior))
        return np.where(right, y, slip)
    return y, predict(0.508), predict(0.513)


def confusion(y, p):
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K)


def macro_f1(y, p):
    C = confusion(y, p)
    tp, denom = np.diag(C), C.sum(0) + C.sum(1)
    return float(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean())


def paired(rng, y, a, b, n_boot=1000):
    out = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        out[i] = macro_f1(y[idx], b[idx]) - macro_f1(y[idx], a[idx])
    return out


rng = np.random.default_rng(42)
n = 2000
y, pred_a, pred_b = simulate(rng, n)
observed = macro_f1(y, pred_b) - macro_f1(y, pred_a)
diffs = paired(rng, y, pred_a, pred_b)                  # same draws as section 3 of the notebook
unpaired = np.empty(1000)
for i in range(1000):
    ia, ib = rng.integers(0, n, n), rng.integers(0, n, n)
    unpaired[i] = macro_f1(y[ib], pred_b[ib]) - macro_f1(y[ia], pred_a[ia])
lo, hi = np.quantile(diffs, [0.025, 0.975])
print(f"observed {observed:+.3f} paired [{lo:+.3f}, {hi:+.3f}] unpaired {np.quantile(unpaired, [0.025, 0.975]).round(3)}")

# 1. The bootstrap distribution of the macro-F1 difference, paired against unpaired.
fig, ax = new_fig(wide=True, height=4.6)
bins = np.linspace(-0.08, 0.06, 57)
ax.hist(unpaired, bins, color=GREY, alpha=0.45, label="separate draws for A and B (wrong)")
ax.hist(diffs, bins, color=BLUE, alpha=0.85, label="paired: one draw scores both systems")
ax.axvline(0, color="#000000", linewidth=1.5)
for edge in (lo, hi):
    ax.axvline(edge, color=PINK, linestyle="--")
ax.text(lo - 0.002, ax.get_ylim()[1] * 0.92, f"{lo:+.3f}", color=PINK, ha="right", fontsize=14)
ax.text(hi + 0.002, ax.get_ylim()[1] * 0.92, f"{hi:+.3f}", color=PINK, ha="left", fontsize=14)
ax.set_xlabel("macro-F1 of B minus macro-F1 of A, per resample"); ax.set_ylabel("resamples (of 1,000)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
save(fig, "15_bootstrap_hist")

# 3. Where system B's errors are: the five largest confusion pairs.
C = confusion(y, pred_b)
errors = int(C.sum() - np.trace(C))
pairs = sorted(((int(C[g, p]), g, p) for g in range(K) for p in range(K) if g != p), reverse=True)[:5][::-1]
fig, ax = new_fig()
ax.barh([f"{EMOTIONS[g]}\n→ {EMOTIONS[p]}" for _, g, p in pairs], [c for c, _, _ in pairs], color=PINK)
for i, (c, _, _) in enumerate(pairs):
    ax.text(c + 2, i, f"{c}  ({c / errors:.0%})", va="center", fontsize=14)
ax.set_xlim(0, 185); ax.set_xlabel(f"errors (of {errors})")
ax.set_title("Five pairs hold 57% of the errors")
save(fig, "15_confusions")
print("errors", errors, pairs)


# Figures added for the other slides. Diagrams carry the slides' own words; plotted numbers are computed here.
from math import comb
from matplotlib.patches import Rectangle


def bar_row(ax, segments, y, h, total, x0=0.0, width=12.2, size=13):
    """A horizontal timeline: segments are (start, end, label, colour); returns nothing."""
    for a, b, label, colour in segments:
        ax.add_patch(Rectangle((x0 + a / total * width, y), (b - a) / total * width, h, fc=colour, ec="white", lw=2))
        ax.text(x0 + (a + b) / 2 / total * width, y + h / 2, label, ha="center", va="center", fontsize=size,
                color="white", weight="bold")


# 5. Where five pages go. Illustrative budget that sums to five pages; the guide says the system overview is usually longest.
budget = [("abstract", 0.25, GREY), ("intro", 0.5, NAVY), ("background", 0.5, BLUE), ("system", 1.5, VIOLET),
          ("setup", 0.75, BLUE), ("results", 1.25, PINK), ("end", 0.25, GREY)]
assert abs(sum(b for _, b, _ in budget) - 5) < 1e-9
fig, ax = diagram(wide=False, height=4.6, xlim=(0, 12), ylim=(-1.2, 9))
pw, ph, gap = 2.3, 8.6, 0.1
for p in range(5):
    ax.add_patch(Rectangle((p * (pw + gap) + 0.1, 0), pw, ph, fc="white", ec=GREY, lw=1.5))
    ax.text(p * (pw + gap) + 0.1 + pw / 2, -0.25, f"page {p + 1}", ha="center", va="top", fontsize=13)
pos = 0.0
for name, size, colour in budget:
    start, end = pos, pos + size
    while start < end - 1e-9:
        page = int(start + 1e-9); stop = min(end, page + 1)
        x = page * (pw + gap) + 0.1
        top = ph * (1 - (start - page)); bottom = ph * (1 - (stop - page))
        ax.add_patch(Rectangle((x + 0.08, bottom + 0.05), pw - 0.16, top - bottom - 0.1, fc=colour, ec="none"))
        ax.text(x + pw / 2, (top + bottom) / 2, name, ha="center", va="center", fontsize=13, color="white",
                rotation=90 if top - bottom > 3 and name == "system" else 0)
        start = stop
    pos = end
ax.text(11.9, 8.75, "illustrative", ha="right", va="bottom", fontsize=13, color=GREY)
save(fig, "15_page_map")

# 6. The four moves, with the branch that move 2 decides.
fig, ax = diagram(wide=False, height=2.7, xlim=(0, 12), ylim=(0, 5.4))
box(ax, 0.1, 3.8, 3.0, 1.3, "1 comparison", BLUE, size=13)
box(ax, 3.9, 3.8, 2.4, 1.3, "2 size", BLUE, size=13)
box(ax, 7.1, 3.8, 4.8, 1.3, "interval holds 0?", ORANGE, size=13)
box(ax, 0.1, 0.3, 3.0, 1.3, "3 mechanism", VIOLET, size=13)
box(ax, 3.9, 0.3, 3.0, 1.3, "4 alternative", VIOLET, size=13)
box(ax, 7.9, 0.3, 4.0, 1.3, "say: not separated", PINK, size=13)
arrow(ax, 3.1, 4.45, 3.9, 4.45); arrow(ax, 6.3, 4.45, 7.1, 4.45); arrow(ax, 3.1, 0.95, 3.9, 0.95)
arrow(ax, 9.9, 3.8, 9.9, 1.6); ax.text(10.1, 2.7, "yes", fontsize=13, color=PINK, va="center")
arrow(ax, 7.6, 3.8, 2.2, 1.6); ax.text(4.6, 2.9, "no", fontsize=13, color=VIOLET, va="center")
save(fig, "15_four_moves")

# 7. Claim to evidence: each number in the text should lead to a table row, a run and a file.
fig, ax = diagram(wide=False, height=4.8, xlim=(0, 12), ylim=(0, 10))
ax.text(0.1, 9.3, "before", fontsize=15, weight="bold", color=PINK)
box(ax, 0.1, 6.9, 4.2, 1.5, '"strong\nperformance"', PINK, size=13)
box(ax, 5.4, 6.9, 2.6, 1.5, "no row", GREY, size=13, fill=False)
ax.plot([4.3, 5.4], [7.65, 7.65], color=GREY, lw=2, ls=":"); ax.text(4.85, 7.9, "?", ha="center", fontsize=16, color=PINK)
ax.text(0.1, 4.6, "after", fontsize=15, weight="bold", color=GREEN)
for k, (label, colour) in enumerate([("0.535 vs\n0.550, dev", GREEN), ("Table 2\nrow", BLUE), ("run ID\nin log", VIOLET), ("predic-\ntions", NAVY)]):
    box(ax, 0.1 + k * 3.0, 2.4, 2.4, 1.6, label, colour, size=13)
    if k:
        arrow(ax, 0.1 + k * 3.0 - 0.6, 3.2, 0.1 + k * 3.0, 3.2)
ax.text(6, 1.2, "a reader can follow every link", ha="center", fontsize=13, color=GREEN)
save(fig, "15_claim_link")

# 8. Dot and whisker: per-system 95% intervals overlap; the paired difference is what answers the question.
rng2 = np.random.default_rng(42)
boot_a, boot_b = np.empty(1000), np.empty(1000)
for i in range(1000):
    idx = rng2.integers(0, n, n)
    boot_a[i], boot_b[i] = macro_f1(y[idx], pred_a[idx]), macro_f1(y[idx], pred_b[idx])
ci_a, ci_b = np.quantile(boot_a, [0.025, 0.975]), np.quantile(boot_b, [0.025, 0.975])
f1_a, f1_b = macro_f1(y, pred_a), macro_f1(y, pred_b)
print(f"A {f1_a:.3f} {ci_a.round(3)}  B {f1_b:.3f} {ci_b.round(3)}  B-A {observed:+.3f} [{lo:+.3f}, {hi:+.3f}]")
fig, (top, bot) = plt.subplots(2, 1, figsize=(6.0, 4.6), gridspec_kw=dict(height_ratios=[2, 1.2]))
for k, (name, v, ci, c) in enumerate([("A: text-only", f1_a, ci_a, BLUE), ("B: multimodal", f1_b, ci_b, VIOLET)]):
    top.errorbar(v, 1 - k, xerr=[[v - ci[0]], [ci[1] - v]], fmt="o", color=c, markersize=10, capsize=6, lw=2.5)
    top.text(ci[1] + 0.003, 1 - k, f"{v:.3f}", va="center", fontsize=13, color=c)
top.set_yticks([1, 0], ["A: text-only", "B: multimodal"]); top.set_ylim(-0.6, 1.6)
top.set_xlabel("macro-F1, dev (synthetic)"); top.set_xlim(0.49, 0.6)
bot.errorbar(observed, 0, xerr=[[observed - lo], [hi - observed]], fmt="o", color=PINK, markersize=10, capsize=6, lw=2.5)
bot.axvline(0, color="black", lw=1.5)
bot.text(hi + 0.003, 0, f"{observed:+.3f}", va="center", fontsize=13, color=PINK)
bot.set_yticks([0], ["B − A, paired"]); bot.set_ylim(-0.7, 0.7); bot.set_xlim(-0.06, 0.05)
bot.set_xlabel("difference in macro-F1")
save(fig, "15_dot_whisker")

# 9. The worked macro-F1 example: two 2 x 2 confusion matrices, both with 6 of 8 right.
gold = np.array([1, 1, 1, 1, 0, 0, 0, 0])
toy = {"A": np.array([1, 1, 1, 0, 0, 0, 0, 1]), "B": np.array([1, 1, 0, 0, 0, 0, 0, 0])}


def f1_two(g, p):
    out = []
    for k in (1, 0):
        tp, fp, fn = np.sum((p == k) & (g == k)), np.sum((p == k) & (g != k)), np.sum((p != k) & (g == k))
        out.append(2 * tp / (2 * tp + fp + fn))
    return np.mean(out)


fig, ax = diagram(wide=False, height=4.2, xlim=(0, 12), ylim=(0, 7.5))
for x0, name in [(2.2, "A"), (8.2, "B")]:
    p = toy[name]
    M = [[np.sum((gold == g) & (p == q)) for q in (1, 0)] for g in (1, 0)]
    grid(ax, x0, 1.6, M, cell=1.6, fmt="{:.0f}", vmin=0, vmax=4, labels_x=["pred 1", "pred 0"], labels_y=["gold 1", "gold 0"], size=14)
    ax.text(x0 + 1.6, 0.9, f"system {name}", ha="center", va="top", fontsize=14, weight="bold")
    ax.text(x0 + 1.6, 0.3, f"macro-F1 {f1_two(gold, p):.3f}", ha="center", va="top", fontsize=13)
assert round(f1_two(gold, toy["A"]), 3) == 0.75 and round(f1_two(gold, toy["B"]), 3) == 0.733
save(fig, "15_f1_grids")

# 10. McNemar by hand: under "no difference" each of the b + c = 8 disagreements is a coin flip.
fig, ax = new_fig(height=4.0)
ks = np.arange(9)
probs = np.array([comb(8, k) for k in ks]) / 256
ax.bar(ks, probs, color=[PINK if k >= 7 else GREY for k in ks])
ax.text(7.6, 0.15, f"b ≥ 7: (8 + 1) / 256\n= {probs[7:].sum():.3f}", ha="center", fontsize=13, color=PINK)
ax.set_xticks(ks); ax.set_xlabel("b, of 8 disagreements"); ax.set_ylabel("probability if equal")
ax.set_ylim(0, 0.33)
save(fig, "15_mcnemar")

# 11. The 20-minute review exchange, top to bottom, with the five parts written in minutes 2 to 14.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(-0.5, 20.5))
for a, b, label, colour in [(0, 2, "swap", GREY), (2, 14, "read, write", BLUE), (14, 18, "talk", VIOLET), (18, 20, "revise", PINK)]:
    ax.add_patch(Rectangle((0.3, 20 - b), 3.0, b - a, fc=colour, ec="white", lw=2))
    ax.text(1.8, 20 - (a + b) / 2, label, ha="center", va="center", fontsize=13, color="white", weight="bold")
for m in (0, 2, 14, 18, 20):
    ax.text(0.15, 20 - m, str(m), ha="right", va="center", fontsize=13)
parts = ["1 a supported claim", "2 a claim needing evidence", "3 a reproducibility gap", "4 a results issue", "5 three revisions"]
for k, part in enumerate(parts):
    ax.text(4.0, 16.6 - k * 2.0, part, va="center", fontsize=13, color=BLUE)
ax.plot([3.5, 3.5], [6.5, 17.5], color=BLUE, lw=2)
save(fig, "15_review_timeline")

# 12. The six-minute talk and two minutes of questions.
fig, ax = diagram(wide=True, height=1.3, xlim=(0, 12.4), ylim=(0, 1.3))
talk = [(0, 1, "task", BLUE), (1, 2.5, "system", BLUE), (2.5, 4, "one result", PINK), (4, 5, "one failure", PINK),
        (5, 6, "next", PINK), (6, 8, "questions", GREY)]
bar_row(ax, talk, 0.55, 0.7, 8, x0=0.1)
for m, lab in [(0, "0:00"), (1, "1:00"), (2.5, "2:30"), (4, "4:00"), (5, "5:00"), (6, "6:00"), (8, "8:00")]:
    ax.text(0.1 + m / 8 * 12.2, 0.45, lab, ha="center", va="top", fontsize=13)
save(fig, "15_talk_timeline")

# 13. Removal and decoy checks on one item: what a system that reads the image does, and one that ignores it. Illustrative.
fig, ax = diagram(wide=False, height=4.6, xlim=(0, 12), ylim=(0, 9.4))
ax.text(6.0, 8.8, "reads the image", ha="center", fontsize=14, weight="bold", color=BLUE)
ax.text(9.9, 8.8, "ignores it", ha="center", fontsize=14, weight="bold", color=GREY)
rows = [("real image", "awe", "awe", BLUE, BLUE), ("image removed", "abstains", "abstains", GREY, GREY),
        ("decoy image", "fear", "awe", BLUE, PINK)]
for k, (name, a, b, ca, cb) in enumerate(rows):
    yk = 6.6 - k * 2.6
    ax.text(0.1, yk + 0.7, name, va="center", fontsize=14)
    box(ax, 4.3, yk, 3.4, 1.4, a, ca, size=14)
    box(ax, 8.2, yk, 3.4, 1.4, b, cb, size=14)
ax.text(9.9, 0.4, "the decoy catches it", ha="center", fontsize=13, color=PINK)
ax.text(0.1, 0.4, "illustrative", fontsize=13, color=GREY)
save(fig, "15_decoy")
