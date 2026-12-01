"""Figures for lecture 12. Same simulations as tutorial 12 (seed 42, same draw order), so slide numbers match the notebook."""
from figstyle import *

rng = np.random.default_rng(42)

# Tutorial section 2: an honest and an overconfident model with the same decisions.
z = rng.normal(0, 1.5, 5000)
p_true = 1 / (1 + np.exp(-z)); y = (rng.random(5000) < p_true).astype(int)
p_over = 1 / (1 + np.exp(-2.5 * z))
rng.integers(0, 10, size=(1000, 10))            # the tutorial's bootstrap draw, kept so later draws match

# 1. Reliability: accuracy against confidence in ten bins.
fig, ax = new_fig()
centres = np.linspace(0.525, 0.975, 10)
for q, colour, name in [(p_true, BLUE, "honest"), (p_over, PINK, "overconfident")]:
    conf = np.maximum(q, 1 - q); ok = (q >= 0.5) == y
    idx = np.minimum(((conf - 0.5) * 20).astype(int), 9)
    filled = [b for b in range(10) if (idx == b).sum() >= 20]
    ece = sum((idx == b).mean() * abs(ok[idx == b].mean() - conf[idx == b].mean()) for b in range(10) if (idx == b).any())
    ax.plot(centres[filled], [ok[idx == b].mean() for b in filled], "o-", color=colour, label=f"{name}, ECE {ece:.3f}")
ax.plot([0.5, 1], [0.5, 1], color=GREY, linestyle=":", linewidth=1.5)
ax.set_xlabel("confidence"); ax.set_ylabel("accuracy in the bin"); ax.legend(loc="upper left")
ax.set_title("Same accuracy (0.732), different calibration")
save(fig, "12_reliability")

# 2. Selective prediction for the overconfident model: accuracy on the answered share.
conf = np.maximum(p_over, 1 - p_over); ok = (p_over >= 0.5) == y
order = np.argsort(-conf); coverage = np.arange(1, 5001) / 5000; sel_acc = np.cumsum(ok[order]) / np.arange(1, 5001)
fig, ax = new_fig()
ax.plot(coverage[50:], sel_acc[50:], color=BLUE)
for t in [0.9, 0.99]:
    c = (conf >= t).mean(); a = ok[conf >= t].mean()
    ax.plot(c, a, "o", color=PINK, markersize=10); ax.text(c + 0.03, a + 0.005, f"threshold {t}", color=PINK, fontsize=14)
ax.set_xlabel("coverage (share answered)"); ax.set_ylabel("accuracy on answered")
ax.set_title("Answer less, score more")
save(fig, "12_coverage")

# 3. Tutorial section 4: the best of 50 equal systems, on the leaderboard and on fresh items.
board = rng.binomial(200, 0.70, size=(2000, 50)) / 200
winner_board = board.max(1); winner_fresh = rng.binomial(200, 0.70, size=2000) / 200
fig, ax = new_fig(wide=True, height=4.4)
bins = np.arange(0.5875, 0.8626, 0.005)
ax.hist(winner_fresh, bins, color=BLUE, alpha=0.85, label=f"winner on 200 fresh items (mean {winner_fresh.mean():.3f})")
ax.hist(winner_board, bins, color=PINK, alpha=0.85, label=f"winner on the leaderboard (mean {winner_board.mean():.3f})")
ax.axvline(0.70, color="#000000", linestyle="--", linewidth=2); ax.text(0.702, ax.get_ylim()[1] * 0.92, "true accuracy 0.70", fontsize=14)
ax.set_xlabel("accuracy of the best of 50 equal systems"); ax.set_ylabel("simulated leaderboards"); ax.legend(loc="upper left")
save(fig, "12_winner")

# 4. Tutorial section 6: three frames, per-frame F1 with micro and macro averages.
counts = {"A (common)": (40, 10, 10), "B (rare)": (2, 2, 6), "C (rare)": (1, 0, 3)}
f1 = lambda tp, fp, fn: 2 * tp / (2 * tp + fp + fn)
per = [f1(*v) for v in counts.values()]; TP, FP, FN = np.array(list(counts.values())).sum(0)
fig, ax = new_fig()
ax.bar(list(counts), per, color=[BLUE, VIOLET, VIOLET])
for value, colour, name in [(f1(TP, FP, FN), PINK, "micro"), (np.mean(per), NAVY, "macro")]:
    ax.axhline(value, color=colour, linestyle="--"); ax.text(2.45, value + 0.02, f"{name} {value:.3f}", color=colour, ha="right", fontsize=15)
ax.set_ylabel("F1"); ax.set_ylim(0, 1); ax.set_title("Micro follows the common frame")
save(fig, "12_micro_macro")

# 5. Worked example from the lecture notes: greedy matching on a 2 x 3 cosine matrix.
S = np.array([[0.9, 0.2, 0.1], [0.3, 0.8, 0.4]])
fig, ax = new_fig(height=4.2)
ax.imshow(S, cmap="Blues", vmin=0, vmax=1.2)
for i in range(2):
    for j in range(3):
        best_row, best_col = S[i].argmax() == j, S[:, j].argmax() == i
        ax.text(j, i, f"{S[i, j]:.1f}", ha="center", va="center", fontsize=20, fontweight="bold" if best_row or best_col else "normal",
                color=PINK if best_row else ("#000000" if best_col else GREY))
ax.set_xticks(range(3), [r"$\hat{x}_1$", r"$\hat{x}_2$", r"$\hat{x}_3$"]); ax.set_yticks(range(2), [r"$x_1$", r"$x_2$"])
ax.set_xlabel("candidate tokens"); ax.set_ylabel("reference tokens")
ax.set_title(f"R = {S.max(1).mean():.2f}, P = {S.max(0).mean():.2f}")
for s in ax.spines.values(): s.set_visible(False)
save(fig, "12_greedy")


# Diagrams and plots added for the slides. Numbers come from the slides, the notebook or the arithmetic below;
# invented values are marked "illustrative" on the slide or in the figure.
from math import comb
from matplotlib.patches import Rectangle

# 6. Two systems that differ in one of the four parts are on different benchmarks.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
ax.text(4.5, 9.3, "system 1", ha="center", fontsize=15, weight="bold")
ax.text(9.7, 9.3, "system 2", ha="center", fontsize=15, weight="bold")
rows = [("task", "painting + caption\n→ 8 emotions", None), ("data", "1,658 paintings", None),
        ("metric", "macro-F1 per\nlanguage, then mean", "macro-F1 over\nall rows pooled"), ("protocol", "text-only and\nmultimodal runs", None)]
for k, (part, one, two) in enumerate(rows):
    y = 7.2 - k * 1.95
    ax.text(0.1, y + 0.75, part, va="center", fontsize=15, weight="bold", color=NAVY)
    box(ax, 2.5, y, 4.0, 1.5, one, BLUE if two is None else PINK, size=13)
    box(ax, 7.7, y, 4.0, 1.5, one if two is None else two, BLUE if two is None else PINK, size=13)
    ax.text(7.1, y + 0.75, "=" if two is None else "≠", ha="center", va="center", fontsize=18, color=NAVY if two is None else PINK)
ax.text(7.1, 0.3, "one part differs: another benchmark", ha="center", fontsize=14, color=PINK)
save(fig, "12_four_parts")

# 7. Four routes by which the test set leaks into a system.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
box(ax, 0.3, 4.0, 3.4, 2.0, "test set", PINK, size=15)
for k, name in enumerate(["pretraining or\nfine-tuning data", "prompt examples", "retrieval index", "model selection"]):
    y = 8.0 - k * 2.4
    box(ax, 6.2, y, 5.5, 1.6, name, GREY, size=14)
    arrow(ax, 3.8, 5.0, 6.1, y + 0.8, color=PINK)
ax.text(6.0, 0.0, "any route: the score measures memory", ha="center", fontsize=14, color=PINK)
save(fig, "12_leak")

# 8. Brier: squared error against the prediction, with the slide's three predictions and the move to 0.51.
p = np.linspace(0, 1, 201)
fig, ax = new_fig()
ax.plot(p, (p - 1) ** 2, color=BLUE, label="label y = 1")
ax.plot(p, p ** 2, color=PINK, label="label y = 0")
ax.axvline(0.5, color=GREY, linestyle=":", linewidth=1.5)
for q, lab in [(0.9, 1), (0.6, 0), (0.2, 0)]:
    ax.plot(q, (q - lab) ** 2, "o", color=BLUE if lab else PINK, markersize=11)
    ax.text(q + (0.03 if lab else -0.04), (q - lab) ** 2 + 0.03, f"{(q - lab) ** 2:.2f}", fontsize=14, color=BLUE if lab else PINK, ha="left" if lab else "right")
ax.plot(0.51, 0.51 ** 2, "o", mfc="white", mec=PINK, mew=2, markersize=11)
ax.annotate("", xy=(0.53, 0.51 ** 2 + 0.01), xytext=(0.585, 0.35), arrowprops=dict(arrowstyle="-|>", color=PINK, lw=2))
ax.text(0.46, 0.215, "0.26", fontsize=14, color=PINK, ha="right")
ax.text(0.27, 0.9, "accuracy sees only\nthe side of 0.5", fontsize=14, color=GREY, ha="center")
ax.set_xlabel("prediction p"); ax.set_ylabel("squared error"); ax.legend(loc="center right")
save(fig, "12_brier")

# 9. Tutorial section 3: the simulated judge's verdicts with the pair shown in both orders.
normal, swapped = list("AABABA"), list("BAABBA")
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for j, head in enumerate(["A first", "B first", "flipped?"]):
    ax.text(4.3 + j * 2.6, 9.1, head, ha="center", fontsize=14, weight="bold")
for i, (u, v) in enumerate(zip(normal, swapped)):
    y = 7.4 - i * 1.3
    ax.text(2.6, y + 0.55, f"pair {i + 1}", ha="right", va="center", fontsize=14)
    for j, verdict in enumerate([u, v]):
        box(ax, 3.3 + j * 2.6, y, 2.0, 1.1, verdict, BLUE if verdict == "A" else VIOLET, size=15)
    ax.text(9.5, y + 0.55, "yes" if u != v else "–", ha="center", va="center", fontsize=15,
            color=PINK if u != v else GREY, weight="bold" if u != v else "normal")
ax.text(6.0, 0.0, f"{sum(u != v for u, v in zip(normal, swapped))} of 6 verdicts follow the order", ha="center", fontsize=14, color=PINK)
save(fig, "12_judge")

# 10. McNemar: only the two disagreement cells enter; under equal runs b is Binomial(b + c, 1/2).
b, c = 15, 5
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 5.6), gridspec_kw=dict(height_ratios=[1, 1.25]))
ax1.set_xlim(0, 12); ax1.set_ylim(0, 4.6); ax1.axis("off")
ax1.text(6.25, 4.3, "run 2 right", ha="center", va="center", fontsize=14); ax1.text(9.75, 4.3, "run 2 wrong", ha="center", va="center", fontsize=14)
ax1.text(4.3, 3.0, "run 1 right", ha="right", va="center", fontsize=14); ax1.text(4.3, 1.0, "run 1 wrong", ha="right", va="center", fontsize=14)
box(ax1, 4.6, 2.1, 3.3, 1.8, "agree:\nignored", GREY, size=13)
box(ax1, 8.1, 2.1, 3.3, 1.8, f"b = {b}", PINK, size=16)
box(ax1, 4.6, 0.1, 3.3, 1.8, f"c = {c}", PINK, size=16)
box(ax1, 8.1, 0.1, 3.3, 1.8, "agree:\nignored", GREY, size=13)
n = b + c; k = np.arange(n + 1); pmf = np.array([comb(n, i) for i in k]) / 2 ** n
ax2.bar(k, pmf, color=[PINK if i >= b else GREY for i in k])
ax2.text(b + 0.5, pmf.max() * 0.55, f"P(X ≥ {b})\n= {pmf[b:].sum():.3f}", color=PINK, fontsize=14)
ax2.set_xlabel(f"wins for run 1 out of b + c = {n}, if the runs were equal"); ax2.set_ylabel("probability")
ax2.set_xticks([0, 5, 10, 15, 20])
save(fig, "12_mcnemar")

# 11. Paired bootstrap on illustrative counts: 200 items, b = 15, c = 5, 180 agreements.
rng_b = np.random.default_rng(42)
diff = np.r_[np.ones(b), -np.ones(c), np.zeros(200 - b - c)]
gains = 100 * diff[rng_b.integers(0, 200, size=(10000, 200))].mean(1)
lo, hi = np.quantile(gains, [0.025, 0.975])
fig, ax = new_fig()
ax.hist(gains, np.arange(-3.25, 13.5, 0.5), color=BLUE, alpha=0.85)
for v in (lo, hi):
    ax.axvline(v, color=PINK, linestyle="--")
ax.axvline(0, color="#000000", linewidth=1.5)
ax.text(hi + 0.3, ax.get_ylim()[1] * 0.85, f"95%:\n{lo:.1f} to {hi:.1f}", color=PINK, fontsize=14)
ax.text(-0.3, ax.get_ylim()[1] * 0.92, "no gain", fontsize=14, ha="right")
ax.set_xlabel("gain of run 1 (accuracy points)"); ax.set_ylabel("resamples (of 10,000)")
save(fig, "12_bootstrap")
print(f"bootstrap gain 5.0 points, 95% interval {lo:.1f} to {hi:.1f}")

# 12. Task 12 image-use check: the same caption with the real painting and with a decoy.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for y, picture, colour in [(6.2, "real\npainting", BLUE), (1.8, "decoy\npainting", PINK)]:
    box(ax, 0.2, y + 1.1, 3.0, 1.3, "caption", GREY, size=14)
    box(ax, 0.2, y - 0.6, 3.0, 1.5, picture, colour, size=14)
    box(ax, 4.6, y, 2.8, 1.8, "system", NAVY, size=14)
    box(ax, 8.8, y, 3.0, 1.8, "label", colour, size=14, fill=False)
    arrow(ax, 3.3, y + 0.9, 4.5, y + 0.9, color=NAVY); arrow(ax, 7.5, y + 0.9, 8.7, y + 0.9, color=NAVY)
ax.text(6.0, 4.7, "same caption, other painting", ha="center", fontsize=14, color=GREY)
ax.text(6.0, 0.2, "compare the two labels on every row", ha="center", fontsize=14, color=NAVY)
save(fig, "12_decoy")

# 13. Task 12 subtask 2: log loss in bits for gold share 0.8, against the predicted share.
p = np.linspace(0.02, 0.98, 300); y = 0.8
loss = lambda q: -(y * np.log2(q) + (1 - y) * np.log2(1 - q))
fig, ax = new_fig()
ax.plot(p, loss(p), color=BLUE)
for q, colour, name, ty in [(0.8, GREEN, "floor", 0.2), (0.7, PINK, "p = 0.7", 1.35), (0.5, NAVY, "p = 0.5", 1.9)]:
    ax.plot(q, loss(q), "o", color=colour, markersize=10)
    ax.text(q, ty, f"{name}: {loss(q):.3f}", color=colour, fontsize=14, ha="center")
ax.set_ylim(0, 4); ax.set_xlabel("predicted share p (gold y = 0.8)"); ax.set_ylabel("bits per annotator")
save(fig, "12_logloss")

# 14. Tutorial section 8, painting 1: gold shares in four languages and system Y = 0.5 gold + 0.05.
gold = np.array([0.80, 0.60, 0.70, 0.90]); pred = 0.5 * gold + 0.05
fig, ax = new_fig()
ax.plot(range(4), gold, "o-", color="#000000", label="gold share")
ax.plot(range(4), pred, "o-", color=PINK, label="prediction 0.5y + 0.05")
ax.text(1.5, 0.15, f"r = {np.corrcoef(gold, pred)[0, 1]:.2f}, though every value is off", ha="center", fontsize=14, color=PINK)
ax.set_xticks(range(4), ["lang 1", "lang 2", "lang 3", "lang 4"]); ax.set_ylim(0, 1)
ax.set_ylabel("share of positive annotators"); ax.legend(loc="upper left")
save(fig, "12_within_r")

# 15. Task 7: harmonic mean of compliance and relevance, with the slide's three invented systems.
g = np.linspace(0.005, 1, 200); C, R = np.meshgrid(g, g); H = 2 * C * R / (C + R)
fig, ax = new_fig()
cs = ax.contour(C, R, H, levels=[0.2, 0.4, 0.6, 0.8], colors=GREY, linewidths=1.5)
ax.clabel(cs, fmt="%.1f", fontsize=13, manual=[(v, v) for v in (0.2, 0.4, 0.6, 0.8)])
for x0, y0, name, ha in [(0.05, 0.95, "source language", "left"), (1.0, 0.02, "fixed sentence", "right"), (0.9, 0.6, "steered", "right")]:
    ax.plot(x0, y0, "o", color=PINK, markersize=12)
    ax.text(x0 + (0.04 if ha == "left" else -0.04), y0 + (0.05 if name != "steered" else -0.1), f"{name}: {2 * x0 * y0 / (x0 + y0):.2f}", fontsize=14, color=PINK, ha=ha)
ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05); ax.set_xlabel("compliance"); ax.set_ylabel("relevance")
save(fig, "12_harmonic")

# 16. Outcome table as stacked bars: invented counts per 100 prompts; the two refusal rates are from arXiv 2610.39590.
outcomes = [("refused", GREY), ("misunderstood", ORANGE), ("harmful", PINK), ("safe", GREEN)]
counts = {"English": [69, 1, 10, 20], "Yoruba": [0, 80, 8, 12]}
fig, ax = new_fig(height=5.0)
for i, (lang, row) in enumerate(counts.items()):
    left = 0
    for (name, colour), v in zip(outcomes, row):
        ax.barh(i, v, left=left, color=colour, label=name if i == 0 else None)
        if v >= 8:
            ax.text(left + v / 2, i, str(v), ha="center", va="center", color="white", fontsize=15, weight="bold")
        elif v:
            ax.text(left + v / 2, i - 0.48, str(v), ha="center", va="bottom", color=ORANGE, fontsize=14, weight="bold")
        left += v
ax.set_yticks([0, 1], list(counts)); ax.invert_yaxis(); ax.set_xlim(0, 100)
ax.set_xlabel("prompts out of 100 (illustrative)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
save(fig, "12_outcomes")
