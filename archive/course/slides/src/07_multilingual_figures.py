"""Figures for lecture 07. Same invented tables and seed as tutorial 07, so slide numbers match the notebook."""
from figstyle import *

rng = np.random.default_rng(42)
language = np.array(["English"] * 100 + ["Hausa"] * 10)
correct_a = np.array([1] * 90 + [0] * 10 + [1] * 3 + [0] * 7)
correct_b = np.array([1] * 86 + [0] * 14 + [1] * 7 + [0] * 3)

# 1. The same overall accuracy hides different per-language accuracy (invented outcome table).
fig, ax = new_fig(height=3.4)
groups = ["overall", "English\n(n = 100)", "Hausa\n(n = 10)", "mean over\nlanguages"]
for j, (c, colour, name) in enumerate([(correct_a, BLUE, "system A"), (correct_b, PINK, "system B")]):
    per = [c[language == l].mean() for l in ("English", "Hausa")]
    vals = [c.mean(), per[0], per[1], np.mean(per)]
    ax.bar(np.arange(4) + (j - 0.5) * 0.38, vals, 0.36, color=colour, label=name)
    for x, v in zip(np.arange(4) + (j - 0.5) * 0.38, vals):
        ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=13)
ax.set_xticks(range(4)); ax.set_xticklabels(groups, fontsize=13); ax.set_ylim(0, 1.15); ax.set_ylabel("accuracy")
ax.legend(loc="upper left", ncols=2); ax.text(3.45, 1.08, "invented table", ha="right", fontsize=13, color=GREY, style="italic")
save(fig, "07_micro_macro")

# 2. Paired bootstrap over items and over authors (tutorial section 2; same order of random draws).
idx = rng.integers(0, len(language), size=(2000, len(language)))
diff = (correct_b[idx] - correct_a[idx]).mean(axis=1)
hausa = np.where(language == "Hausa")[0]
idx_h = rng.integers(0, len(hausa), size=(2000, len(hausa)))            # drawn to keep the stream aligned with the notebook
author = np.arange(len(language)) // 5
gain = np.array([(correct_b - correct_a)[author == a].sum() for a in range(22)])
idx_c = rng.integers(0, 22, size=(2000, 22))
diff_c = gain[idx_c].sum(axis=1) / len(language)
fig, ax = new_fig(wide=True, height=4.4)
bins = (np.arange(-18, 20) - 0.5) / 110            # one bin per possible value, k/110
for d, colour, name in [(diff_c, PINK, "resampling 22 authors"), (diff, BLUE, "resampling 110 items")]:
    lo, hi = np.quantile(d, [.025, .975])
    ax.hist(d, bins, color=colour, alpha=0.75, label=f"{name}: 95% interval [{lo:.3f}, {hi:.3f}]")
ax.axvline(0, color="black", linewidth=1)
ax.set_xlabel("accuracy of B minus accuracy of A, in 2,000 resamples"); ax.set_ylabel("resamples")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
save(fig, "07_bootstrap")

# 3. Temperature-smoothed language sampling for corpora of 10,000, 1,000 and 100 examples.
fig, ax = new_fig(height=3.9)
sizes = np.array([10000, 1000, 100]); alphas = np.linspace(0, 1, 101)
q = np.array([sizes ** a / (sizes ** a).sum() for a in alphas])
for j, (colour, name) in enumerate([(BLUE, "10,000 examples"), (VIOLET, "1,000"), (PINK, "100")]):
    ax.plot(alphas, q[:, j], color=colour, label=name)
    ax.plot(0.5, q[50, j], "o", color=colour, markersize=8)
    ax.text(0.54, q[50, j] + (-0.07 if j == 0 else 0.025), f"{q[50, j]:.2f}", fontsize=14, color=colour)
ax.axvline(0.5, color=GREY, linestyle=":", lw=1.5)
ax.set_xlabel(r"$\alpha$   (0 = uniform, 1 = follows corpus size)"); ax.set_ylabel(r"sampling probability $q_l$")
ax.legend()
save(fig, "07_sampling")

# 4. Kappa for two annotators who are each right 90% of the time, as the positive class gets rarer (formula).
fig, ax = new_fig()
prev = np.linspace(0.01, 0.5, 200); acc = 0.9
says_pos = prev * acc + (1 - prev) * (1 - acc)
p_o = acc ** 2 + (1 - acc) ** 2
p_e = says_pos ** 2 + (1 - says_pos) ** 2
ax.plot(prev, (p_o - p_e) / (1 - p_e), color=BLUE, label=r"Cohen's $\kappa$")
ax.axhline(p_o, color=GREY, linestyle=":", label=f"raw agreement {p_o:.2f}")
ax.set_xlabel("share of items in the positive class"); ax.set_ylabel("agreement"); ax.set_ylim(0, 1); ax.legend(loc="center right")
ax.set_title("Same annotators, rarer class")
save(fig, "07_kappa_prevalence")

# 5. Steps in building an annotated dataset (schematic, no data).
fig, ax = new_fig(wide=True, height=3.2)
steps = [("Collect", "sources, consent,\nlicence"), ("Guidelines", "label definitions\nwith examples"), ("Pilot", "2 annotators,\n100 items, kappa"),
         ("Annotate", "3 native speakers\nper item"), ("Adjudicate", "majority vote,\nthen an expert"), ("Release", "splits, licence,\ndata statement")]
for i, (name, detail) in enumerate(steps):
    x = i * 2.05
    ax.add_patch(plt.Rectangle((x, 0.6), 1.75, 1.5, facecolor=[BLUE, BLUE, VIOLET, VIOLET, PINK, PINK][i], edgecolor="none"))
    ax.text(x + 0.875, 1.72, name, ha="center", va="center", color="white", fontsize=15, fontweight="bold")
    ax.text(x + 0.875, 1.08, detail, ha="center", va="center", color="white", fontsize=13)
    if i < 5:
        ax.annotate("", xy=(x + 2.03, 1.35), xytext=(x + 1.77, 1.35), arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1.8))
ax.annotate("", xy=(2.9, 2.15), xytext=(4.95, 2.15),
            arrowprops=dict(arrowstyle="-|>", color=NAVY, linewidth=1.8, linestyle="--", connectionstyle="arc3,rad=0.5"))
ax.text(3.95, 2.78, "low kappa: revise the guidelines", ha="center", color=NAVY, fontsize=13)
ax.set_xlim(-0.1, 12.1); ax.set_ylim(0.4, 3.05); ax.axis("off")
save(fig, "07_data_pipeline")


# Figures added for the slides. Random draws continue the notebook's stream: section 4's simulation comes next.
from matplotlib.patches import Rectangle

# 6. Section 4 simulation, as in the notebook: 600 tweets, 30% code-switched, three annotators.
n_items = 600
truth = rng.choice(3, size=n_items, p=[.3, .4, .3])
mixed = rng.random(n_items) < .3


def annotate(err_plain, err_mixed):
    wrong = rng.random(n_items) < np.where(mixed, err_mixed, err_plain)
    return np.where(wrong, (truth + rng.integers(1, 3, size=n_items)) % 3, truth)


ann = np.stack([annotate(.10, .35) for _ in range(3)])
votes = np.stack([(ann == c).sum(axis=0) for c in range(3)])
majority, top = votes.argmax(axis=0), votes.max(axis=0)
assert np.isclose((top == 3).mean(), 0.607, atol=5e-4) and np.isclose((top == 1).mean(), 0.033, atol=5e-4)  # matches the notebook


def kappa_from_table(table):
    n = table.sum(); p_o = np.trace(table) / n
    p_e = (table.sum(axis=1) / n) @ (table.sum(axis=0) / n)
    return p_o, p_e, (p_o - p_e) / (1 - p_e)


def count_table(a, b, k=3):
    table = np.zeros((k, k), int); np.add.at(table, (a, b), 1); return table


# 7. Kappa by slice: observed agreement, chance agreement and kappa for annotators 1 and 2.
fig, ax = new_fig(height=3.6)
slices = [("all\n600", np.ones(n_items, bool)), ("one language\n424", ~mixed), ("code-switched\n176", mixed)]
stats = np.array([kappa_from_table(count_table(ann[0][k], ann[1][k])) for _, k in slices])
for j, (col, colour, name) in enumerate([(0, GREY, "observed agreement"), (2, BLUE, "kappa")]):
    xs = np.arange(3) + (j - 0.5) * 0.38
    ax.bar(xs, stats[:, col], 0.36, color=colour, label=name)
    for x, v in zip(xs, stats[:, col]):
        ax.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=14)
ax.axhline(stats[0, 1], color=PINK, linestyle=":", lw=2, label=f"chance {stats[0, 1]:.2f}")
ax.set_xticks(range(3), [n for n, _ in slices]); ax.set_ylim(0, 1.0); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, fontsize=13)
save(fig, "07_kappa_slices")

# 8. Five simulated tweets: the true label, three annotators, and what happens next.
names = ["neg", "neu", "pos"]; colours = [PINK, GREY, GREEN]
pick = list(np.where(top == 3)[0][:1]) + list(np.where(top == 2)[0][:2]) + list(np.where(top == 1)[0][:2])
fig, ax = diagram(wide=False, height=2.4, xlim=(0, 12), ylim=(0, 6.4))
heads = ["true", "A1", "A2", "A3", "result"]
xs = [0.3, 2.4, 4.0, 5.6, 7.6]
for x, h in zip(xs, heads):
    ax.text(x + (0.7 if h != "result" else 2.0), 5.75, h, ha="center", fontsize=14, weight="bold")
for r, i in enumerate(pick):
    y = 4.6 - r * 1.1
    cells = [truth[i]] + list(ann[:, i])
    for k, (x, lab) in enumerate(zip(xs[:4], cells)):
        ax.add_patch(Rectangle((x, y), 1.4, 0.95, fc=colours[lab], ec="white", alpha=0.45 if k == 0 else 1))
        ax.text(x + 0.7, y + 0.47, names[lab], ha="center", va="center", fontsize=13, color="black" if k == 0 else "white")
    result = "adjudicator" if top[i] == 1 else f"{names[majority[i]]} ({top[i]} of 3)"
    ax.text(9.6, y + 0.47, result, ha="center", va="center", fontsize=13, color=NAVY if top[i] > 1 else ORANGE, weight="bold")
ax.plot([2.1, 2.1], [-0.1, 6.2], color=GREY, lw=1)
save(fig, "07_votes")

# 9. The six-item macro-F1 example as a confusion matrix, with each class's F1.
y6, p6 = np.array([0, 0, 0, 1, 1, 2]), np.array([0, 0, 0, 0, 1, 0])
cm = np.zeros((3, 3)); np.add.at(cm, (y6, p6), 1)
f1 = [2 * cm[c, c] / (cm[c].sum() + cm[:, c].sum()) for c in range(3)]
fig, ax = diagram(wide=False, height=3.8, xlim=(0, 12), ylim=(0, 7.6))
grid(ax, 3.0, 0.9, cm, cell=1.6, fmt="{:.0f}", vmin=0, vmax=3, labels_x=["0", "1", "2"], labels_y=["gold 0", "gold 1", "gold 2"], size=15)
ax.text(5.4, 6.6, "predicted", ha="center", fontsize=14, color=GREY)
ax.text(9.9, 6.0, "class F1", ha="center", fontsize=14, color=GREY)
for c in range(3):
    ax.text(9.9, 0.9 + (2.5 - c) * 1.6, f"{f1[c]:.2f}", ha="center", va="center", fontsize=16, color=PINK if f1[c] == 0 else NAVY, weight="bold")
ax.text(6, 0.15, f"macro-F1 {np.mean(f1):.2f}   accuracy {np.mean(y6 == p6):.2f}", ha="center", fontsize=15, color=NAVY)
save(fig, "07_f1_confusion")

# 10. B minus A with a 95% paired-bootstrap interval: all items and Hausa as on the slide (tutorial streams), English drawn last.
diff_h = (correct_b[hausa][idx_h] - correct_a[hausa][idx_h]).mean(axis=1)
english = np.where(language == "English")[0]
idx_e = rng.integers(0, len(english), size=(2000, len(english)))
diff_e = (correct_b[english][idx_e] - correct_a[english][idx_e]).mean(axis=1)
rows = [("all 110 items", correct_b - correct_a, diff), ("English, 100", (correct_b - correct_a)[english], diff_e),
        ("Hausa, 10", (correct_b - correct_a)[hausa], diff_h)]
fig, ax = new_fig(height=3.4)
for k, (name, d, boot) in enumerate(rows):
    lo, hi = np.quantile(boot, [.025, .975])
    ax.plot([lo, hi], [k, k], color=BLUE, lw=4); ax.plot(d.mean(), k, "o", color=PINK, markersize=11)
    ax.text(hi + 0.04, k, f"[{lo:.2f}, {hi:.2f}]", va="center", fontsize=14)
ax.axvline(0, color="black", lw=1)
ax.set_yticks(range(3), [r[0] for r in rows]); ax.invert_yaxis(); ax.set_ylim(2.6, -0.6)
ax.set_xlim(-0.3, 1.1); ax.set_xlabel("accuracy of B minus A, 95% interval")
save(fig, "07_boot_ci")

# 11. A code-switched tweet: three Hausa words, three English words, one tweet-level language tag.
fig, ax = diagram(wide=False, height=4.2, xlim=(0, 12), ylim=(0, 8.4))
for k, word in enumerate(["Na", "gode", "sosai,"]):
    box(ax, 0.3 + k * 2.6, 6.0, 2.3, 1.2, word, GREEN, size=16, weight="normal")
for k, word in enumerate(["this", "is", "great"]):
    box(ax, 0.3 + k * 2.6, 3.6, 2.3, 1.2, word, BLUE, size=16, weight="normal")
ax.text(8.3, 6.6, "Hausa", va="center", fontsize=15, color=GREEN, weight="bold")
ax.text(8.3, 4.2, "English", va="center", fontsize=15, color=BLUE, weight="bold")
ax.text(3.9, 5.35, "'thank you very much'", ha="center", va="center", fontsize=13, color=GREY, style="italic")
ax.text(6, 1.9, "one tag for the tweet: Hausa? English?", ha="center", fontsize=15, color=NAVY)
ax.text(6, 0.8, "a Hausa-only filter may drop it", ha="center", fontsize=15, color=NAVY)
save(fig, "07_codeswitch")

# 12. MAD-X: a frozen shared layer with a language adapter and a task adapter; swap the language adapter at test time.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for x0, head, lang, colour in [(0.3, "train: English labels", "language: English", BLUE), (6.5, "test: Hausa, no labels", "language: Hausa", GREEN)]:
    ax.text(x0 + 2.6, 9.2, head, ha="center", fontsize=14, weight="bold")
    box(ax, x0, 1.0, 5.2, 1.6, "shared layer\n(frozen)", GREY, size=14)
    box(ax, x0, 3.4, 5.2, 1.4, lang, colour, size=14)
    box(ax, x0, 5.6, 5.2, 1.4, "task: sentiment", VIOLET, size=14)
    arrow(ax, x0 + 2.6, 2.65, x0 + 2.6, 3.35, color=NAVY); arrow(ax, x0 + 2.6, 4.85, x0 + 2.6, 5.55, color=NAVY)
arrow(ax, 5.6, 4.1, 6.4, 4.1, color=ORANGE, lw=2.5); ax.text(6.0, 4.9, "swap", ha="center", fontsize=14, color=ORANGE)
ax.text(6.0, 0.2, "in every layer; the task adapter is reused", ha="center", fontsize=13, color=VIOLET)
save(fig, "07_madx")

# 13. One label definition with two examples that fit and one that nearly fits. Invented English examples.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
box(ax, 0.2, 7.6, 11.6, 2.0, "negative: the writer shows displeasure\nwith something or someone", NAVY, size=15, weight="normal")
for k, text in enumerate(["The new bus fares are a disgrace.", "Waited three hours and the\nclinic never opened."]):
    box(ax, 1.4, 5.0 - k * 2.3, 10.4, 1.9, text, GREEN, size=14, fill=False, weight="normal")
    ax.text(0.7, 5.95 - k * 2.3, r"$\checkmark$", ha="center", va="center", fontsize=22, color=GREEN)
box(ax, 1.4, 0.2, 10.4, 2.1, "So sad this series is over. Best show ever!\nnearly fits: label positive", ORANGE, size=14, fill=False, weight="normal")
ax.text(0.7, 1.25, "~", ha="center", va="center", fontsize=24, color=ORANGE, weight="bold")
save(fig, "07_guideline")
