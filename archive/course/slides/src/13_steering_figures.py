"""Figures for lecture 13. Same toy as tutorial 13 (seed 42), so slide numbers match the notebook."""
from figstyle import *

rng = np.random.default_rng(42)
d, K = 32, 4
Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
topic_dirs, read = Q[:K], Q[K]
u = Q[K] + 0.6 * Q[0]; u /= np.linalg.norm(u)


def activations(lang, n):
    topic = np.repeat(np.arange(K), n)
    return 3 * topic_dirs[topic] + (1.5 if lang else -1.5) * u + rng.normal(0, 0.6, (len(topic), d)), topic


H_en, _ = activations(0, 200); H_sw, _ = activations(1, 200)
D_en, t_en = activations(0, 100); D_sw, t_sw = activations(1, 100)
v = H_sw.mean(0) - H_en.mean(0); v_hat = v / np.linalg.norm(v)

# 1. Projections on the difference-of-means direction separate the two languages.
fig, ax = new_fig()
bins = np.linspace(-4, 4, 41)
ax.hist(D_en @ v_hat, bins, color=BLUE, alpha=0.85, label="English")
ax.hist(D_sw @ v_hat, bins, color=PINK, alpha=0.85, label="Swahili")
ax.set_xlabel(r"projection on $\hat{v}$"); ax.set_ylabel("held-out examples"); ax.legend()
ax.set_title("One direction separates the languages")
save(fig, "13_projection_hist")

# 2. Compliance rises with alpha, relevance falls: the trade-off Task 7 scores.
alphas = np.linspace(0, 4, 33)
comp = [((D_en + a * v) @ read > 0).mean() for a in alphas]
rel = [((((D_en + a * v) @ topic_dirs.T).argmax(1)) == t_en).mean() for a in alphas]
harm = [2 * c * r / (c + r + 1e-12) for c, r in zip(comp, rel)]
fig, ax = new_fig(wide=True, height=4.6)
ax.plot(alphas, comp, color=BLUE, label="compliance (answer is in Swahili)")
ax.plot(alphas, rel, color=PINK, label="relevance (answer is on topic)")
ax.plot(alphas, harm, color="#000000", linestyle="--", label="harmonic mean")
ax.axvspan(0.9, 1.6, color=VIOLET, alpha=0.15)
ax.text(1.25, 0.08, "usable\nrange", ha="center", color=NAVY, fontsize=14)
ax.set_xlabel(r"steering strength $\alpha$   ($h' = h + \alpha v$)"); ax.set_ylabel("share of held-out examples")
ax.set_ylim(0, 1.05); ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3)
save(fig, "13_tradeoff")

# 3. Two-dimensional picture of add, clamp and ablate for one activation.
fig, ax = new_fig()
h = np.array([-1.2, 1.6]); vv = np.array([2.4, 0.9]); vh = vv / np.linalg.norm(vv)
ax.axline((0, 0), vh, color=GREY, linewidth=1, linestyle=":")
for end, colour, name in [(h, "#000000", "h"), (h + vv, BLUE, r"h + v  (add)"), (h - (h @ vh) * vh, PINK, "ablate")]:
    ax.annotate("", xy=end, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=2.5))
    ax.text(end[0] + 0.08, end[1] + 0.12, name, color=colour, fontsize=15)
ax.annotate("", xy=h + vv, xytext=h, arrowprops=dict(arrowstyle="-|>", color=VIOLET, linewidth=2, linestyle="--"))
ax.text(0.2, 2.35, "v", color=VIOLET, fontsize=15)
ax.text(2.2, 0.55, r"$\hat{v}$ axis", color=GREY, fontsize=14)
ax.set_xlim(-2, 3.2); ax.set_ylim(-0.6, 3.2); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("Add moves along v; ablate removes it")
save(fig, "13_geometry")


# Diagrams and plots added for the slides. Toy numbers follow the notebook's draw order; slide arithmetic is below.
both = np.r_[D_en, D_sw]; is_sw = np.r_[np.zeros(len(D_en)), np.ones(len(D_sw))]
random_dir = rng.normal(size=d); random_dir /= np.linalg.norm(random_dir)      # the notebook's next draw


def probe_accuracy(direction):
    score = both @ direction
    return ((score > score.mean()) == is_sw).mean()


# 4. The residual stream: layers read the running vector and add to it; a hook writes alpha * v at layer l.
fig, ax = diagram(wide=False, height=4.0, xlim=(0, 12), ylim=(0.5, 9.6))
arrow(ax, 0.2, 4.0, 11.8, 4.0, color=NAVY, lw=3)
ax.text(0.2, 3.3, "x", fontsize=16, color=NAVY, weight="bold")
for x0, name in [(0.9, "layer 1"), (4.6, "layer l"), (8.3, "layer l+1")]:
    box(ax, x0, 6.3, 2.8, 1.5, name, GREY, size=14)
    arrow(ax, x0 + 0.5, 4.1, x0 + 0.5, 6.2, color=GREY)
    arrow(ax, x0 + 2.3, 6.2, x0 + 2.3, 4.15, color=GREY)
    ax.text(x0 + 2.55, 5.0, "+", fontsize=18, color=GREY)
box(ax, 6.0, 0.8, 2.6, 1.4, "+ α·v", PINK, size=16)
arrow(ax, 7.3, 2.3, 7.85, 3.85, color=PINK)
ax.text(5.6, 1.5, "hook", ha="right", va="center", fontsize=14, color=PINK)
ax.text(6.0, 9.0, "every layer adds to the same vector", ha="center", fontsize=14, color=NAVY)
save(fig, "13_residual")

# 5. Toy activations in two dimensions: projection on v-hat against a direction orthogonal to it.
w = Q[5] - (Q[5] @ v_hat) * v_hat; w /= np.linalg.norm(w)
fig, ax = new_fig()
for H, colour, name in [(H_en, BLUE, "English"), (H_sw, PINK, "Swahili")]:
    ax.scatter(H @ v_hat, H @ w, s=12, color=colour, alpha=0.5, label=name)
m_en, m_sw = H_en.mean(0), H_sw.mean(0)
ax.annotate("", xy=(m_sw @ v_hat, m_sw @ w), xytext=(m_en @ v_hat, m_en @ w),
            arrowprops=dict(arrowstyle="-|>", color="#000000", lw=3))
ax.text((m_en + m_sw) @ v_hat / 2, (m_en + m_sw) @ w / 2 + 0.35, "v = mean difference", ha="center", fontsize=14, bbox=dict(fc="white", ec="none", alpha=0.85))
ax.set_xlabel(r"projection on $\hat{v}$"); ax.set_ylabel("another direction"); ax.legend(loc="lower right", markerscale=2)
save(fig, "13_clusters")

# 6. A probe along v against a probe along a random direction, on the same held-out activations.
fig, axes = plt.subplots(2, 1, figsize=(6.0, 5.0), sharex=True)
bins = np.linspace(-4, 4, 41)
for ax, direction, name in [(axes[0], v_hat, "along v"), (axes[1], random_dir, "along a random direction")]:
    ax.hist(D_en @ direction, bins, color=BLUE, alpha=0.8, label="English")
    ax.hist(D_sw @ direction, bins, color=PINK, alpha=0.8, label="Swahili")
    ax.text(0.02, 0.85, f"{name}: {100 * probe_accuracy(direction):.0f}%", transform=ax.transAxes, fontsize=14, weight="bold")
    ax.set_yticks([]); ax.set_ylim(0, ax.get_ylim()[1] * 1.4)
axes[0].legend(loc="upper right"); axes[1].set_xlabel("projection (held-out examples)")
save(fig, "13_random_probe")
print("probe along v", probe_accuracy(v_hat), "random", probe_accuracy(random_dir))

# 7. Activation patching: copy one layer's activation from a Swahili run into an English run.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for y, run, colour in [(7.0, "Swahili run", PINK), (2.2, "English run", BLUE)]:
    ax.text(0.1, y + 1.6, run, fontsize=15, weight="bold", color=colour)
    for k, name in enumerate(["layer 1", "layer l", "layer L"]):
        box(ax, 0.3 + k * 3.3, y, 2.6, 1.2, name, colour if not (run == "English run" and k == 1) else VIOLET, size=14)
        arrow(ax, 2.95 + k * 3.3, y + 0.6, 3.55 + k * 3.3, y + 0.6, color=GREY)
    ax.text(10.6, y + 0.6, "?" if run == "English run" else "sw", fontsize=16, va="center", color=colour, weight="bold")
arrow(ax, 4.9, 6.9, 4.9, 3.5, color=VIOLET, lw=3)
ax.text(5.2, 5.2, "copy x at layer l", fontsize=14, color=VIOLET)
ax.text(6.0, 0.4, "output turns Swahili: layer l carries the language", ha="center", fontsize=14, color=NAVY)
save(fig, "13_patching")

# 8. The slide's two-dimensional worked example: h = (2, 1), English mean (1, 0), Swahili mean (0, 1).
h, en, sw = np.array([2., 1.]), np.array([1., 0.]), np.array([0., 1.])
vv = sw - en; vh = vv / np.linalg.norm(vv)
results = {"start": h, "add, α = 1.5": h + 1.5 * vv, "clamp": h + ((sw @ vh) - h @ vh) * vh, "ablate": h - (h @ vh) * vh}
fig, ax = new_fig()
ax.axline((0, 0), vh, color=GREY, linewidth=1.5, linestyle=":"); ax.text(-1.3, 1.75, r"$\hat{v}$ axis", color=GREY, fontsize=14)
ax.plot(*en, "s", color=BLUE, markersize=12); ax.text(en[0] + 0.1, en[1] - 0.3, "English mean", color=BLUE, fontsize=14)
ax.plot(*sw, "s", color=PINK, markersize=12); ax.text(sw[0], sw[1] + 0.2, "Swahili mean", color=PINK, fontsize=14, ha="center")
for (name, p), colour in zip(results.items(), ["#000000", VIOLET, GREEN, ORANGE]):
    ax.plot(*p, "o", color=colour, markersize=11)
    ax.text(p[0] + 0.12, p[1] + 0.08, f"{name} ({p[0]:g}, {p[1]:g})", color=colour, fontsize=14)
    if name != "start":
        ax.annotate("", xy=p, xytext=h, arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.8))
ax.set_xlim(-1.6, 3.6); ax.set_ylim(-0.6, 3.0); ax.set_aspect("equal"); ax.set_xticks([-1, 0, 1, 2, 3]); ax.set_yticks([0, 1, 2])
save(fig, "13_worked")

# 9. Toy: mean activation norm against alpha. Tutorial section 3 prints 4.6 at alpha 0 and 11.9 at alpha 4.
norms = [np.linalg.norm(D_en + a * v, axis=1).mean() for a in alphas]
fig, ax = new_fig()
ax.plot(alphas, norms, color=BLUE)
for a in (0, 4):
    n_a = np.linalg.norm(D_en + a * v, axis=1).mean()
    ax.plot(a, n_a, "o", color=PINK, markersize=11); ax.text(a + (0.15 if a == 0 else -0.15), n_a + 0.4, f"{n_a:.1f}", color=PINK, fontsize=15, ha="left" if a == 0 else "right")
ax.set_ylim(0, 14); ax.set_xlabel(r"steering strength $\alpha$"); ax.set_ylabel("mean |h| of steered examples")
save(fig, "13_norm")
print("norm at 0 and 4:", norms[0], norms[-1])

# 10. Memory for Llama-3.1-8B weights, from the slide: 16.1 GB at 16 bits, about 5.5 GB at 4 bits; a T4 has 15 GB.
fig, ax = new_fig()
ax.bar(["16-bit", "4-bit"], [16.1, 5.5], color=[PINK, BLUE], width=0.55)
ax.axhline(15, color="#000000", linestyle="--"); ax.text(1.35, 15.3, "T4: 15 GB", ha="right", fontsize=14)
for x0, gb in [(0, 16.1), (1, 5.5)]:
    ax.text(x0, gb + 0.4 if gb < 15 else gb - 2.4, f"{gb} GB", ha="center", color="#000000" if gb < 15 else "white", fontsize=16, weight="bold")
ax.set_ylim(0, 18); ax.set_ylabel("GB for the weights")
save(fig, "13_memory")

# 11. Illustrative: harmless and harmful prompts as two clusters; the refusal direction joins their means.
rng_r = np.random.default_rng(42)
harmless = rng_r.normal([-1.5, 0], 0.6, (80, 2)); harmful = rng_r.normal([1.5, 0.4], 0.6, (80, 2))
fig, ax = new_fig()
ax.scatter(*harmless.T, s=18, color=BLUE, alpha=0.6, label="harmless prompts")
ax.scatter(*harmful.T, s=18, color=PINK, alpha=0.6, label="harmful prompts")
a0, a1 = harmless.mean(0), harmful.mean(0)
ax.annotate("", xy=a1, xytext=a0, arrowprops=dict(arrowstyle="-|>", color="#000000", lw=3))
ax.text(0, a0[1] / 2 + a1[1] / 2 + 0.5, "refusal direction r", ha="center", fontsize=14, bbox=dict(fc="white", ec="none", alpha=0.85))
ax.text(0, -2.6, "+r: refuse more     −r: refuse less", ha="center", fontsize=14, color=NAVY)
ax.set_xlim(-4, 4); ax.set_ylim(-3, 3); ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel("illustrative points, not a model"); ax.legend(loc="upper left", markerscale=2)
save(fig, "13_refusal")
