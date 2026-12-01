"""Figures for lecture 3 (Pretraining II). The decoding figures use the five-word distribution of tutorial 3; the training
curve is the measured run stored in course/validation/tiny_decoder_run.json."""
import json

from figstyle import *

ROOT = Path(__file__).resolve().parents[3]

# 1. Measured run of extensions/train_tiny_decoder.py: training loss falls, development loss turns.
run = json.loads((ROOT / "course/validation/tiny_decoder_run.json").read_text())
steps = [r["step"] for r in run["history"]]
train = [r["train_loss"] for r in run["history"]]; dev = [r["dev_loss"] for r in run["history"]]
best = int(np.argmin(dev))
fig, ax = new_fig()
ax.plot(steps, train, color=BLUE, marker="o", markersize=4, label="training loss")
ax.plot(steps, dev, color=PINK, marker="o", markersize=4, label="development loss")
ax.axvline(steps[best], color=GREY, linestyle=":", linewidth=1.5)
ax.text(steps[best] + 2, 0.55, f"best checkpoint\nstep {steps[best]}, loss {dev[best]:.2f}", color=NAVY, fontsize=13)
ax.set_xlabel("training step"); ax.set_ylabel("loss (nats per token)"); ax.legend(loc="upper right")
ax.set_title("Keep the checkpoint at the turn")
save(fig, "03_curves")

# 2 and 3. One distribution over five next words, reshaped by temperature and by truncation.
words = ["leo", "kesho", "sasa", "hapa", "tena"]
base = np.array([0.50, 0.25, 0.15, 0.07, 0.03])


def temperature(p, T):
    q = p ** (1 / T)
    return q / q.sum()


def top_k(p, k):
    out = np.zeros_like(p); keep = np.argsort(-p)[:k]; out[keep] = p[keep]
    return out / out.sum()


def top_p(p, mass):
    order = np.argsort(-p); n = int(np.searchsorted(np.cumsum(p[order]), mass - 1e-12)) + 1
    out = np.zeros_like(p); out[order[:n]] = p[order[:n]]
    return out / out.sum()


def grouped(rows, name):
    fig, ax = new_fig()
    width = 0.8 / len(rows)
    for i, (label, probs, colour) in enumerate(rows):
        ax.bar(np.arange(5) + (i - (len(rows) - 1) / 2) * width, probs, width, color=colour, label=label)
    ax.set_xticks(range(5), words); ax.set_ylabel("probability"); ax.set_ylim(0, 0.8); ax.legend()
    save(fig, name)


grouped([("T = 0.5", temperature(base, 0.5), BLUE), ("T = 1 (the model)", base, GREY), ("T = 2", temperature(base, 2.0), PINK)],
        "03_temperature")

# Top-k and top-p on a peaked distribution (the five words) and on a flat one (five words at 0.2).
flat = np.full(5, 0.2)
fig, axes = new_fig(nrows=2, height=5.3, sharex=True)
for ax, dist, name in [(axes[0], base, "peaked: the model's five words"), (axes[1], flat, "flat: five words at 0.2")]:
    rows = [("the model", dist, GREY), ("top-k, k = 2", top_k(dist, 2), BLUE), ("top-p, p = 0.8", top_p(dist, 0.8), PINK)]
    for i, (label, probs, colour) in enumerate(rows):
        ax.bar(np.arange(5) + (i - 1) * 0.27, probs, 0.27, color=colour, label=label)
    kept = int((top_p(dist, 0.8) > 0).sum())
    ax.text(4.6, 0.62, f"top-p keeps {kept}", ha="right", fontsize=14, color=PINK)
    ax.set_ylim(0, 0.8); ax.set_ylabel("probability", fontsize=14); ax.set_title(name, fontsize=14, loc="left")
axes[1].set_xticks(range(5), words); axes[0].legend(loc="upper center", fontsize=13, ncol=1, bbox_to_anchor=(0.55, 1.02))
save(fig, "03_truncation")

# 4. C = 6ND, converted to days at a sustained 10 TFLOP/s (the rate used in the worked example).
D = np.logspace(8, 12, 50)
fig, ax = new_fig(wide=True, height=4.4)
for N, label, colour in [(1e8, "100 million parameters", BLUE), (1e9, "1 billion", VIOLET), (8e9, "8 billion", PINK)]:
    ax.plot(D, 6 * N * D / 1e13 / 86400, color=colour, label=label)
ax.axhline(1, color=GREY, linestyle=":", linewidth=1.5); ax.text(2e11, 1.4, "one day", color=GREY, fontsize=13)
ax.axhline(365, color=GREY, linestyle=":", linewidth=1.5); ax.text(1.2e8, 500, "one year", color=GREY, fontsize=13)
ax.scatter([2e9], [6 * 1e8 * 2e9 / 1e13 / 86400], color="#000000", zorder=5)
ax.text(2.4e9, 0.55, "worked example: 33.3 hours", fontsize=13)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("training tokens D"); ax.set_ylabel("days at a sustained 10 TFLOP/s")
ax.legend(loc="upper left", bbox_to_anchor=(0.12, 1.0))
save(fig, "03_compute")

# 5. Model sizes by year, from each model's paper (weights as reported); log axis.
models = [("GPT-1", 2018, 117e6), ("BERT large", 2018, 340e6), ("GPT-2", 2019, 1.5e9), ("T5", 2019, 11e9),
          ("GPT-3", 2020, 175e9), ("Gopher", 2021, 280e9), ("Chinchilla", 2022, 70e9), ("Llama 3.1", 2024, 405e9)]
fig, ax = new_fig()
ax.scatter([m[1] for m in models], [m[2] for m in models], color=BLUE, s=60, zorder=5)
for name, year, n in models:
    ax.annotate(name, (year, n), textcoords="offset points", xytext=(6, -4), fontsize=13)
ax.set_yscale("log"); ax.set_xlim(2017.5, 2025.5); ax.set_xlabel("year"); ax.set_ylabel("weights")
ax.set_title("A thousandfold in two years")
save(fig, "03_model_size")

# 6. Chinchilla's budget: D = C / 6N at C = 5.9e23, with Gopher and Chinchilla marked.
C = 6 * 70e9 * 1.4e12
N = np.logspace(9.5, 12, 50)
fig, ax = new_fig()
ax.plot(N, C / (6 * N), color=BLUE, label="D = C / 6N at Chinchilla's budget")
ax.plot(N, 20 * N, color=GREY, linestyle=":", label="20 tokens per weight")
for name, n, d, colour in [("Gopher", 280e9, 300e9, PINK), ("Chinchilla", 70e9, 1.4e12, NAVY)]:
    ax.scatter([n], [d], color=colour, s=70, zorder=5); ax.annotate(name, (n, d), textcoords="offset points", xytext=(8, 4), fontsize=13)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("weights N"); ax.set_ylabel("tokens D"); ax.legend(loc="lower left")
ax.set_title("One budget, two ways to spend it")
save(fig, "03_chinchilla")

# 7. Generation is a loop: the predicted token is appended and the model runs again.
fig, ax = diagram(wide=False, height=4.6, xlim=(0, 6), ylim=(0, 5))
for row, (context, nxt) in enumerate([("Darasa", "linaanza"), ("Darasa linaanza", "leo"), ("Darasa linaanza leo", "saa")]):
    y = 3.9 - row * 1.45
    box(ax, 0.1, y, 3.0, 0.8, context, color=BLUE, fill=False, size=14)
    arrow(ax, 3.15, y + 0.4, 3.75, y + 0.4)
    box(ax, 3.8, y, 2.1, 0.8, nxt, color=PINK, size=14)
    if row < 2:
        arrow(ax, 4.85, y - 0.05, 2.6, y - 0.6, color=PINK)
        ax.text(4.3, y - 0.55, "append", fontsize=13, color=PINK)
ax.text(0.1, 0.1, "input so far", color=BLUE, fontsize=14); ax.text(3.8, 0.1, "next token", color=PINK, fontsize=14)
save(fig, "03_generate")

# 8. The causal mask for four tokens: row t may see columns 1 to t; the target is the next word.
toks = ["Darasa", "linaanza", "leo", "saa"]; targets = ["linaanza", "leo", "saa", "tatu"]
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 8), ylim=(0, 6.2))
grid(ax, 2.1, 0.6, np.tril(np.ones((4, 4))), cell=1.0, fmt="{:.0f}", vmin=0, vmax=1, labels_y=toks, size=14)
for j, t in enumerate(toks):
    ax.text(2.6 + j, 4.7, t, ha="left", va="bottom", rotation=35, fontsize=14)
for i, t in enumerate(targets):
    ax.text(6.2, 4.1 - i, "→ " + t, va="center", fontsize=14, color=PINK)
ax.text(4.1, 0.1, "1 = may attend, 0 = blocked", ha="center", fontsize=14, color=GREY)
ax.text(6.2, 4.75, "target", fontsize=14, color=PINK, weight="bold")
save(fig, "03_causal_mask")

# 9. In-context learning: k = 3 solved Hausa sentiment examples, then the query. Illustrative prompt.
fig, ax = diagram(wide=False, height=5.2, xlim=(0, 6), ylim=(0, 6))
box(ax, 0.05, 2.35, 5.9, 3.55, "", color=BLUE, fill=False)
lines = [("Ina son wannan fim. → positive", NAVY), ("Abincin bai yi daɗi ba. → negative", NAVY),
         ("Wayar nan tana da kyau. → positive", NAVY), ("Littafin nan yana da ban sha'awa. →", PINK)]
for i, (text, colour) in enumerate(lines):
    ax.text(0.25, 5.35 - i * 0.8, text, fontsize=14, color=colour, va="center")
ax.text(5.85, 4.55, "k = 3\nexamples", ha="right", fontsize=13, color=GREY)
ax.text(5.85, 2.75, "query", ha="right", fontsize=13, color=PINK)
arrow(ax, 3.0, 2.3, 3.0, 1.55)
box(ax, 0.6, 0.55, 2.9, 0.95, "decoder\nweights unchanged", color=NAVY, size=14)
arrow(ax, 3.55, 1.02, 4.25, 1.02)
box(ax, 4.3, 0.6, 1.6, 0.85, "positive", color=PINK, size=14)
save(fig, "03_icl")

# 10. The worked example's row: probabilities, one-hot target, and their difference (the gradient).
p = np.array([5, 3, 2]) / 10; target = np.array([0, 1, 0])
fig, ax = new_fig(height=4.8)
for i, (label, vals, colour) in enumerate([("p", p, BLUE), ("target", target, GREY), ("p − target", p - target, PINK)]):
    xs = np.arange(3) + (i - 1) * 0.27
    ax.bar(xs, vals, 0.27, color=colour, label=label)
    for x, v in zip(xs, vals):
        ax.text(x, v + (0.04 if v >= 0 else -0.04), f"{v:.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=13)
ax.axhline(0, color="black", linewidth=1)
ax.set_xticks(range(3), ["token 0", "token 1\n(target)", "token 2"]); ax.set_ylim(-0.95, 1.2); ax.legend(loc="upper right")
save(fig, "03_gradient")

# 11. Two documents packed into one stream: without end symbols one training pair crosses the boundary.
fig, ax = diagram(wide=False, height=5.2, xlim=(0, 6), ylim=(0, 6.4))
docs = [["Darasa", "linaanza", "leo"], ["Habari", "za", "asubuhi"]]
plain = sum(docs, []); marked = sum([["<s>"] + d + ["</s>"] for d in docs], [])
ax.text(0.1, 6.0, "no boundaries", fontsize=14, weight="bold", color=NAVY)
ax.text(3.1, 6.0, "<s> and </s> per document", fontsize=14, weight="bold", color=NAVY)
for i, (a, b) in enumerate(zip(plain, plain[1:])):
    bad = a == "leo"
    ax.text(0.1, 5.3 - i * 0.62, f"{a} → {b}" + (" *" if bad else ""), fontsize=14, color=PINK if bad else "black")
pairs = [(a, b) for a, b in zip(marked, marked[1:]) if not (a == "</s>" and b == "<s>")]
for i, (a, b) in enumerate(pairs):
    ax.text(3.1, 5.3 - i * 0.62, f"{a} → {b}", fontsize=14, color=GREY if "<" in a + b else "black")
ax.text(0.1, 0.1, "* crosses two documents", fontsize=13, color=PINK)
save(fig, "03_doc_boundary")

# 12. GPT-3's training mix, share of tokens drawn from each source (Brown et al., 2020, Table 2.2).
mix = [("Common Crawl, filtered", 60), ("WebText2", 22), ("Books1", 8), ("Books2", 8), ("Wikipedia", 3)]
fig, ax = new_fig(height=4.4)
ax.barh([m[0] for m in mix][::-1], [m[1] for m in mix][::-1], color=BLUE)
for i, (_, v) in enumerate(mix[::-1]):
    ax.text(v + 1, i, f"{v}%", va="center", fontsize=14)
ax.set_xlim(0, 72); ax.set_xlabel("share of GPT-3's training mix (%)")
save(fig, "03_gpt3_mix")

# 13. FineWeb's pipeline (Penedo et al., 2024), with what each step removes.
steps = [("Common Crawl", "raw HTML pages", GREY), ("URL filter", "adult and spam sites", BLUE),
         ("Extract text", "menus, ads, page furniture", BLUE), ("Language ID", "pages not in English", BLUE),
         ("Quality filters", "short, repetitive pages", BLUE), ("MinHash dedup", "near-copies", BLUE),
         ("PII removal", "masks emails and IPs", BLUE), ("FineWeb", "15 trillion tokens", NAVY)]
fig, ax = diagram(wide=False, height=5.3, xlim=(0, 6), ylim=(0, 8))
for i, (name, drop, colour) in enumerate(steps):
    y = 7.2 - i * 1.0
    box(ax, 0.05, y, 2.5, 0.7, name, color=colour, size=14)
    ax.text(2.75, y + 0.35, drop, va="center", fontsize=14, color=PINK if colour == BLUE else colour)
    if i < len(steps) - 1:
        arrow(ax, 1.3, y - 0.02, 1.3, y - 0.28)
save(fig, "03_pipeline")

# 15. Share of Common Crawl: English 45.8% (cited in the deck), the rest combined, and an illustrative 0.1% language.
shares = [("English", 45.8, BLUE), ("all other\nlanguages", 100 - 45.8, GREY), ("a language at\n0.1% (illustrative)", 0.1, PINK)]
fig, ax = new_fig(height=4.4)
ax.barh([s[0] for s in shares][::-1], [s[1] for s in shares][::-1], color=[s[2] for s in shares][::-1])
for i, (_, v, _) in enumerate(shares[::-1]):
    ax.text(v + 1.2, i, f"{v:.1f}%", va="center", fontsize=14)
ax.set_xlim(0, 68); ax.set_xlabel("share of Common Crawl text (%)")
save(fig, "03_english_share")

# 16. C = 6ND for runs named in the deck, on a log axis.
runs6 = [("worked example", 100e6, 2e9), ("GPT-3", 175e9, 300e9), ("Gopher", 280e9, 300e9),
         ("Chinchilla", 70e9, 1.4e12), ("Llama 3.1 405B", 405e9, 15e12)]
fig, ax = new_fig(height=4.4)
vals = [6 * n * d for _, n, d in runs6]
ax.barh([r[0] for r in runs6][::-1], vals[::-1], color=[BLUE, BLUE, BLUE, BLUE, GREY][::-1])
for i, v in enumerate(vals[::-1]):
    m, e = f"{v:.1e}".split("e"); ax.text(v * 1.6, i, f"{m} × 10$^{{{int(e)}}}$", va="center", fontsize=13)
ax.set_xscale("log"); ax.set_xlim(1e17, 1e28); ax.set_xlabel("training operations, 6ND")
save(fig, "03_compute_models")

# 17. Three ways to split one model over four GPUs.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 6), ylim=(0, 6.3))
rows = [("Data parallel", ["full model\nbatch ¼"] * 4, BLUE), ("Tensor parallel", ["¼ of each\nmatrix"] * 4, VIOLET),
        ("Pipeline parallel", ["layers\n1–8", "layers\n9–16", "layers\n17–24", "layers\n25–32"], PINK)]
for r, (name, cells, colour) in enumerate(rows):
    y = 4.55 - r * 2.0
    ax.text(0.05, y + 1.15, name, fontsize=14, weight="bold", color=colour)
    for g, text in enumerate(cells):
        box(ax, 0.05 + g * 1.5, y, 1.38, 1.0, text, color=colour, size=13)
ax.text(0.05, 0.05, "four GPUs per row; 32 layers for the pipeline example", fontsize=13, color=GREY)
save(fig, "03_parallelism")

# 18. Kaplan et al. (2020), eq. 1.1: L(N) = (N_c / N)^alpha_N, N_c = 8.8e13 non-embedding weights, alpha_N = 0.076.
Nk = np.logspace(6, 12, 60); fitted = Nk <= 1.5e9
fig, ax = new_fig(height=4.8)
L = (8.8e13 / Nk) ** 0.076
ax.plot(Nk[fitted], L[fitted], color=BLUE, label="range Kaplan et al. measured")
ax.plot(Nk[~fitted], L[~fitted], color=BLUE, linestyle="--", label="extrapolated")
ax.text(1e8, 4.3, r"$L(N) = (8.8\times10^{13}/N)^{0.076}$", fontsize=15, color=NAVY)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("non-embedding weights N"); ax.set_ylabel("test loss (nats per token)")
ax.set_yticks([1.5, 2, 3, 4, 5], ["1.5", "2", "3", "4", "5"]); ax.minorticks_off(); ax.legend(loc="lower left")
save(fig, "03_kaplan")

# 19. At 20 tokens per weight, the text decides the largest compute-optimal model.
Dt = np.logspace(7, 14, 50)
fig, ax = new_fig(height=4.8)
ax.plot(Dt, Dt / 20, color=BLUE, label="N = D / 20")
for d, label, colour, off in [(200e6, "200M tokens\n→ 10M weights", PINK, (10, -38)), (15e12, "15T tokens\n→ 750B weights", NAVY, (-120, 10))]:
    ax.scatter([d], [d / 20], color=colour, s=70, zorder=5)
    ax.annotate(label, (d, d / 20), textcoords="offset points", xytext=off, fontsize=14, color=colour)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("training tokens D"); ax.set_ylabel("weights N"); ax.legend(loc="upper left")
save(fig, "03_tokens_limit")

# 20. Continued pretraining: same objective, new unlabelled text, two scores to check.
fig, ax = diagram(wide=False, height=4.8, xlim=(0, 6), ylim=(0, 5.5))
box(ax, 0.1, 3.7, 2.2, 1.2, "multilingual\nbase model", color=GREY, size=14)
box(ax, 3.7, 3.7, 2.2, 1.2, "adapted\nmodel", color=BLUE, size=14)
arrow(ax, 2.35, 4.3, 3.65, 4.3, color=NAVY)
ax.text(3.0, 4.95, "next-token loss", ha="center", fontsize=13, color=NAVY)
box(ax, 1.65, 2.2, 2.7, 0.9, "your unlabelled text\nSwahili news, say", color=VIOLET, size=13)
arrow(ax, 3.0, 3.15, 3.0, 4.15, color=VIOLET)
ax.text(0.1, 1.35, "target text score", fontsize=14); ax.text(4.3, 1.35, "should rise", fontsize=14, color=GREEN)
ax.text(0.1, 0.65, "general text score", fontsize=14); ax.text(4.3, 0.65, "may fall", fontsize=14, color=PINK)
ax.text(0.1, 0.0, "cost before you start: 6ND", fontsize=13, color=GREY)
save(fig, "03_continued")

# 22. Two steps of a decoding tree. Step 1 is the five-word distribution; step 2 is illustrative.
second = {"leo": [("saa", 0.40), ("asubuhi", 0.35), ("jioni", 0.25)], "kesho": [("asubuhi", 0.90), ("jioni", 0.10)]}
fig, ax = diagram(wide=False, height=5.2, xlim=(0, 6.4), ylim=(-0.6, 5.4))
box(ax, 0.0, 2.3, 1.35, 0.7, "Darasa\nlinaanza", color=GREY, size=13)
leaf_y = {"leo": [4.6, 3.8, 3.0], "kesho": [1.6, 0.8]}
for w, y in [("leo", 3.8), ("kesho", 1.2)]:
    first = base[words.index(w)]
    colour = BLUE if w == "leo" else PINK
    arrow(ax, 1.4, 2.65, 1.95, y + 0.3, color=colour, lw=3)
    box(ax, 2.0, y, 1.2, 0.6, f"{w} {first:.2f}", color=colour, size=13)
    for (nw, q), ly in zip(second[w], leaf_y[w]):
        on = (w == "leo" and nw == "saa") or (w == "kesho" and nw == "asubuhi")
        arrow(ax, 3.25, y + 0.3, 3.75, ly + 0.25, color=colour if on else GREY, lw=3 if on else 1.5)
        ax.text(3.8, ly + 0.25, f"{nw} {q:.2f}", va="center", fontsize=13)
        ax.text(6.35, ly + 0.25, f"{first * q:.3f}", va="center", ha="right", fontsize=13,
                color=colour if on else GREY, weight="bold" if on else "normal")
ax.text(6.35, 5.25, "path", ha="right", fontsize=13, color=GREY)
ax.text(0.0, -0.1, "greedy: leo saa, 0.200", fontsize=14, color=BLUE)
ax.text(0.0, -0.6, "beam, width 2: kesho asubuhi, 0.225", fontsize=14, color=PINK)
save(fig, "03_decoding_tree")

# 23. The training loop of the lab, step by step, with the held-out check that never updates W.
fig, ax = diagram(wide=True, height=2.9, xlim=(0, 12.4), ylim=(0, 3))
loop = [("batch\nx, y", GREY), ("p = softmax(W[x])", BLUE), ("grad = p − one-hot(y)", PINK), ("W −= lr · grad", NAVY)]
for i, (text, colour) in enumerate(loop):
    box(ax, 0.1 + i * 3.1, 1.6, 2.7, 1.0, text, color=colour, size=14)
    if i < 3:
        arrow(ax, 2.85 + i * 3.1, 2.1, 3.15 + i * 3.1, 2.1)
arrow(ax, 10.65, 1.55, 1.45, 1.55, color=NAVY)
ax.text(6.2, 1.15, "next step", ha="center", fontsize=13, color=NAVY)
box(ax, 6.3, 0.05, 5.9, 0.75, "every k steps: held-out loss, no update", color=GREEN, size=14, fill=False)
save(fig, "03_train_loop")
