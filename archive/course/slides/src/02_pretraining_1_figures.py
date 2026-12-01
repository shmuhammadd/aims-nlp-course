"""Figures for lecture 2. The decoder is the one in tutorial 2 (seed 42, same draw order), so the pictures match the lab."""
from figstyle import *

rng = np.random.default_rng(42)


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


T, d, V = 6, 8, 12
emb = rng.normal(0, .2, (V, d)); pos = rng.normal(0, .2, (T, d))
Wq, Wk, Wv, Wo = [rng.normal(0, .2, (d, d)) for _ in range(4)]
W1 = rng.normal(0, .2, (d, 2 * d)); W2 = rng.normal(0, .2, (2 * d, d))
head = rng.normal(0, .2, (d, V))
norm = lambda x: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)


def decoder(tokens, causal=True):
    x = emb[tokens] + pos[:len(tokens)]
    z = norm(x); q, k, v = z @ Wq, z @ Wk, z @ Wv
    scores = q @ k.T / np.sqrt(d)
    if causal: scores = np.where(np.triu(np.ones(scores.shape, dtype=bool), 1), -np.inf, scores)
    a = softmax(scores)
    h = x + (a @ v) @ Wo
    h = h + np.maximum(norm(h) @ W1, 0) @ W2
    return norm(h) @ head, a


seq = np.array([1, 3, 5, 7, 2, 4])
logits, a = decoder(seq)

# 1. The causal attention weights of the lab's block.
fig, ax = new_fig()
ax.imshow(a, cmap="Blues", vmin=0, vmax=1)
for i in range(T):
    for j in range(T):
        ax.text(j, i, f"{a[i, j]:.2f}" if j <= i else "0", ha="center", va="center", fontsize=12,
                color="white" if a[i, j] > 0.5 else ("#000000" if j <= i else GREY))
ax.set_xlabel("key position (attended to)"); ax.set_ylabel("query position")
ax.set_xticks(range(T)); ax.set_yticks(range(T)); ax.spines[:].set_visible(False)
ax.set_title("Each row sees its prefix only")
save(fig, "02_attention")

# 2. Change the tokens from position `cut` on; measure the largest change in the logits before `cut`.
cuts = range(1, T)
leak = {True: [], False: []}
for causal in (True, False):
    base = decoder(seq, causal)[0]
    for cut in cuts:
        alt = seq.copy(); alt[cut:] = (alt[cut:] + 1) % V
        leak[causal].append(np.abs(base[:cut] - decoder(alt, causal)[0][:cut]).max())
fig, ax = new_fig()
ax.plot(cuts, leak[False], color=PINK, marker="o", label="no mask")
ax.plot(cuts, leak[True], color=BLUE, marker="o", label="causal mask")
ax.set_xlabel("first changed position"); ax.set_ylabel("largest change in earlier logits")
ax.set_xticks(list(cuts)); ax.legend(); ax.set_title("The mask makes the change exactly 0")
save(fig, "02_leak")

# 3. Largest attention weight over 16 random keys, with and without the 1/sqrt(d_k) factor.
dims = [4, 16, 64, 256, 1024]
r = np.random.default_rng(42)
raw, scaled = [], []
for dk in dims:
    q, k = r.normal(size=(500, 1, dk)), r.normal(size=(500, 16, dk))
    s = (q * k).sum(-1)
    raw.append(softmax(s).max(-1).mean()); scaled.append(softmax(s / np.sqrt(dk)).max(-1).mean())
fig, ax = new_fig()
ax.plot(dims, raw, color=PINK, marker="o", label="no scaling")
ax.plot(dims, scaled, color=BLUE, marker="o", label=r"divided by $\sqrt{d_k}$")
ax.axhline(1 / 16, color=GREY, linestyle=":", linewidth=1.5); ax.text(4, 0.09, "uniform: 1/16", color=GREY, fontsize=13)
ax.set_xscale("log", base=2); ax.set_xticks(dims, [str(x) for x in dims]); ax.set_ylim(0, 1.05)
ax.set_xlabel(r"head width $d_k$"); ax.set_ylabel("mean largest weight, 16 keys"); ax.legend(loc="center left")
ax.set_title("Unscaled scores saturate the softmax")
save(fig, "02_scaling")

# 4. Parameter share of one GPT-2 small block.
parts = {"attention": 2_362_368, "MLP": 4_722_432, "norms": 3_072}
fig, ax = new_fig()
bars = ax.bar(list(parts), [v / 1e6 for v in parts.values()], color=[BLUE, VIOLET, GREY])
for b, v in zip(bars, parts.values()):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{v:,}", ha="center", fontsize=13)
ax.set_ylabel("parameters (millions)"); ax.set_ylim(0, 5.4); ax.set_title("One block: 7,087,872 parameters")
save(fig, "02_params")


def stream_arrow(ax, x0, y0, x1, y1, color=GREY):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5, shrinkA=0, shrinkB=0))


# 5. The pre-norm block as a running sum: two branches read a normalised copy and add back.
fig, ax = diagram(wide=False, height=3.6, xlim=(0, 12), ylim=(0, 7.2))
ax.plot([0.2, 11.6], [1.4, 1.4], color=NAVY, lw=4)
stream_arrow(ax, 11.0, 1.4, 11.8, 1.4, NAVY)
for xp in (4.7, 10.0):
    ax.add_patch(plt.Circle((xp, 1.4), 0.38, fc="white", ec=NAVY, lw=2.5, zorder=3))
    ax.text(xp, 1.4, "+", ha="center", va="center", fontsize=20, weight="bold", color=NAVY, zorder=4)
for x0, name, col, note in ((0.6, "Attention", BLUE, "mixes positions"), (5.9, "MLP", VIOLET, "each position alone")):
    box(ax, x0, 3.4, 1.7, 1.2, "Norm", GREY, size=16)
    box(ax, x0 + 2.2, 3.4, 2.4, 1.2, name, col, size=16)
    stream_arrow(ax, x0 + 0.85, 1.4, x0 + 0.85, 3.35)
    stream_arrow(ax, x0 + 1.75, 4.0, x0 + 2.15, 4.0)
    xp = 4.7 if name == "Attention" else 10.0
    stream_arrow(ax, xp, 3.35, xp, 1.8)
    ax.text(x0 + 3.4, 5.0, note, ha="center", fontsize=15, color=col)
ax.text(0.2, 0.4, "X  (B, T, d)", fontsize=16, color=NAVY)
ax.text(11.8, 0.4, "Y  (B, T, d)", fontsize=16, color=NAVY, ha="right")
save(fig, "02_block")

# 6. The two-token worked example: scaled scores, then the softmax of each row.
Qw = np.array([[2., 0.], [1., 1.]]); Vw = np.array([[1., 0.], [0., 2.]])
Sw = Qw @ Qw.T / np.sqrt(2)
fig, ax = diagram(wide=False, height=2.9, xlim=(0, 12), ylim=(0, 5.8))
for gx, m, label in ((1.4, Sw, "scores ÷ √2"), (7.6, softmax(Sw), "weights A")):
    grid(ax, gx, 0.3, m, cell=1.6, labels_x=["key 0", "key 1"], labels_y=["q 0", "q 1"], size=15, vmin=0, vmax=3)
    ax.text(gx + 1.6, 4.6, label, ha="center", fontsize=15, weight="bold")
arrow(ax, 5.0, 1.9, 7.0, 1.9, text="softmax", size=14)
save(fig, "02_worked")

# 7. Transfer from ImageNet: keep the trained layers, train the top a little, add a new head.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 6), ylim=(0, 5))
layers = ["edges, colours", "textures", "parts", "objects"]
for x0, top, cols, head_col in ((0.2, "ImageNet", [BLUE] * 4, BLUE), (3.4, "Flowers", [GREY, GREY, VIOLET, VIOLET], PINK)):
    ax.text(x0 + 1.2, 4.55, top, ha="center", fontsize=16, weight="bold")
    for i, (lab, c) in enumerate(zip(layers, cols)):
        box(ax, x0, 0.75 + 0.7 * i, 2.4, 0.55, lab, c, size=13)
    box(ax, x0, 3.6, 2.4, 0.6, "1,000 classes" if top == "ImageNet" else "flower species", head_col, size=13)
arrow(ax, 2.7, 2.2, 3.3, 2.2)
for x, t, c in ((0.2, "grey: kept", GREY), (2.1, "violet: trained a little", VIOLET)):
    ax.text(x, 0.2, t, fontsize=13, color=c)
ax.text(5.8, 0.2, "pink: new", fontsize=13, color=PINK, ha="right")
save(fig, "02_imagenet")

# 8. The free label: one sentence gives one training example per position.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 6), ylim=(0, 5))
words = ["the", "class", "starts", "today"]
ax.text(0.1, 4.25, "text:", fontsize=14, color=GREY, va="center")
for j, w in enumerate(words):
    box(ax, 1.2 + 1.2 * j, 3.95, 1.1, 0.6, w, GREY, size=14)
ax.text(0.2, 3.3, "input", fontsize=14, color=BLUE, weight="bold")
ax.text(4.8, 3.3, "label", fontsize=14, color=PINK, weight="bold")
for i in range(3):
    y = 2.35 - 0.9 * i
    box(ax, 0.2, y, 0.95 * (i + 1) + 0.5, 0.6, " ".join(words[:i + 1]), BLUE, fill=False, size=14)
    arrow(ax, 0.75 + 0.95 * (i + 1), y + 0.3, 4.65, y + 0.3)
    box(ax, 4.7, y, 1.2, 0.6, words[i + 1], PINK, size=14)
save(fig, "02_free_label")

# 9. ULMFiT: the same weights pass through three stages; only the last needs labels.
fig, ax = diagram(wide=False, height=1.9, xlim=(0, 12), ylim=(0, 3.8))
for i, (txt, note, c) in enumerate((("1 Wikipedia\nnext word", "no labels", BLUE), ("2 your text\nnext word", "no labels", BLUE),
                                     ("3 your labels\nlabel", "a few hundred", PINK))):
    box(ax, 0.2 + 4.1 * i, 1.0, 3.4, 2.4, txt, c, size=15)
    ax.text(1.9 + 4.1 * i, 0.15, note, ha="center", fontsize=14, color=c)
    if i < 2:
        arrow(ax, 3.65 + 4.1 * i, 2.2, 4.25 + 4.1 * i, 2.2, lw=2.5)
save(fig, "02_ulmfit")

# 10. ELMo: a forward and a backward LSTM; a word's vector combines both at its position.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 6), ylim=(0, 5))
toks = ["a", "cute", "puppy"]; cx = [1.7, 3.3, 4.9]
ax.add_patch(plt.Rectangle((2.65, 0.15), 1.3, 4.7, fc=PINK, alpha=0.12, ec="none"))
ax.text(0.05, 1.6, "forward", fontsize=13, color=BLUE, va="center")
ax.text(0.05, 2.8, "backward", fontsize=13, color=VIOLET, va="center")
for j, (t, x) in enumerate(zip(toks, cx)):
    ax.text(x, 0.55, t, ha="center", fontsize=15, weight="bold")
    stream_arrow(ax, x, 0.85, x, 1.3)
    box(ax, x - 0.45, 1.3, 0.9, 0.6, "", BLUE)
    box(ax, x - 0.45, 2.5, 0.9, 0.6, "", VIOLET)
    if j < 2:
        stream_arrow(ax, x + 0.5, 1.6, cx[j + 1] - 0.5, 1.6, BLUE)
        stream_arrow(ax, cx[j + 1] - 0.5, 2.8, x + 0.5, 2.8, VIOLET)
stream_arrow(ax, 3.3, 3.15, 3.3, 3.6)
box(ax, 2.0, 3.65, 2.6, 0.75, "vector for \"cute\"", PINK, size=14)
ax.text(3.3, 4.55, "weighted sum of both rows", ha="center", fontsize=13, color=PINK)
save(fig, "02_elmo")

# 11. Encoder against decoder: which keys each query may read. Red cells hold the next token, the decoder's target.
toks = ["I", "love", "fresh", "cake"]
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for gx, m, name in ((1.9, np.ones((4, 4)), "Encoder: both ways"), (7.4, np.tril(np.ones((4, 4))), "Decoder: left only")):
    grid(ax, gx, 2.0, m, cell=1.05, fmt="{:.0f}", labels_x=toks, labels_y=toks if gx < 5 else None, size=14, vmin=0, vmax=1)
    ax.text(gx + 2.1, 7.2, name, ha="center", fontsize=15, weight="bold")
    for i in range(3):  # row i would predict token i + 1
        ax.add_patch(plt.Rectangle((gx + (i + 1) * 1.05, 2.0 + (3 - i) * 1.05), 1.05, 1.05, fill=False, ec=PINK, lw=3.5))
ax.text(6.0, 1.0, "pink frame: the next token, the row's answer", ha="center", fontsize=14, color=PINK)
ax.text(6.0, 0.2, "1 = may read, 0 = hidden", ha="center", fontsize=13, color=GREY)
save(fig, "02_enc_dec_masks")

# 12. Encoder-decoder: one 6x6 picture of who reads whom. Source "Darasa linaanza leo", target "class starts today".
src_t, tgt_t = ["Darasa", "linaanza", "leo"], ["class", "starts", "today"]
labels = src_t + tgt_t
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
c, x0, y0 = 1.05, 3.6, 1.3
for i in range(6):
    for j in range(6):
        if i < 3: col = BLUE if j < 3 else None
        else: col = ORANGE if j < 3 else (VIOLET if j - 3 <= i - 3 else None)
        ax.add_patch(plt.Rectangle((x0 + j * c, y0 + (5 - i) * c), c, c, fc=col or "white", ec=GREY if col is None else "white", lw=1))
for k, lab in enumerate(labels):
    ax.text(x0 - 0.12, y0 + (5 - k + 0.5) * c, lab, ha="right", va="center", fontsize=14)
    ax.text(x0 + (k + 0.5) * c, y0 + 6 * c + 0.12, lab, ha="center", va="bottom", fontsize=14, rotation=60, rotation_mode="anchor")
for txt, x, col in (("encoder", 0.3, BLUE), ("cross-attention", 3.0, ORANGE), ("decoder, causal", 7.2, VIOLET)):
    ax.text(x, 0.2, txt, fontsize=14, color=col, weight="bold")
save(fig, "02_enc_dec")

# 13. Masked language modelling on one sentence. Illustrative choice of 3 of 20 tokens, one of each kind.
sent = "after school the children walked to the market to buy bread , milk and fresh fruit for their mother .".split()
change = {7: ("[MASK]", BLUE), 12: ("river", ORANGE), 18: ("mother", VIOLET)}
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 6), ylim=(0, 5))
ax.text(0.1, 4.7, "input to the model (illustrative)", fontsize=14, color=GREY)
for k, w in enumerate(sent):
    r, cpos = divmod(k, 5)
    t, col = change.get(k, (w, None))
    ax.text(0.1 + 1.2 * cpos, 4.05 - 0.6 * r, t, fontsize=14, weight="bold" if col else "normal", color=col or "black",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=col) if col else None)
for k, (txt, col) in enumerate((("[MASK]  → predict market   80%", BLUE), ("river  → predict milk   10%", ORANGE),
                                 ("mother → predict mother   10%", VIOLET), ("other 17 tokens: no loss", GREY))):
    ax.text(0.1, 1.45 - 0.42 * k, txt, fontsize=14, color=col)
save(fig, "02_mlm")

# 14. Of every 1,000 tokens, how many land in each group under the 15% and 80/10/10 rule.
N = 1000
groups = {"[MASK]": N * .15 * .8, "random": N * .15 * .1, "unchanged": N * .15 * .1}
fig, ax = new_fig(height=4.6)
bars = ax.bar(list(groups), list(groups.values()), color=[BLUE, ORANGE, VIOLET])
for b, v in zip(bars, groups.values()):
    ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}", ha="center", fontsize=15)
ax.set_ylabel("tokens per 1,000 with a loss"); ax.set_ylim(0, 140)
ax.text(2.4, 110, f"not chosen: {N * .85:.0f}\nno loss", ha="right", fontsize=14, color=GREY)
save(fig, "02_mask_counts")

# 15. Next-sentence prediction: two segments, one decision read from [CLS].
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 6), ylim=(0, 5))
segs = [("[CLS]", 0.9, PINK), ("sentence A", 1.5, BLUE), ("[SEP]", 0.8, GREY), ("sentence B", 1.5, VIOLET), ("[SEP]", 0.8, GREY)]
x = 0.1
for t, w, col in segs:
    box(ax, x, 2.5, w - 0.08, 0.55, t, col, size=13); x += w
box(ax, 0.1, 3.3, 5.82, 0.6, "BERT", NAVY, size=15)
arrow(ax, 0.55, 3.95, 0.55, 4.3, color=PINK)
ax.text(0.95, 4.45, "IsNext or NotNext", fontsize=15, color=PINK, weight="bold", va="center")
for k, (txt, col) in enumerate((("A: I enjoy reading books.", BLUE), ("B: I finished a novel yesterday.", VIOLET),
                                 ("     → IsNext", PINK), ("B: The dog ran down the street.", VIOLET), ("     → NotNext", PINK))):
    ax.text(0.1, 1.95 - 0.42 * k, txt, fontsize=14, color=col)
save(fig, "02_nsp")

# 16. Fine-tuning heads: the same encoder, a small layer on top; every head outputs labels or scores, never text.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 6), ylim=(0, 5))
for p, (inp, kind) in enumerate((("[CLS] text [SEP]", "cls"), ("[CLS] A [SEP] B [SEP]", "cls"), ("each token", "tok"), ("question [SEP] passage", "span"))):
    x0, y0 = 0.1 + 3.0 * (p % 2), 2.6 - 2.5 * (p // 2)
    ax.text(x0 + 1.4, y0 + 0.1, inp, ha="center", fontsize=13)
    box(ax, x0, y0 + 0.5, 2.8, 0.6, "BERT", NAVY, size=15)
    if kind == "cls":
        box(ax, x0, y0 + 1.4, 1.2, 0.5, "label", PINK, size=14)
    elif kind == "tok":
        for j in range(4):
            box(ax, x0 + 0.72 * j, y0 + 1.4, 0.64, 0.5, "tag", PINK, size=14)
    else:
        box(ax, x0 + 0.2, y0 + 1.4, 1.1, 0.5, "start", PINK, size=14); box(ax, x0 + 1.5, y0 + 1.4, 1.1, 0.5, "end", PINK, size=14)
save(fig, "02_heads")

# 17. The lab's masked losses (notebook section 3, seed 42). Larger type: this picture shares its column with a table.
plt.rcParams.update({"xtick.labelsize": 16, "ytick.labelsize": 16, "axes.labelsize": 17, "legend.fontsize": 16})
lab = {"left neighbour\nonly": 1.343, "both\nneighbours": 0.718}
fig, ax = new_fig(height=3.0)
bars = ax.bar(list(lab), list(lab.values()), color=[PINK, BLUE], width=0.55)
for b, v in zip(bars, lab.values()):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", fontsize=17)
ax.set_ylabel("loss, hidden positions"); ax.set_ylim(0, 1.6)
ax.text(0.5, 1.15, f"−{1 - 0.718 / 1.343:.0%}", ha="center", fontsize=16, color=GREY, weight="bold")
save(fig, "02_lab_losses")

# 18. Share of positions that have been a target at least once after n passes, masks redrawn each pass.
n = np.arange(0, 21)
fig, ax = new_fig(height=3.0)
ax.plot(n, 1 - 0.85 ** n, color=BLUE, marker="o", markersize=4, label="masked, 15% a pass")
ax.plot(n, (n >= 1).astype(float), color=PINK, drawstyle="steps-post", label="causal")
for k in (1, 5, 14):
    ax.annotate(f"{1 - 0.85 ** k:.0%}", (k, 1 - 0.85 ** k), textcoords="offset points", xytext=(6, -20), fontsize=16, color=BLUE)
ax.set_xlabel("passes over the text"); ax.set_ylabel("positions trained"); ax.set_ylim(0, 1.08)
ax.set_xticks([0, 5, 10, 15, 20]); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.legend(loc="center right")
save(fig, "02_passes")
