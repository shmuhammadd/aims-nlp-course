"""Figures for lecture 7. The similarity matrix repeats tutorial 7 (seed 42), so the heatmap matches the notebook."""
from figstyle import *

rng = np.random.default_rng(42)


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True); e = np.exp(z); return e / e.sum(axis=-1, keepdims=True)


# The tutorial's world: six 8x8 images, label vectors, blue-right held out.
colors, names = np.eye(3), ["red", "green", "blue"]
images, text, labels = [], [], []
for c in range(3):
    for side in range(2):
        im = np.zeros((8, 8, 3)); im[2:6, side * 4:side * 4 + 4] = colors[c]
        images.append(im); text.append(np.r_[colors[c], np.eye(2)[side]]); labels.append(names[c] + (" left", " right")[side])
X = np.array(images).reshape(6, -1); X /= np.linalg.norm(X, axis=1, keepdims=True)
T = np.array(text); T /= np.linalg.norm(T, axis=1, keepdims=True)
train, tau = np.arange(5), 0.2
W = rng.normal(0, 0.05, (X.shape[1], T.shape[1]))
for step in range(201):
    Z = X[train] @ W; norms = np.linalg.norm(Z, axis=1, keepdims=True); U = Z / norms
    S = U @ T[train].T / tau; row, col = softmax(S), softmax(S.T)
    dU = (row - np.eye(5) + col.T - np.eye(5)) / 10 @ T[train] / tau
    W -= 0.1 * X[train].T @ ((dU - U * (dU * U).sum(axis=1, keepdims=True)) / norms)
Z = X @ W; S = (Z / np.linalg.norm(Z, axis=1, keepdims=True)) @ T.T / tau

# 1. Similarity matrix after training, with the held-out row and column marked.
fig, ax = new_fig(height=5.4)
ax.imshow(S, cmap="Blues", vmin=-4.5, vmax=4.5)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{S[i, j]:.1f}", ha="center", va="center", fontsize=12, color="white" if S[i, j] > 2 else "black")
ax.set_xticks(range(6), labels, rotation=45, ha="right", fontsize=12); ax.set_yticks(range(6), labels, fontsize=12)
ax.axhline(4.5, color=PINK, linewidth=2.5); ax.axvline(4.5, color=PINK, linewidth=2.5)
ax.set_xlabel("caption"); ax.set_ylabel("image"); ax.set_title("Blue right was never trained")
for s in ax.spines.values(): s.set_visible(False)
save(fig, "08_similarity")

# 2. One image against three captions (cosines 0.8, 0.6, 0.1): the temperature decides how sharp the softmax is.
cos = np.array([0.8, 0.6, 0.1]); taus = [1.0, 0.2, 0.07]
fig, ax = new_fig()
for k, (t, colour) in enumerate(zip(taus, [GREY, VIOLET, BLUE])):
    p = softmax(cos / t)
    print("tau", t, "probabilities", np.round(p, 3))
    ax.bar(np.arange(3) + (k - 1) * 0.27, p, 0.25, color=colour, label=rf"$\tau = {t}$")
ax.set_xticks(range(3), ["own caption\ncos 0.8", "near miss\ncos 0.6", "unrelated\ncos 0.1"])
ax.set_ylabel("softmax probability"); ax.set_ylim(0, 1.05); ax.legend(loc="upper right")
ax.set_title("Lower temperature, sharper choice")
save(fig, "08_temperature")

# 3. Patch grids for a 224-pixel image: patch size 32 gives 49 tokens, patch size 16 gives 196. Below: the patch-32 sequence entering the ViT.
fig = plt.figure(figsize=(6.0, 5.4))
gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1.6])
for k, patch in enumerate([32, 16]):
    ax = fig.add_subplot(gs[0, k]); n = 224 // patch
    for m in range(n + 1):
        ax.plot([0, 224], [m * patch] * 2, color=BLUE, linewidth=1); ax.plot([m * patch] * 2, [0, 224], color=BLUE, linewidth=1)
    ax.add_patch(plt.Rectangle((0, 224 - patch), patch, patch, color=PINK))
    ax.set_xlim(-2, 226); ax.set_ylim(-2, 226); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.set_title(rf"patch {patch}: ${n}\times{n} = {n * n}$", fontsize=15)
ax = fig.add_subplot(gs[1, :]); ax.set_xlim(0, 12); ax.set_ylim(0, 3.2); ax.axis("off")
for j, t in enumerate(["CLS", "1", "2", "3", "…", "49"]):
    box(ax, 0.1 + j * 1.15, 1.6, 1.0, 1.0, t, PINK if t == "1" else (NAVY if t == "CLS" else BLUE), size=13)
ax.text(3.5, 0.75, "+ position embedding", ha="center", va="center", fontsize=13, color=GREY)
arrow(ax, 7.1, 2.1, 8.1, 2.1, color=NAVY)
box(ax, 8.2, 1.4, 3.7, 1.4, "Transformer", NAVY, size=14)
save(fig, "08_patches")

# 4. Retrieval when the caption embeddings get noisier (stand-in for a weaker text tower). 200 pairs, 32 dimensions.
def recall_at_k(S, k):
    d = np.diag(S)
    return ((S > d[:, None]).sum(1) < k).mean(), ((S > d[None, :]).sum(0) < k).mean()

rng = np.random.default_rng(42)
N, d = 200, 32
img = rng.normal(size=(N, d)); img /= np.linalg.norm(img, axis=1, keepdims=True)
noise = rng.normal(size=(N, d))
sigmas = np.linspace(0, 0.6, 25); r1, r5 = [], []
for s in sigmas:
    txt = img + s * noise; txt /= np.linalg.norm(txt, axis=1, keepdims=True)
    r1.append(recall_at_k(img @ txt.T, 1)[0]); r5.append(recall_at_k(img @ txt.T, 5)[0])
fig, ax = new_fig(wide=True, height=4.4)
ax.plot(sigmas, r1, color=BLUE, label="image-to-text recall@1")
ax.plot(sigmas, r5, color=PINK, label="image-to-text recall@5")
ax.axhline(5 / N, color=GREY, linestyle=":", linewidth=1.5); ax.text(0.6, 5 / N + 0.03, "random ranker, k = 5", color=GREY, fontsize=13, ha="right")
ax.set_xlabel(r"noise added to each caption embedding, $\sigma$ (toy: 200 pairs, 32 dimensions)"); ax.set_ylabel("recall")
ax.set_ylim(0, 1.05); ax.legend(loc="upper right")
save(fig, "08_recall_noise")


# Diagrams and worked-example plots for Parts 1 to 3. The 3x3 matrix is the slides' worked example (tutorial section 4).
from matplotlib.patches import Rectangle, Circle

S3 = np.array([[3., 1., 0.], [1., 2., 3.], [0., 1., 4.]])


def matrix_panel(ax, M, title, fmt="{:.2f}", cmap="Blues", vmax=None, ring=None):
    """A 3x3 heat-map with printed values; the diagonal (matched pairs) is outlined. ring: cells to circle."""
    vmax = M.max() if vmax is None else vmax
    ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if M[i, j] > 0.6 * vmax else "black")
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=GREEN, lw=3))
    for (i, j), colour in (ring or {}).items():
        ax.add_patch(Circle((j, i), 0.38, fill=False, ec=colour, lw=3))
    n = M.shape[0]
    ax.set_xticks(range(n), range(1, n + 1), fontsize=14); ax.set_yticks(range(n), range(1, n + 1), fontsize=14)
    ax.set_xlabel("caption", fontsize=14); ax.set_ylabel("image", fontsize=14)
    ax.tick_params(length=0); ax.set_title(title, fontsize=14, weight="normal")
    for s in ax.spines.values(): s.set_visible(False)


# 5. CLIP's two towers: image and caption go through separate encoders into one 512-wide space.
fig, ax = diagram(wide=False, height=4.2, xlim=(0, 12), ylim=(0, 10))
for cx, inp, enc, colour in [(2.6, "image I", "image encoder f\n(ViT)", BLUE), (9.4, "caption t\n\"a goat at a market\"", "text encoder g\n(Transformer)", VIOLET)]:
    ax.text(cx, 0.9, inp, ha="center", va="center", fontsize=14)
    arrow(ax, cx, 1.7, cx, 2.4)
    box(ax, cx - 2.2, 2.4, 4.4, 1.5, enc, colour, size=14)
    arrow(ax, cx, 3.9, cx, 4.4)
    box(ax, cx - 2.2, 4.4, 4.4, 1.1, "project to 512,\nnormalise", colour, size=13, fill=False)
    arrow(ax, cx, 5.5, cx, 6.2)
    for k in range(6):
        ax.add_patch(Rectangle((cx - 1.5 + k * 0.5, 6.2), 0.5, 0.5, fc=colour, ec="white", alpha=0.35 + 0.1 * k))
    ax.text(cx, 7.0, "u" if cx < 6 else "v", ha="center", fontsize=16, style="italic")
    arrow(ax, cx, 7.5, 6 + (cx - 6) * 0.25, 8.3, color=NAVY)
box(ax, 4.2, 8.3, 3.6, 1.2, "cosine u·v", NAVY, size=14)
ax.text(6, 4.8, "no shared\nweights", ha="center", va="center", fontsize=13, color=GREY)
save(fig, "08_two_towers")

# 6. A batch of N = 4 pairs: 4 matched cells on the diagonal, 12 free negatives.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
N4 = 4
for i in range(N4):
    for j in range(N4):
        ax.add_patch(Rectangle((3 + j * 1.6, 7 - i * 1.6), 1.5, 1.5, fc=GREEN if i == j else GREY, alpha=1 if i == j else 0.35, ec="white"))
        ax.text(3.75 + j * 1.6, 7.75 - i * 1.6, "+" if i == j else "−", ha="center", va="center", fontsize=20, color="white" if i == j else "black")
    ax.text(2.8, 7.75 - i * 1.6, f"image {i + 1}", ha="right", va="center", fontsize=14)
    ax.text(3.75 + i * 1.6, 8.7, f"cap. {i + 1}", ha="center", va="bottom", fontsize=14)
ax.text(6.2, 1.2, f"N = {N4}: {N4} matches, {N4 * N4 - N4} negatives", ha="center", fontsize=15)
save(fig, "08_batch_matrix")

# 7. The worked 3x3 matrix after a softmax along rows (image to text) and along columns (text to image).
P_row, P_col = softmax(S3), softmax(S3.T).T
fig, axes = new_fig(ncols=2, height=3.2)
matrix_panel(axes[0], P_row, "rows sum to 1\n(image → text)", vmax=1)
matrix_panel(axes[1], P_col, "columns sum to 1\n(text → image)", vmax=1)
save(fig, "08_row_col_softmax")

# 8. Two photos of one market and two captions that both fit: the loss pushes apart pairs that are true.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
caps, ims = ["\"a market\"", "\"people at\na market\""], ["market\nphoto 1", "market\nphoto 2"]
for i in range(2):
    for j in range(2):
        same = i == j
        ax.add_patch(Rectangle((3.6 + j * 3.6, 4.6 - i * 3.6), 3.4, 3.4, fc=GREEN if same else PINK, alpha=0.9 if same else 0.25, ec="white"))
        ax.text(5.3 + j * 3.6, 6.3 - i * 3.6, "pulled\ntogether" if same else "pushed apart,\nbut it fits", ha="center", va="center",
                fontsize=14, color="white" if same else PINK, weight="bold")
    ax.text(3.4, 6.3 - i * 3.6, ims[i], ha="right", va="center", fontsize=14)
    ax.text(5.3 + i * 3.6, 8.2, caps[i], ha="center", va="bottom", fontsize=14)
save(fig, "08_false_negative")

# 9. SigLIP's loss on the worked matrix, cell by cell: -log sigmoid(z (S + b)). The totals / 3 are the slide's 2.856 and 1.213.
z = 2 * np.eye(3) - 1
fig, axes = new_fig(ncols=2, height=3.4)
for ax, b in zip(axes, [0.0, -2.0]):
    cell = np.log1p(np.exp(-z * (S3 + b)))
    print("sigmoid loss, b =", b, round(cell.sum() / 3, 4))
    matrix_panel(ax, cell, f"b = {b:g}: loss {cell.sum() / 3:.3f}", cmap="Reds", vmax=4.1)
save(fig, "08_sigmoid_cells")

# 10. Zero-shot classification: one image scored against one prompt per class. A diagram; no scores are shown.
fig, ax = diagram(wide=False, height=3.2, xlim=(0, 12), ylim=(0, 6.4))
box(ax, 0.1, 4.6, 2.6, 1.4, "painting", GREY, size=14)
arrow(ax, 1.4, 4.6, 1.4, 3.9)
box(ax, 0.1, 2.3, 2.6, 1.6, "image\nencoder", BLUE, size=14)
arrow(ax, 1.4, 2.3, 1.4, 1.5); ax.text(1.4, 1.0, "u", ha="center", va="center", fontsize=16, style="italic")
for k, e in enumerate(["amusement", "awe", "…", "sadness"]):
    ax.text(3.6, 5.6 - k * 0.9, "…" if e == "…" else f"a painting that evokes {e}", va="center", fontsize=14, color=VIOLET)
ax.text(3.6, 2.0, "8 prompts → text encoder → 8 vectors v", va="center", fontsize=13, color=VIOLET)
arrow(ax, 1.9, 1.0, 3.5, 1.0, color=NAVY)
ax.text(3.6, 1.0, "score = u·v / τ;  label = highest score", va="center", fontsize=14, color=NAVY, weight="bold")
save(fig, "08_zero_shot")

# 11. Recall@1 on the worked matrix: the top cell of each row (image to text) and of each column (text to image).
fig, axes = new_fig(ncols=2, height=3.4)
rows_top, cols_top = S3.argmax(1), S3.argmax(0)
matrix_panel(axes[0], S3, f"image → text: {np.mean(rows_top == np.arange(3)) * 3:.0f}/3", fmt="{:.0f}",
             ring={(i, j): GREEN if i == j else PINK for i, j in enumerate(rows_top)})
matrix_panel(axes[1], S3, f"text → image: {np.mean(cols_top == np.arange(3)) * 3:.0f}/3", fmt="{:.0f}",
             ring={(i, j): GREEN if i == j else PINK for j, i in enumerate(cols_top)})
save(fig, "08_recall_hits")

# 12. The frozen-feature baseline: encode once, save, fit a small classifier. 1,658 x 512 x 4 bytes = 3.4 MB.
fig, ax = diagram(wide=False, height=3.4, xlim=(0, 12), ylim=(0, 6.8))
steps = [(0.2, 4.2, "1,658 paintings", GREY, True), (6.4, 4.2, "CLIP ViT-B/32\nfrozen, run once", GREY, False),
         (6.4, 1.2, f"features 1,658 × 512\n{1658 * 512 * 4 / 1e6:.1f} MB on disk", NAVY, True), (0.2, 1.2, "logistic regression\ntrained", BLUE, False)]
for x, y, text_, colour, outline in steps:
    box(ax, x, y, 5.4, 1.8, text_, colour, size=14, fill=not outline)
arrow(ax, 5.6, 5.1, 6.4, 5.1, color=NAVY); arrow(ax, 9.1, 4.2, 9.1, 3.0, color=NAVY); arrow(ax, 6.4, 2.1, 5.6, 2.1, color=NAVY)
ax.text(9.25, 3.6, "save", va="center", fontsize=13, color=NAVY)
ax.text(2.9, 0.55, "no GPU needed", ha="center", va="center", fontsize=13, color=GREY)
save(fig, "08_frozen_pipeline")

# 13. Two captions with opposite meanings hold the same words: a model that ignores order cannot tell them apart.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
a, b = "the cup on the book", "the book on the cup"
assert sorted(a.split()) == sorted(b.split())
for y, cap in [(8.6, a), (6.6, b)]:
    box(ax, 1.5, y, 9, 1.3, f"\"{cap}\"", BLUE, size=15, fill=False)
arrow(ax, 6, 6.5, 6, 5.0, color=NAVY); ax.text(6.3, 5.75, "sort the words", va="center", fontsize=13, color=NAVY)
for k, w in enumerate(sorted(a.split())):
    box(ax, 0.6 + k * 2.2, 3.4, 2.0, 1.3, w, GREY, size=14)
ax.text(6, 2.0, "same bag of words for both", ha="center", fontsize=15, color=PINK, weight="bold")
save(fig, "08_bag_of_words")
