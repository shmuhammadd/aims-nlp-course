"""Figures for lecture 4. The decoder is the one in tutorial 4 (seed 42, same draw order), so slide numbers match the notebook."""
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

# 1. The causal attention weights of the notebook's block.
fig, ax = new_fig()
ax.imshow(a, cmap="Blues", vmin=0, vmax=1)
for i in range(T):
    for j in range(T):
        ax.text(j, i, f"{a[i, j]:.2f}" if j <= i else "0", ha="center", va="center", fontsize=12,
                color="white" if a[i, j] > 0.5 else ("#000000" if j <= i else GREY))
ax.set_xlabel("key position (attended to)"); ax.set_ylabel("query position")
ax.set_xticks(range(T)); ax.set_yticks(range(T)); ax.spines[:].set_visible(False)
ax.set_title("Each row sees its prefix only")
save(fig, "x2_attention")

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
save(fig, "x2_leak")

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
save(fig, "x2_scaling")

# 4. RoPE: the score of a fixed query and key as a function of their distance, for three query positions.
def rope(x, position, base=10000.0):
    half = len(x) // 2
    theta = position * base ** (-np.arange(half) / half)
    out = np.empty_like(x)
    out[0::2] = x[0::2] * np.cos(theta) - x[1::2] * np.sin(theta)
    out[1::2] = x[0::2] * np.sin(theta) + x[1::2] * np.cos(theta)
    return out


r = np.random.default_rng(42)
qv, kv = r.normal(size=64), r.normal(size=64)
fig, ax = new_fig()
offsets = np.arange(0, 33)
for m, colour, style, width in [(40, BLUE, "-", 5), (100, PINK, "--", 3), (400, "#000000", ":", 2)]:
    ax.plot(offsets, [rope(qv, m) @ rope(kv, m - o) for o in offsets], color=colour, linestyle=style, linewidth=width, label=f"query at position {m}")
ax.set_xlabel("distance between query and key"); ax.set_ylabel("score"); ax.legend()
ax.set_title("With RoPE the three curves coincide")
save(fig, "x2_rope")

# 5. Backpropagation through time: norm of the product of Jacobians of a 3-d tanh RNN (notebook section 1 uses scale 0.5).
r = np.random.default_rng(7)
d3 = 3
W0, U0 = r.normal(0, 1, (d3, d3)), r.normal(0, 0.5, (d3, d3))
xs = r.normal(size=(20, d3))
fig, ax = new_fig()
for scale, colour, style in [(0.5, BLUE, "-"), (1.0, VIOLET, "--"), (1.8, PINK, ":")]:
    W = scale * W0 / np.linalg.norm(W0, 2)                 # ||W|| = scale
    h, P, norms = np.zeros(d3), np.eye(d3), []
    for t_, x in enumerate(xs):
        h = np.tanh(W @ h + U0 @ x)
        if t_:
            P = (np.diag(1 - h ** 2) @ W) @ P; norms.append(np.linalg.norm(P, 2))
    ax.plot(range(2, 21), norms, color=colour, linestyle=style, marker="o", markersize=4, label=f"‖W‖ = {scale}")
ax.set_yscale("log"); ax.set_xlabel("steps between token 1 and token T"); ax.set_ylabel(r"$\|\partial h_T / \partial h_1\|$")
ax.legend(); ax.set_title("The gradient shrinks or blows up with T")
save(fig, "x2_rnn_gradient")

# 6. The notebook's RNN (seed 7, same draw order as tutorial section 1) continued to 40 tokens: gradient from token 1.
r = np.random.default_rng(7)
W_nb, U_nb = r.normal(0, 0.5, (3, 3)), r.normal(0, 0.5, (3, 3))
xs40 = np.vstack([r.normal(size=(6, 3)), r.normal(size=(34, 3))])   # the notebook's six tokens, then 34 more
h, P, norms = np.zeros(3), np.eye(3), []
for t_, x in enumerate(xs40, start=1):
    h = np.tanh(W_nb @ h + U_nb @ x)
    if t_ > 1:
        P = (np.diag(1 - h ** 2) @ W_nb) @ P; norms.append(np.linalg.norm(P, 2))
fig, ax = new_fig()
ax.plot(range(2, 41), norms, color=BLUE, marker="o", markersize=3)
ax.axhline(1e-5, color=GREY, linestyle=":", linewidth=1.5); ax.text(2, 1.6e-5, "1e-5", color=GREY, fontsize=13)
ax.set_yscale("log"); ax.set_xlabel("token T"); ax.set_ylabel(r"$\|\partial h_T / \partial h_1\|$")
ax.set_title("Token 1 cannot reach token 40")
save(fig, "x2_rnn_40")

# 7. Illustrative alignment weights between a Swahili source and its English target (typed in, not learned).
src, tgt = ["Darasa", "linaanza", "leo"], ["The", "class", "starts", "today"]
A_ill = np.array([[0.70, 0.20, 0.10], [0.85, 0.10, 0.05], [0.15, 0.80, 0.05], [0.05, 0.05, 0.90]])
fig, ax = new_fig()
ax.imshow(A_ill, cmap="Blues", vmin=0, vmax=1)
for i in range(len(tgt)):
    for j in range(len(src)):
        ax.text(j, i, f"{A_ill[i, j]:.2f}", ha="center", va="center", fontsize=13, color="white" if A_ill[i, j] > 0.5 else "#000000")
ax.set_xticks(range(len(src)), src); ax.set_yticks(range(len(tgt)), tgt); ax.spines[:].set_visible(False)
ax.set_xlabel("source word (Swahili)"); ax.set_ylabel("target word being written")
ax.set_title("Illustrative attention weights, not learned")
save(fig, "x2_alignment")

# 8. Parameter share of one GPT-2 small block.
parts = {"attention": 2_362_368, "MLP": 4_722_432, "norms": 3_072}
fig, ax = new_fig()
bars = ax.bar(list(parts), [v / 1e6 for v in parts.values()], color=[BLUE, VIOLET, GREY])
for b, v in zip(bars, parts.values()):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{v:,}", ha="center", fontsize=13)
ax.set_ylabel("parameters (millions)"); ax.set_ylim(0, 5.4); ax.set_title("One block: 7,087,872 parameters")
save(fig, "x2_params")
