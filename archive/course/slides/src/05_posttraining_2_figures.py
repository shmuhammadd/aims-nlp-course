"""Figures for lecture 05. The LoRA toy uses the same data and seed as tutorial 05, so slide numbers match the notebook."""
from figstyle import *

rng = np.random.default_rng(42)
n, din, dout, r = 128, 12, 8, 2
X = rng.normal(size=(n, din)); Xtest = rng.normal(size=(64, din))
Wbase = rng.normal(0, .2, (din, dout))
true_delta = rng.normal(0, .2, (din, r)) @ rng.normal(0, .2, (r, dout))
Y = X @ (Wbase + true_delta); Ytest = Xtest @ (Wbase + true_delta)
A0 = rng.normal(0, .1, (din, r))


def train(A):
    A, B, curve = A.copy(), np.zeros((A.shape[1], dout)), []
    for step in range(401):
        err = X @ (Wbase + A @ B) - Y
        G = 2 * X.T @ err / err.size
        dA, dB = G @ B.T, A.T @ G
        A -= .5 * dA; B -= .5 * dB
        curve.append(np.mean((Xtest @ (Wbase + A @ B) - Ytest) ** 2))
    return curve


# 1. Held-out error of the adapter: rank 2 matches the rank-2 target, rank 1 cannot.
fig, ax = new_fig()
ax.semilogy(train(A0), color=BLUE, label="rank 2 (40 numbers)")
ax.semilogy(train(A0[:, :1]), color=PINK, label="rank 1 (20 numbers)")
ax.axhline(np.mean((Xtest @ Wbase - Ytest) ** 2), color=GREY, linestyle=":", label="frozen base")
ax.set_xlabel("gradient step"); ax.set_ylabel("held-out MSE"); ax.legend()
ax.set_title("The target change has rank 2")
save(fig, "05_lora_fit")

# 2. Adapter size as a share of one 4096 x 4096 matrix: r(d+d)/d^2.
fig, ax = new_fig()
ranks = np.array([1, 2, 4, 8, 16, 32, 64])
ax.plot(ranks, 100 * ranks * 2 * 4096 / 4096 ** 2, "o-", color=BLUE)
ax.annotate("rank 8: 0.39%", xy=(8, 0.39), xytext=(14, 0.25), color=NAVY, fontsize=14,
            arrowprops=dict(arrowstyle="-", color=NAVY))
ax.set_xscale("log", base=2); ax.set_xticks(ranks); ax.set_xticklabels(ranks)
ax.set_xlabel("rank r"); ax.set_ylabel("trainable share of the matrix (%)")
ax.set_title(r"$r(d_{in}+d_{out})\,/\,d_{in}d_{out}$,  $d=4096$")
save(fig, "05_param_share")

# 3. Tutorial section 4: a 64 x 32 matrix whose output channel 0 is 30 times larger; weight error per tensor and per channel.
W = np.random.default_rng(42).normal(size=(64, 32)); W[:, 0] *= 30   # the notebook draws W from a fresh seed-42 generator


def quantize(W, bits, per_channel=True):
    qmax = 2 ** (bits - 1) - 1
    maxabs = np.max(np.abs(W), axis=0, keepdims=True) if per_channel else np.max(np.abs(W))
    scale = np.where(maxabs == 0, 1, maxabs / qmax)
    return np.clip(np.rint(W / scale), -qmax, qmax) * scale


fig, ax = new_fig()
for i, (pc, colour, name) in enumerate([(False, PINK, "one scale for the matrix"), (True, BLUE, "one scale per channel")]):
    mse = [np.mean((W - quantize(W, b, pc)) ** 2) for b in (4, 8)]
    bars = ax.bar(np.arange(2) + (i - 0.5) * 0.38, mse, 0.38, color=colour, label=name)
    for b, m in zip(bars, mse):
        ax.text(b.get_x() + b.get_width() / 2, m * 1.25, f"{m:.2g}", ha="center", fontsize=14)
ax.set_yscale("log"); ax.set_ylim(1e-4, 30); ax.set_xticks([0, 1], ["4 bits", "8 bits"]); ax.set_ylabel("weight mean squared error")
ax.legend(loc="upper right"); ax.set_title("One large channel ruins a shared scale")
save(fig, "05_quant")

# 4. KV cache of Llama-3.1-8B (32 layers, head dimension 128, 16-bit) against context length. Tutorial section 3.
T = 2 ** np.arange(10, 18)
fig, ax = new_fig()
for heads, colour, name in [(32, GREY, "32 KV heads (no sharing)"), (8, BLUE, "8 KV heads (as built)")]:
    ax.plot(T, 2 * T * 32 * heads * 128 * 2 / 2 ** 30, "o-", color=colour, label=name)
ax.plot(4096, 0.5, "o", color=PINK, markersize=11); ax.text(5200, 0.3, "4,096 tokens: 0.5 GiB", color=PINK, fontsize=14)
ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
ax.set_xticks([1024, 4096, 16384, 131072], ["1k", "4k", "16k", "128k"]); ax.set_yticks([0.125, 0.5, 2, 16, 64], ["0.125", "0.5", "2", "16", "64"])
ax.set_xlabel("tokens in context"); ax.set_ylabel("KV cache (GiB), batch 1"); ax.legend(loc="upper left")
ax.set_title("The cache grows with the context")
save(fig, "05_kv")


# Diagrams and plots added for the slides of Parts 1 to 3. Numbers come from the slides; the arithmetic is below.
from matplotlib.patches import Rectangle


def legend_boxes(ax, x, y, items, size=14):
    """A row of small coloured squares with labels, as a legend for a diagram."""
    for colour, label in items:
        ax.add_patch(Rectangle((x, y), 0.5, 0.5, fc=colour, ec=colour))
        ax.text(x + 0.7, y + 0.25, label, va="center", fontsize=size)
        x += 0.9 + 0.2 * len(label)


# 5. Three ways to use a pretrained encoder: which parts train.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for cx, name, head, layers in [(2, "feature-\nbased", "classifier", GREY), (6, "output\nlayer", "head", GREY), (10, "all\nlayers", "head", BLUE)]:
    for k in range(4):
        box(ax, cx - 1.6, 1.9 + k * 1.15, 3.2, 0.9, f"layer {k + 1}", layers, size=13)
    gap = 0.6 if head == "classifier" else 0
    box(ax, cx - 1.6, 6.6 + gap, 3.2, 0.9, head, BLUE, size=13)
    if gap:
        arrow(ax, cx, 6.5, cx, 7.15, color=NAVY)
    ax.text(cx, 1.4, name, ha="center", va="top", fontsize=14)
legend_boxes(ax, 1.2, 9.0, [(GREY, "frozen"), (BLUE, "trained")])
save(fig, "05_strategies")

# 6. Storage: ten tasks as ten full copies, or one base and ten small files.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
ax.text(3, 9.2, "full fine-tuning", ha="center", fontsize=15, weight="bold")
ax.text(9, 9.2, "small task files", ha="center", fontsize=15, weight="bold")
for k in range(3):
    box(ax, 0.5 + k * 0.35, 5.6 - k * 1.6, 4.2, 2.2, f"model, task {k + 1}", BLUE, size=13)
ax.text(3, 0.5, "10 tasks: 10 copies", ha="center", fontsize=14)
box(ax, 6.6, 3.0, 4.8, 3.6, "one base\n(shared)", GREY, size=14)
for k in range(3):
    box(ax, 6.6 + k * 1.7, 7.0, 1.4, 1.1, f"task {k + 1}", BLUE, size=13)
ax.text(9, 0.5, "10 tasks: 1 base + 10 files", ha="center", fontsize=14)
save(fig, "05_storage")

# 7. Share of weights each method trains, as stated on these slides (different models, so compare orders of magnitude).
fig, ax = new_fig()
rows = [("full fine-tuning", 100, GREY), ("adapters, BERT-large", 3.6, BLUE), ("LoRA r=16, 7B", 0.42, PINK),
        ("PaFI, FISH mask", 0.15, VIOLET), ("prompt tuning", 0.1, NAVY)]
for i, (name, share, colour) in enumerate(rows):
    ax.barh(i, share, color=colour, hatch="//" if name == "prompt tuning" else None, edgecolor="white")
    ax.text(share * 1.3, i, ("< " if name == "prompt tuning" else "") + f"{share:g}%", va="center", fontsize=14)
ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
ax.set_xscale("log"); ax.set_xlim(0.05, 1000); ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
ax.set_xlabel("share of the weights that train (%)")
save(fig, "05_peft_share")

# 8. The PEFT taxonomy as a tree.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
box(ax, 4.5, 8.6, 3, 1.0, "PEFT", NAVY, size=15)
families = [(2, "additive", BLUE, ["adapters", "prefix", "prompt"]),
            (6, "selective", VIOLET, ["BitFit", "FISH mask", "PaFI", "ID3"]),
            (10, "re-param.", PINK, ["LoRA", "AdaLoRA", "DoRA", "QLoRA"])]
for cx, name, colour, leaves in families:
    ax.plot([6, cx], [8.6, 7.5], color=GREY, lw=2)
    box(ax, cx - 1.8, 6.5, 3.6, 1.0, name, colour, size=14)
    for k, leaf in enumerate(leaves):
        box(ax, cx - 1.6, 5.0 - k * 1.25, 3.2, 0.95, leaf, colour, size=13, fill=False, weight="normal")
    ax.plot([cx, cx], [6.5, 5.95], color=colour, lw=2)
save(fig, "05_peft_tree")

# 9. An adapter inside a Transformer block: down, non-linearity, up, and a residual.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
box(ax, 2, 0.3, 6, 1.0, "attention or feed-forward", GREY, size=13)
box(ax, 2, 2.0, 6, 1.0, "down: d → r", BLUE, size=13)
box(ax, 3.5, 3.7, 3, 1.0, "non-linearity", VIOLET, size=13)
box(ax, 2, 5.4, 6, 1.0, "up: r → d", BLUE, size=13)
ax.add_patch(plt.Circle((5, 7.5), 0.45, fc="white", ec=NAVY, lw=2)); ax.text(5, 7.5, "+", ha="center", va="center", fontsize=18, color=NAVY)
box(ax, 2, 8.7, 6, 0.9, "add & norm", GREY, size=13)
for y0, y1 in [(1.3, 2.0), (3.0, 3.7), (4.7, 5.4), (6.4, 7.05), (7.95, 8.7)]:
    arrow(ax, 5, y0, 5, y1, color=NAVY)
ax.plot([5, 9.2, 9.2], [1.65, 1.65, 7.5], color=NAVY, lw=2)
arrow(ax, 9.2, 7.5, 5.45, 7.5, color=NAVY)
ax.text(9.4, 4.6, "residual", rotation=90, va="center", fontsize=14, color=NAVY)
ax.text(9.9, 2.5, "trained:\ndown, up", fontsize=13, color=BLUE, va="center")
save(fig, "05_adapter")

# 10. Prompt tuning puts learned vectors at the input; prefix tuning puts them in every layer's keys and values.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for x0, name in [(0.2, "prompt tuning"), (6.2, "prefix tuning")]:
    ax.text(x0 + 2.8, 9.3, name, ha="center", fontsize=15, weight="bold")
    for k in range(3):
        y = 3.4 + k * 1.8
        if name == "prefix tuning":
            box(ax, x0, y, 1.5, 1.1, "K, V", BLUE, size=13)
            box(ax, x0 + 1.7, y, 3.9, 1.1, f"layer {k + 1}", GREY, size=13)
        else:
            box(ax, x0, y, 5.6, 1.1, f"layer {k + 1}", GREY, size=13)
    tokens = ["p", "p", "x", "x", "x"] if name == "prompt tuning" else ["x", "x", "x"]
    start = x0 + (0 if name == "prompt tuning" else 1.7)
    for j, t in enumerate(tokens):
        box(ax, start + j * 1.15, 1.6, 0.95, 0.95, t, BLUE if t == "p" else GREY, size=14)
    ax.text(x0 + 2.8, 0.7, "input only" if name == "prompt tuning" else "every layer", ha="center", fontsize=14)
save(fig, "05_prefix_prompt")

# 11. BitFit: in y = xW + b only b trains. Count for one 768 x 768 layer: 768 / (768 * 768) = 0.13%.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for i in range(8):
    for j in range(8):
        ax.add_patch(Rectangle((1 + j * 0.6, 3 + i * 0.6), 0.6, 0.6, fc=GREY, ec="white"))
    ax.add_patch(Rectangle((8, 3 + i * 0.6), 0.6, 0.6, fc=BLUE, ec="white"))
ax.text(6.9, 5.4, "+", ha="center", va="center", fontsize=26)
ax.text(3.4, 8.1, "W, frozen", ha="center", fontsize=15, color=GREY, weight="bold")
ax.text(8.3, 8.1, "b, trained", ha="center", fontsize=15, color=BLUE, weight="bold")
ax.text(6, 1.6, f"768 × 768 layer: 768 biases\nagainst {768 * 768:,} weights ({100 * 768 / 768 ** 2:.2f}%)",
        ha="center", va="center", fontsize=14)
save(fig, "05_bitfit")

# 12. LoRA shapes to scale for d = 8, r = 2: W' = W + s A B with A (d x r) and B (r x d), the course's row-vector convention.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
c = 0.5
for i in range(8):
    for j in range(8):
        ax.add_patch(Rectangle((0.3 + j * c, 3 + i * c), c, c, fc=GREY, ec="white"))
    for j in range(2):
        ax.add_patch(Rectangle((5.4 + j * c, 3 + i * c), c, c, fc=BLUE, ec="white"))
for i in range(2):
    for j in range(8):
        ax.add_patch(Rectangle((7.4 + j * c, 6 + i * c), c, c, fc=VIOLET, ec="white"))
ax.text(4.85, 5, "+", ha="center", va="center", fontsize=24); ax.text(6.95, 6.5, "×", ha="center", va="center", fontsize=22)
ax.text(2.3, 2.5, "W  8 × 8\nfrozen: 64", ha="center", va="top", fontsize=14)
ax.text(5.9, 2.5, "A  8 × 2\n16", ha="center", va="top", fontsize=14, color=BLUE)
ax.text(9.4, 5.6, "B  2 × 8\n16, zero at start", ha="center", va="top", fontsize=14, color=VIOLET)
ax.text(6, 0.4, "32 trained numbers against 64", ha="center", fontsize=14, weight="bold")
save(fig, "05_lora_shapes")

# 13. Where LoRA goes in one block: the seven linear matrices of a Llama block; Hu et al. adapted Q and V.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
ax.text(3, 9.2, "attention", ha="center", fontsize=15, weight="bold")
ax.text(9, 9.2, "feed-forward", ha="center", fontsize=15, weight="bold")
for k, name in enumerate(["W_Q", "W_K", "W_V", "W_O"]):
    hu = name in ("W_Q", "W_V")
    box(ax, 1, 7.2 - k * 1.5, 4, 1.1, f"${name.replace('_', '_{')}}}$", BLUE if hu else VIOLET, size=16)
for k, name in enumerate(["gate", "up", "down"]):
    box(ax, 7, 7.2 - k * 1.5, 4, 1.1, name, VIOLET, size=15)
legend_boxes(ax, 1.0, 1.4, [(BLUE, "Hu et al.: Q and V")])
legend_boxes(ax, 1.0, 0.4, [(VIOLET, "common now: all seven")])
save(fig, "05_targets")

# 14. Merged or apart: the same output, one matrix or a base plus a side path.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
ax.text(0.2, 9.3, "apart", fontsize=15, weight="bold")
box(ax, 0.2, 6.3, 1.4, 1.1, "x", GREY, size=15)
box(ax, 3.2, 7.2, 3.0, 1.1, "W (shared)", GREY, size=13)
box(ax, 3.2, 5.4, 1.3, 1.1, "A", BLUE, size=15); box(ax, 4.9, 5.4, 1.3, 1.1, "B", BLUE, size=15)
ax.add_patch(plt.Circle((8.0, 6.85), 0.45, fc="white", ec=NAVY, lw=2)); ax.text(8.0, 6.85, "+", ha="center", va="center", fontsize=18, color=NAVY)
box(ax, 9.8, 6.3, 1.4, 1.1, "y", GREY, size=15)
arrow(ax, 1.6, 7.0, 3.2, 7.7, color=NAVY); arrow(ax, 1.6, 6.7, 3.2, 6.0, color=NAVY)
arrow(ax, 6.2, 7.7, 7.6, 7.05, color=NAVY); arrow(ax, 6.2, 6.0, 7.6, 6.65, color=NAVY); arrow(ax, 8.45, 6.85, 9.8, 6.85, color=NAVY)
ax.text(0.2, 4.0, "merged", fontsize=15, weight="bold")
box(ax, 0.2, 1.6, 1.4, 1.1, "x", GREY, size=15)
box(ax, 3.2, 1.6, 4.4, 1.1, "W + sAB", NAVY, size=15)
box(ax, 9.8, 1.6, 1.4, 1.1, "y", GREY, size=15)
arrow(ax, 1.6, 2.15, 3.2, 2.15, color=NAVY); arrow(ax, 7.6, 2.15, 9.8, 2.15, color=NAVY)
ax.text(6, 0.4, "same y, one matrix per layer", ha="center", fontsize=14)
save(fig, "05_merge")

# 15. Weight memory N b / 8 against model size, with the T4's 15 GB. Model sizes from the "what fits" slide.
fig, ax = new_fig()
N = np.linspace(0, 13, 50)
for bits, colour in [(16, PINK), (8, VIOLET), (4, BLUE)]:
    ax.plot(N, N * bits / 8, color=colour)
    ax.text(13.2, 13 * bits / 8, f"{bits}-bit", color=colour, fontsize=14, va="center")
ax.axhline(15, color=GREY, linestyle="--"); ax.text(0.3, 15.6, "T4: 15 GB", color=GREY, fontsize=14)
for n, name in [(1, "1B"), (4, "4B"), (8.03, "8B"), (12, "12B")]:
    ax.axvline(n, color=GREY, lw=0.8, linestyle=":")
ax.set_xticks([1, 4, 8.03, 12], ["1B", "4B", "8B", "12B"]); ax.set_xlim(0, 15.5); ax.set_ylim(0, 27)
ax.set_xlabel("weights (billions)"); ax.set_ylabel("weight memory (GB)")
save(fig, "05_bits")

# 16. QLoRA's parts: a 4-bit frozen base, 16-bit adapters, compute in 16 bits, optimiser state paged to CPU memory.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
box(ax, 0.3, 6.4, 6.2, 1.6, "base, 4-bit NF4\nfrozen", GREY, size=14)
box(ax, 7.4, 6.4, 4.3, 1.6, "LoRA A, B\n16-bit, trained", BLUE, size=14)
box(ax, 0.3, 3.4, 11.4, 1.3, "compute in 16 bits", NAVY, size=14)
arrow(ax, 3.4, 6.4, 3.4, 4.7, color=NAVY, text="", size=13)
ax.text(3.6, 5.5, "dequantise per block", fontsize=13, color=NAVY, va="center")
arrow(ax, 9.55, 6.4, 9.55, 4.7, color=NAVY)
box(ax, 7.4, 0.5, 4.3, 1.6, "optimiser state\npaged to CPU", VIOLET, size=14)
arrow(ax, 9.55, 3.4, 9.55, 2.1, color=PINK); arrow(ax, 8.6, 4.7, 8.6, 6.4, color=PINK)
ax.text(0.3, 1.3, "gradients reach\nonly A and B", fontsize=14, color=PINK, va="center")
save(fig, "05_qlora")

# 17. A 7B model three ways, bytes from the slides: full = 2 + 2 + 8 + 4 bytes per weight; adapters 32 x 7 x 16 x 8192 numbers.
adapter = 32 * 7 * 16 * 8192          # 29,360,128 numbers, rank 16 on seven 4096-wide matrices in 32 blocks
parts = {  # GB: weights, gradients, optimiser (Adam moments and master copy)
    "full\nfine-tuning": (14, 14, 56 + 28),
    "LoRA\n16-bit base": (14 + adapter * 2 / 1e9, adapter * 2 / 1e9, adapter * 12 / 1e9),
    "QLoRA\n4-bit base": (3.5 + adapter * 2 / 1e9, adapter * 2 / 1e9, adapter * 12 / 1e9)}
fig, ax = new_fig()
bottom = np.zeros(3)
for k, (name, colour) in enumerate([("weights", GREY), ("gradients", PINK), ("optimiser", VIOLET)]):
    vals = np.array([v[k] for v in parts.values()])
    ax.bar(range(3), vals, 0.6, bottom=bottom, color=colour, label=name); bottom += vals
for i, total in enumerate(bottom):
    ax.text(i, total + (4 if i == 1 else 1.5), f"{total:.1f} GB", ha="center", va="bottom", fontsize=14)
ax.axhline(15, color=NAVY, linestyle="--"); ax.text(2, 17, "T4: 15 GB", color=NAVY, fontsize=14, ha="center", va="bottom")
ax.set_xticks(range(3), list(parts)); ax.set_ylim(0, 140); ax.set_ylabel("GB for a 7B model, before activations"); ax.legend(loc="upper right")
assert abs(bottom[0] - 112) < 1e-9 and abs(bottom[1] - 14.47) < 0.01 and abs(bottom[2] - 3.97) < 0.01
save(fig, "05_memory")

# 18. The KV cache grows by one key and one value per token. Per token, Llama-3.1-8B in 16 bits:
# 2 * 32 layers * 8 heads * 128 dims * 2 bytes = 131,072 bytes = 128 KiB.
per_token = 2 * 32 * 8 * 128 * 2
assert per_token == 128 * 2 ** 10 and per_token * 4096 == 2 ** 29
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
ax.text(3.3, 9.2, "keys", ha="center", fontsize=15, color=BLUE, weight="bold")
ax.text(8.8, 9.2, "values", ha="center", fontsize=15, color=VIOLET, weight="bold")
for t in range(1, 6):
    y = 8.3 - t * 1.05
    ax.text(0.9, y + 0.4, f"token {t}", ha="right", va="center", fontsize=13)
    for j in range(t):
        ax.add_patch(Rectangle((1.2 + j * 0.85, y), 0.8, 0.8, fc=BLUE, ec="white"))
        ax.add_patch(Rectangle((6.7 + j * 0.85, y), 0.8, 0.8, fc=VIOLET, ec="white"))
ax.text(6, 1.1, f"each token adds {per_token // 1024} KiB\n4,096 tokens: 0.5 GiB", ha="center", va="center", fontsize=14)
save(fig, "05_kv_tokens")
