"""Figures for lecture 2. The strings, corpus and models are those of tutorial 2; the spam counts are the lecture's example."""
import unicodedata
from collections import Counter

from figstyle import *

# 1. UTF-8 bytes per code point for the notebook's strings.
strings = [("English\nsentence", "The class starts today."), ("Hausa\nsentence", "Darasi ya fara yau."),
           ("Hausa word\nwith hooked k", "ƙasa"), ("Yoruba\ngreeting", "Ẹ káàárọ̀"),
           ("Amharic\ngreeting", "ሰላም")]
ratio = [len(t.encode("utf-8")) / len(unicodedata.normalize("NFC", t)) for _, t in strings]
fig, ax = new_fig()
ax.bar(range(len(strings)), ratio, color=[BLUE, BLUE, VIOLET, VIOLET, PINK])
for i, r in enumerate(ratio):
    ax.text(i, r + 0.05, f"{r:.2f}", ha="center", fontsize=14)
ax.set_xticks(range(len(strings)), [n for n, _ in strings], fontsize=11)
ax.set_ylabel("UTF-8 bytes per code point"); ax.set_ylim(0, 3.4)
ax.set_title("Bytes are not letters")
save(fig, "x3_bytes")

# 2. A BPE tokeniser learned on three English sentences, applied to held-out English, Hausa and Swahili.
train_docs = ["the class starts today", "the lab starts today", "the class ends soon"]
dev_docs = ["the lab ends soon"]


def pair_counts(words):
    counts = Counter()
    for symbols, n in words.items():
        for a, b in zip(symbols, symbols[1:]):
            counts[(a, b)] += n
    return counts


def apply_pair(symbols, pair):
    out, i = [], 0
    while i < len(symbols):
        if symbols[i:i + 2] == pair: out.append(symbols[i] + symbols[i + 1]); i += 2
        else: out.append(symbols[i]); i += 1
    return tuple(out)


words, merges = Counter(tuple(w) for d in train_docs for w in d.split()), []
while not all(len(s) == 1 for s in words):
    counts = pair_counts(words)
    best = min(counts, key=lambda p: (-counts[p], p))
    new = Counter()
    for s, n in words.items():
        new[apply_pair(s, best)] += n
    words = new; merges.append(best)


def tokens_per_letter(text, k):
    total = 0
    for word in text.split():
        s = tuple(word)
        for pair in merges[:k]: s = apply_pair(s, pair)
        total += len(s)
    return total / len(text.replace(" ", ""))


ks = range(len(merges) + 1)
fig, ax = new_fig(wide=True, height=4.4)
for name, text, colour in [("English, held out", dev_docs[0], BLUE), ("Hausa: darasi ya fara yau", "darasi ya fara yau", PINK),
                           ("Swahili: darasa linaanza leo", "darasa linaanza leo", VIOLET)]:
    ax.plot(ks, [tokens_per_letter(text, k) for k in ks], color=colour, marker="o", markersize=4, label=name)
ax.set_xlabel("merges learned on three English sentences"); ax.set_ylabel("tokens per letter"); ax.set_ylim(0, 1.05)
ax.legend(loc="lower left")
save(fig, "x3_bpe_cost")

# 3 and 4. The character bigram baseline of the notebook.
vocab = ["<unk>", "<bos>", "<eos>"] + sorted(set("".join(train_docs)))
ids = {c: i for i, c in enumerate(vocab)}
encode = lambda doc: [1] + [ids.get(c, 0) for c in doc] + [2]


def count(docs):
    c = np.zeros((len(vocab), len(vocab)))
    for doc in docs:
        s = encode(doc)
        for a, b in zip(s, s[1:]): c[a, b] += 1
    return c


def ppl(c, doc, alpha):
    p = (c + alpha) / (c.sum(1, keepdims=True) + alpha * len(vocab))
    s = encode(doc)
    return float(np.exp(-np.mean([np.log(p[a, b]) for a, b in zip(s, s[1:])])))


c = count(train_docs)
alphas = np.logspace(-3, 0.3, 40)
fig, ax = new_fig()
ax.plot(alphas, [ppl(c, dev_docs[0], a) for a in alphas], color=BLUE, label="every transition seen in training")
ax.plot(alphas, [ppl(c, "the test ends today", a) for a in alphas], color=PINK, label="two unseen transitions")
ax.set_xscale("log"); ax.set_xlabel(r"smoothing strength $\alpha$"); ax.set_ylabel("development perplexity")
ax.set_ylim(0, 14); ax.legend(loc="upper left"); ax.set_title(r"The best $\alpha$ depends on the data")
save(fig, "x3_smoothing")

s = encode(dev_docs[0]); alpha = 0.5
unigram = (c.sum(0) + alpha) / (c.sum() + alpha * len(vocab))
rungs = [("uniform", float(len(vocab)), GREY), ("unigram", float(np.exp(-np.mean(np.log(unigram[s[1:]])))), VIOLET),
         ("bigram", ppl(c, dev_docs[0], alpha), BLUE), ("bigram,\ndev leaked", ppl(count(train_docs + dev_docs), dev_docs[0], alpha), PINK)]
fig, ax = new_fig()
ax.bar(range(4), [r[1] for r in rungs], color=[r[2] for r in rungs])
for i, r in enumerate(rungs):
    ax.text(i, r[1] + 0.3, f"{r[1]:.2f}", ha="center", fontsize=14)
ax.set_xticks(range(4), [r[0] for r in rungs]); ax.set_ylabel("development perplexity")
ax.set_title("A ladder of baselines, and one leak")
save(fig, "x3_ladder")

rng = np.random.default_rng(42)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

# 5. The sigmoid and the cross-entropy it feeds.
z = np.linspace(-6, 6, 200)
fig, ax = new_fig()
ax.plot(z, sigmoid(z), color=BLUE, label=r"$\sigma(z)$, probability of positive")
ax.plot(z, -np.log(sigmoid(z)), color=PINK, label=r"loss when $y=1$: $-\log\sigma(z)$")
ax.axhline(0.5, color=GREY, lw=1, ls="--"); ax.axvline(0, color=GREY, lw=1, ls="--")
ax.set_xlabel(r"score $z = \mathbf{w}\cdot\mathbf{x} + b$"); ax.set_ylim(0, 4); ax.legend(loc="upper right")
ax.set_title("A score becomes a probability")
save(fig, "x3_sigmoid")

# 6. Accuracy hides the lazy model; F1 does not. 1,000 emails, 50 spam.
models = [("lazy: never says spam", 0.95, 0.0), ("smart: finds 40 of 50", 0.96, 0.667)]
fig, ax = new_fig()
x = np.arange(2)
ax.bar(x - 0.18, [m[1] for m in models], 0.36, color=GREY, label="accuracy")
ax.bar(x + 0.18, [m[2] for m in models], 0.36, color=BLUE, label="F1 on spam")
for i, m in enumerate(models):
    ax.text(i - 0.18, m[1] + 0.02, f"{m[1]:.2f}", ha="center", fontsize=14)
    ax.text(i + 0.18, m[2] + 0.02, f"{m[2]:.2f}", ha="center", fontsize=14)
ax.set_xticks(x, [m[0] for m in models], fontsize=13); ax.set_ylim(0, 1.3); ax.legend(loc="upper center", ncol=2)
ax.set_title("1,000 emails, 50 spam")
save(fig, "x3_imbalance")

# 7. Skip-gram vectors from the notebook's toy corpus, projected to two dimensions.
corpus = """the tutor teaches swahili on monday
the tutor teaches hausa on tuesday
the tutor teaches yoruba on wednesday
the tutor teaches amharic on thursday
students speak swahili at home
students speak hausa at home
students speak yoruba at home
students speak amharic at home
we drink tea after the lesson
we drink coffee after the lesson
we drink water after the lab
we drink tea after the lab
the lesson starts at nine
the lab starts at ten
the lecture starts at eleven
the lesson ends at noon
the lab ends at noon
students drink coffee before the lecture
the tutor speaks hausa and swahili
students read yoruba and amharic""".splitlines()
vocab = sorted({w for s in corpus for w in s.split()})
index = {w: i for i, w in enumerate(vocab)}
window, dim, k, lr, epochs = 2, 8, 3, 0.05, 200
pairs = [(index[s[i]], index[s[j]]) for s in (x.split() for x in corpus)
         for i in range(len(s)) for j in range(max(0, i - window), min(len(s), i + window + 1)) if i != j]
V_in, V_out = rng.normal(0, 0.1, (len(vocab), dim)), rng.normal(0, 0.1, (len(vocab), dim))
for _ in range(epochs):
    for c, o in pairs:
        neg = rng.integers(0, len(vocab), k)
        g_pos = sigmoid(V_in[c] @ V_out[o]) - 1
        g_neg = sigmoid(V_in[c] @ V_out[neg].T)
        grad_c = g_pos * V_out[o] + g_neg @ V_out[neg]
        V_out[o] -= lr * g_pos * V_in[c]; V_out[neg] -= lr * np.outer(g_neg, V_in[c]); V_in[c] -= lr * grad_c
centred = V_in - V_in.mean(axis=0)
_, _, vt = np.linalg.svd(centred, full_matrices=False)
xy = centred @ vt[:2].T
groups = {"language": ["swahili", "hausa", "yoruba", "amharic"], "drink": ["tea", "coffee", "water"],
          "session": ["lesson", "lab", "lecture"]}
colour = {w: c for g, c in zip(groups, [BLUE, PINK, VIOLET]) for w in groups[g]}
fig, ax = new_fig(height=5.2)
for w, (x, y) in zip(vocab, xy):
    ax.scatter(x, y, color=colour.get(w, GREY), s=60 if w in colour else 20, zorder=3)
    if w in colour:
        dx, dy = {"hausa": (6, -14), "swahili": (6, 6), "tea": (6, -14), "water": (-44, -4), "lesson": (-52, -6), "lab": (6, 6), "lecture": (6, -14)}.get(w, (6, 4))
        ax.annotate(w, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=13, color=colour[w])
ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("first principal direction"); ax.set_ylabel("second")
ax.set_title("Skip-gram vectors from 20 sentences")
save(fig, "x3_embeddings")

# 8. The training loss of the notebook's logistic regression (section 3, deterministic).
import csv
from pathlib import Path

def load(split):
    with open(Path(__file__).resolve().parents[2] / "data" / f"sentiment_{split}.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return [r["text"] for r in rows], [r["label"] for r in rows]
train_text, train_y = load("train")
vocab_lr = sorted({w for t in train_text for w in t.lower().split()})
X = np.array([[t.lower().split().count(w) for w in vocab_lr] for t in train_text], dtype=float)
y = np.array([1.0 if l == "positive" else 0.0 for l in train_y])
w, b, losses = np.zeros(X.shape[1]), 0.0, []
for step in range(200):
    p = sigmoid(X @ w + b)
    losses.append(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    w -= 0.5 * (X.T @ (p - y)) / len(y); b -= 0.5 * np.mean(p - y)
fig, ax = new_fig()
ax.plot(range(1, 201), losses, color=BLUE)
for s in (1, 10, 50, 200):
    ax.annotate(f"{losses[s-1]:.3f}", (s, losses[s-1]), xytext=(8, 6), textcoords="offset points", fontsize=13)
ax.axhline(np.log(2), color=GREY, lw=1, ls="--"); ax.text(120, np.log(2) + 0.03, "ln 2: a coin toss", color=GREY, fontsize=13)
ax.set_xlabel("gradient step"); ax.set_ylabel("training loss (nats)"); ax.set_ylim(0, 0.8)
ax.set_title("Eight rows, learning rate 0.5")
save(fig, "x3_loss")

# 9. Cosine similarity of count vectors over two context words (the lecture's illustrative counts).
vecs = {"car": (9, 1), "automobile": (5, 0), "apricot": (0, 6), "pineapple": (1, 7)}
cos = lambda a, b: np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
COS = {(p, q): cos(vecs[p], vecs[q]) for p in vecs for q in vecs}
fig, ax = new_fig()
for (name, v), c in zip(vecs.items(), [BLUE, BLUE, PINK, PINK]):
    ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=c, lw=2.5))
    ax.text(v[0] + 0.2, v[1] + 0.2, name, color=c, fontsize=14)
ax.set_xlim(0, 11); ax.set_ylim(0, 9); ax.set_xlabel("count next to \"fast\""); ax.set_ylabel("count next to \"pinch\"")
ax.set_title(f"cos(car, automobile) = {COS[('car','automobile')]:.2f}, cos(car, pineapple) = {COS[('car','pineapple')]:.2f}")
save(fig, "x3_cosine")
