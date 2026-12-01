"""Figures for lecture 04. Same toy and seed as tutorial 04, so slide numbers match the notebook."""
import itertools

from figstyle import *

# 1. Demonstration order in the toy in-context classifier (notebook sections 1 and 2).
rng = np.random.default_rng(42)
k, d_feat = 4, 6
mu = np.zeros(d_feat); mu[0] = 1.0


def draw(m):
    y = rng.choice([-1, 1], size=m)
    return y[:, None] * mu + rng.normal(0, 1.0, (m, d_feat)), y


demo_y = np.array([1, 1, -1, -1])
demo_x = demo_y[:, None] * mu + rng.normal(0, 1.0, (k, d_feat))
dev_x, dev_y = draw(40); test_x, test_y = draw(2000)


def icl_predict(queries, order, gamma):
    xs, ys = demo_x[list(order)], demo_y[list(order)]
    w = gamma ** np.arange(k - 1, -1, -1)
    sim = np.exp(-((queries[:, None, :] - xs[None]) ** 2).sum(-1) / (2 * d_feat))
    return np.where((sim * w * ys).sum(1) >= 0, 1, -1)


orders = list(itertools.permutations(range(k)))
fig, ax = new_fig(wide=True, height=4.6)
for gamma, colour, name in [(1.0, BLUE, r"$\gamma=1$: every position counts the same"),
                            (0.5, PINK, r"$\gamma=0.5$: later demonstrations count more")]:
    acc = np.sort([(icl_predict(test_x, o, gamma) == test_y).mean() for o in orders])
    ax.plot(range(1, 25), acc, "o-", color=colour, label=name)
ax.axhline(0.5, color=GREY, linestyle=":"); ax.text(24.2, 0.505, "chance", color=GREY, fontsize=14, ha="right")
ax.set_xlabel("the 24 orderings of the same four demonstrations, sorted by accuracy")
ax.set_ylabel("test accuracy"); ax.set_ylim(0.4, 0.9)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
save(fig, "04_order")

# 2. Which positions carry loss in response-only fine-tuning (schematic, no data).
tokens = ["<user>", "Translate", "to", "Hausa:", "good", "morning", "<assistant>", "Ina", "kwana", "<eos>", "<pad>", "<pad>"]
supervised = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0]
fig, ax = new_fig(wide=True, height=2.9)
for i, (tok, s) in enumerate(zip(tokens, supervised)):
    for row, text, fill in [(1, tok, SMOKE), (0, tok if s else "−100", BLUE if s else "#D9D9D9")]:
        ax.add_patch(plt.Rectangle((i, row), 0.94, 0.8, facecolor=fill, edgecolor=GREY))
        ax.text(i + 0.47, row + 0.4, text, ha="center", va="center", fontsize=11.5,
                color="white" if (row == 0 and s) else "black")
ax.text(-0.15, 1.4, "input", ha="right", va="center"); ax.text(-0.15, 0.4, "label", ha="right", va="center")
ax.set_xlim(-1.3, len(tokens)); ax.set_ylim(-0.1, 1.9); ax.axis("off")
save(fig, "04_label_mask")


def card(ax, x, y, w, h, lines, color=GREY, size=14, mono=False, text_color="black"):
    """A box outlined in `color` with left-aligned lines of text, for prompts and model outputs."""
    box(ax, x, y, w, h, color=color, fill=False)
    ax.text(x + 0.15, y + h / 2, "\n".join(lines), ha="left", va="center", fontsize=size, color=text_color,
            family="Courier New" if mono else "Arial", linespacing=1.35)


# 3. The objective gap (slide: the training objective is not the user's objective).
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 6), ylim=(0, 5))
box(ax, 0.3, 3.7, 5.4, 1.0, "Pretraining rewards:\nthe next token of web text", GREY, size=15)
box(ax, 0.3, 0.3, 5.4, 1.0, "The user wants:\nan answer to my request", BLUE, size=15)
for x, text, colour in [(1.6, "prompt\nno weights change\n(Part 2)", VIOLET), (4.4, "train on pairs\nweights change\n(Part 3)", NAVY)]:
    arrow(ax, x, 3.6, x, 1.4, color=colour, lw=3)
    ax.text(x + 0.12, 2.5, text, ha="left", va="center", fontsize=14, color=colour)
save(fig, "04_objective_gap")

# 4. Same prompt, two models (schematic, not logged output).
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 6), ylim=(0, 5))
card(ax, 0.1, 4.1, 5.8, 0.75, ["What is the capital of Nigeria?"], NAVY, size=15)
for x, name, colour in [(0.1, "base model", GREY), (3.1, "instruct model", BLUE)]:
    arrow(ax, x + 1.4, 4.05, x + 1.4, 3.6)
    box(ax, x, 2.85, 2.8, 0.7, name, colour, size=15)
    arrow(ax, x + 1.4, 2.8, x + 1.4, 2.4)
card(ax, 0.1, 0.1, 2.8, 2.25, ["What is the capital", "of Ghana?", "What is the capital", "of Kenya?",
                               "What is the largest", "city in Africa?"], GREY, size=13)
card(ax, 3.1, 1.6, 2.8, 0.75, ["Abuja"], BLUE, size=15, text_color=BLUE)
save(fig, "04_base_vs_assistant")

# 5. Emergence as Wei et al. define it: a jump above the line from small models (illustrative curve, no data).
size = np.logspace(8, 12, 200)
fig, ax = new_fig(height=4.8)
trend = 0.1 + 0.03 * (np.log10(size) - 8)
acc = trend + 0.65 / (1 + np.exp(-4.5 * (np.log10(size) - 10.8)))
ax.semilogx(size, acc, color=BLUE, label="observed")
ax.semilogx(size[size > 3e9], trend[size > 3e9], "--", color=PINK, label="extrapolated from small models")
ax.axhline(0.1, color=GREY, linestyle=":"); ax.text(1.2e8, 0.03, "chance", color=GREY, fontsize=14)
ax.set_xlabel("model size (weights)"); ax.set_ylabel("task accuracy"); ax.set_ylim(0, 1)
ax.text(0.98, 0.02, "illustrative", transform=ax.transAxes, ha="right", fontsize=13, color=GREY, style="italic")
ax.legend(loc="upper left")
save(fig, "04_emergence")

# 6. Few-shot gain grows with size: the shape Brown et al. report (illustrative curves, not their numbers).
ks = np.array([0, 1, 2, 4, 8, 16, 32])
fig, ax = new_fig(height=4.8)
for gain, base, colour, name in [(0.02, 0.30, GREY, "small model"), (0.08, 0.38, VIOLET, "medium"), (0.20, 0.45, BLUE, "large")]:
    ax.plot(range(len(ks)), base + gain * np.log2(ks + 1) / np.log2(33) * 2, "o-", color=colour, label=name)
ax.set_xticks(range(len(ks)), ks); ax.set_xlabel("examples in the prompt (k)"); ax.set_ylabel("accuracy")
ax.set_ylim(0.2, 0.9)
ax.text(0.98, 0.02, "illustrative", transform=ax.transAxes, ha="right", fontsize=13, color=GREY, style="italic")
ax.legend(loc="upper left")
save(fig, "04_fewshot_scale")

# 7. Zero-, one- and few-shot prompts for Swahili sentiment, as blocks. Sized so the slide shows it at full scale.
fig, ax = diagram(wide=True, height=3.4, xlim=(0, 10), ylim=(0, 4.6))
fig.set_size_inches(10, 3.4)
instr = ["Positive or negative?"]
demos = [["Text: Chakula kilikuwa kitamu.", "Sentiment: positive"], ["Text: Huduma ilikuwa mbaya.", "Sentiment: negative"]]
query = ["Text: Simu hii ni nzuri sana.", "Sentiment:"]
for col, (name, n) in enumerate([("zero-shot", 0), ("one-shot", 1), ("few-shot (k = 2)", 2)]):
    x = 0.05 + col * 3.33
    ax.text(x + 1.6, 4.3, name, ha="center", fontsize=15, weight="bold")
    y = 3.5
    card(ax, x, y, 3.2, 0.6, instr, GREY, size=13)
    for d in demos[:n]:
        y -= 1.0; card(ax, x, y, 3.2, 0.9, d, VIOLET, size=13)
    y -= 1.0; card(ax, x, y, 3.2, 0.9, query, BLUE, size=13)
for label, colour, x in [("instruction", GREY, 0.1), ("solved example", VIOLET, 2.4), ("input to label", BLUE, 5.1)]:
    ax.add_patch(plt.Rectangle((x, 0.08), 0.25, 0.35, fc="white", ec=colour, lw=2.5))
    ax.text(x + 0.35, 0.25, label, va="center", fontsize=13)
save(fig, "04_shots")

# 8. Same synthetic outputs, two metrics (Schaeffer et al., 2023): per-token accuracy rises smoothly,
#    exact match on a 10-token answer (every token right) looks sudden. Illustrative, no model run.
log_size = np.linspace(8, 12, 200)
p_token = 0.45 + 0.54 / (1 + np.exp(-1.6 * (log_size - 10)))
fig, ax = new_fig(height=4.8)
ax.plot(10 ** log_size, p_token, color=BLUE, label="per-token accuracy")
ax.plot(10 ** log_size, p_token ** 10, color=PINK, label="exact match, 10-token answer")
ax.set_xscale("log"); ax.set_xlabel("model size (weights)"); ax.set_ylabel("score"); ax.set_ylim(0, 1.05)
ax.text(0.98, 0.02, "illustrative", transform=ax.transAxes, ha="right", fontsize=13, color=GREY, style="italic")
ax.legend(loc="upper left")
save(fig, "04_metric_emergence")

# 9. The hidden choices in one prompt, annotated.
fig, ax = diagram(wide=False, height=5.4, xlim=(0, 6), ylim=(0, 5.4))
parts = [(4.25, 0.95, ["Choose the emotion.", "One word from: awe, ..."], GREY, "language and\nlabel list"),
         (3.2, 0.8, ["Caption: <demo 1>", "Emotion: awe"], VIOLET, "which demos,\nhow many,\nwhat order"),
         (1.95, 0.8, ["Caption: <demo 2>", "Emotion: sadness"], VIOLET, ""),
         (0.3, 0.8, ["Caption: <to label>", "Emotion:"], BLUE, "answer\nstarts here")]
for y, h, lines, colour, note in parts:
    card(ax, 0.1, y, 3.6, h, lines, colour, size=13)
    if note:
        ax.text(4.0, y + h / 2 - (0.55 if colour == VIOLET else 0), note, va="center", fontsize=14, color=colour)
ax.text(4.0, 1.4 + 0.42, "separator", va="center", fontsize=14, color=GREY)
arrow(ax, 3.95, 1.82, 3.75, 1.82)
ax.plot([0.3, 3.5], [1.4 + 0.42] * 2, ":", color=GREY, lw=2)
save(fig, "04_prompt_parts")

# 10. Development against test accuracy for all 24 orders (notebook section 2), recency weights.
dev_acc = np.array([(icl_predict(dev_x, o, 0.5) == dev_y).mean() for o in orders])
test_acc = np.array([(icl_predict(test_x, o, 0.5) == test_y).mean() for o in orders])
best = dev_acc.argmax()
assert abs(dev_acc[best] - 0.775) < 1e-9 and abs(test_acc[best] - 0.708) < 5e-4  # numbers on the slide
fig, ax = new_fig(height=3.9)
ax.scatter(dev_acc, test_acc, s=70, color=GREY, label="one order")
ax.scatter(dev_acc[best], test_acc[best], s=160, color=PINK, label="chosen on development", zorder=3)
ax.axhline(test_acc.mean(), color=BLUE, linestyle="--"); ax.text(0.42, test_acc.mean() + 0.01, "mean test", color=BLUE, fontsize=14)
ax.plot([0.4, 0.85], [0.4, 0.85], ":", color=GREY)
ax.set_xlim(0.4, 0.85); ax.set_ylim(0.4, 0.85)
ax.set_xlabel("development accuracy (40)"); ax.set_ylabel("test accuracy (2,000)")
ax.legend(loc="upper left", fontsize=13)
save(fig, "04_dev_test")

# 11. Six fixed orders against all 24 (notebook section 3).
six = orders[::4]
six_acc = np.array([(icl_predict(test_x, o, 0.5) == test_y).mean() for o in six])
assert abs(six_acc.min() - 0.4975) < 1e-9 and abs(six_acc.max() - 0.6245) < 1e-9  # 0.497 and 0.625 on the slide
fig, ax = new_fig(height=3.1)
jit = np.random.default_rng(42).uniform(-0.12, 0.12, 24)
ax.scatter(test_acc, 1 + jit, s=60, color=GREY)
ax.scatter(six_acc, 0 + jit[:6], s=90, color=BLUE)
ax.plot([six_acc.min(), six_acc.max()], [-0.35, -0.35], "|-", color=BLUE, lw=2.5, ms=14)
ax.text(six_acc.mean(), -0.5, f"range {six_acc.max() - six_acc.min():.3f}", ha="center", va="top", color=BLUE, fontsize=14)
ax.axvline(0.5, color=GREY, linestyle=":")
ax.set_yticks([0, 1], ["six orders", "all 24"]); ax.set_ylim(-0.9, 1.4); ax.set_xlabel("test accuracy")
save(fig, "04_spread")

# 12. Parsing replies with a rule fixed before the run.
fig, ax = diagram(wide=False, height=4.4, xlim=(0, 6), ylim=(0, 4.4))
box(ax, 2.25, 0.3, 1.4, 3.8, "rule:\nlower-case,\nstrip,\nmatch one\nof 8\nlabels", NAVY, size=14)
for y, reply, out, colour in [(3.3, "awe", "awe", BLUE), (1.9, "Awe.", "awe", BLUE),
                              (0.5, "The caption\nexpresses\nwonder", "invalid:\nscored wrong", PINK)]:
    ax.text(0.0, y + 0.1, reply, va="center", fontsize=14, family="Courier New")
    arrow(ax, 1.75, y + 0.1, 2.2, y + 0.1)
    arrow(ax, 3.7, y + 0.1, 4.1, y + 0.1)
    ax.text(4.2, y + 0.1, out, va="center", fontsize=14, color=colour, weight="bold")
save(fig, "04_parse")

# 13. Chain of thought: each generated step becomes context for the next.
fig, ax = diagram(wide=False, height=4.6, xlim=(0, 6), ylim=(0, 4.6))
pieces = [("question", GREY), ("step 1", VIOLET), ("step 2", VIOLET), ("answer", BLUE)]
for row in range(3):
    y = 3.5 - row * 1.4
    for j in range(row + 1):
        box(ax, 0.1 + j * 1.45, y, 1.35, 0.7, pieces[j][0], pieces[j][1], size=14)
    nxt = pieces[row + 1]
    box(ax, 0.1 + (row + 1) * 1.45, y, 1.35, 0.7, nxt[0], nxt[1], size=14, fill=False)
    if row < 2:
        arrow(ax, 0.1 + (row + 1) * 1.45 + 0.67, y - 0.05, 0.1 + (row + 1) * 1.45 + 0.67, y - 0.6)
ax.text(0.1, 0.15, "outlined: written now   filled: read as context", fontsize=13, color=GREY)
save(fig, "04_cot_steps")

# 14. Three cars, laid out step by step.
fig, ax = diagram(wide=True, height=3.4, xlim=(0, 12.4), ylim=(0, 3.8))
q = ["3 cars, 4 wheels each.", "How many wheels?"]
ax.text(0.1, 3.55, "without chain of thought", fontsize=15, weight="bold")
card(ax, 0.1, 2.25, 3.1, 1.0, q, GREY, size=14)
arrow(ax, 3.3, 2.75, 3.9, 2.75); box(ax, 4.0, 2.4, 1.2, 0.7, "12", BLUE, size=16)
ax.text(0.1, 1.6, "with chain of thought", fontsize=15, weight="bold")
card(ax, 0.1, 0.3, 3.1, 1.0, q, GREY, size=14)
x = 3.3
for text, w, colour in [("Each car has\n4 wheels.", 1.9, VIOLET), ("There are\n3 cars.", 1.7, VIOLET), ("3 × 4 = 12", 1.8, VIOLET), ("12", 1.2, BLUE)]:
    arrow(ax, x, 0.8, x + 0.4, 0.8); box(ax, x + 0.45, 0.4, w, 0.8, text, colour, size=14)
    x += w + 0.55
save(fig, "04_cot_cars")

# 15. Zero-shot chain of thought: two prompts (Kojima et al., 2022).
fig, ax = diagram(wide=False, height=5.2, xlim=(0, 6), ylim=(0, 5.2))
ax.text(0.1, 4.95, "prompt 1", fontsize=14, weight="bold", color=NAVY)
card(ax, 0.1, 3.75, 5.8, 1.0, ["Q: One cat has 4 legs. How many", "legs do 3 cats have?", "A: Let's think step by step."], NAVY, size=13)
arrow(ax, 3.0, 3.7, 3.0, 3.25)
card(ax, 0.1, 2.45, 5.8, 0.75, ["3 cats × 4 legs = 12 legs."], VIOLET, size=13, text_color=VIOLET)
ax.text(0.1, 2.05, "prompt 2: the above, then", fontsize=14, weight="bold", color=NAVY)
card(ax, 0.1, 1.15, 5.8, 0.7, ["Therefore, the answer is"], NAVY, size=13)
arrow(ax, 3.0, 1.1, 3.0, 0.75); box(ax, 2.4, 0.05, 1.2, 0.65, "12", BLUE, size=16)
save(fig, "04_zero_cot")

# 16. Instruction tuning: pretrained model, records, tuned model.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 6), ylim=(0, 5))
box(ax, 1.0, 4.0, 4.0, 0.8, "pretrained model", GREY, size=15)
for i in range(3):
    card(ax, 0.3 + i * 0.15, 1.9 - i * 0.15, 5.0, 1.45,
         ["instruction: Translate into Hausa", "input:  good morning", "output: Ina kwana"] if i == 2 else [""],
         VIOLET, size=13)
ax.text(3.2, 3.67, "records from many tasks", fontsize=14, color=VIOLET, va="center")
arrow(ax, 3.0, 3.95, 3.0, 3.4, text="", lw=2.5)
arrow(ax, 3.0, 1.55, 3.0, 1.05, lw=2.5)
box(ax, 1.0, 0.2, 4.0, 0.8, "instruction-tuned model", BLUE, size=15)
save(fig, "04_instruction_tuning")

# 17. FLAN's held-out design: train on task clusters, test on a cluster never seen (Wei et al., 2021, figure 1 uses NLI).
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 6), ylim=(0, 5))
for i, name in enumerate(["translation", "sentiment", "closed-book QA", "commonsense", "summarisation"]):
    box(ax, 0.1, 4.2 - i * 0.85, 2.3, 0.65, name, VIOLET, size=14)
    arrow(ax, 2.45, 4.52 - i * 0.85, 3.0, 2.7)
box(ax, 3.05, 2.3, 2.8, 0.8, "one tuned model", NAVY, size=14)
arrow(ax, 4.45, 2.25, 4.45, 1.3)
box(ax, 3.05, 0.4, 2.8, 0.85, "NLI: held out,\nnever trained on", PINK, size=14)
ax.text(0.1, 0.25, "train", fontsize=14, color=VIOLET, weight="bold")
save(fig, "04_flan_heldout")

# 18. One instruction record as JSON.
fig, ax = diagram(wide=False, height=2.6, xlim=(0, 6), ylim=(0, 3.2))
lines = [("{", "black"), (' "instruction":', NAVY), ('   "Translate this greeting into Hausa",', "black"),
         (' "input": "good morning",', GREY), (' "output": "Ina kwana"', BLUE), ("}", "black")]
for i, (text, colour) in enumerate(lines):
    ax.text(0.15, 2.9 - i * 0.5, text, fontsize=14, family="Courier New", color=colour, va="center",
            weight="bold" if colour != "black" else "normal")
save(fig, "04_record_json")

# 19. Self-Instruct and Alpaca: a teacher model grows a task pool from human-written seeds.
fig, ax = diagram(wide=False, height=5.2, xlim=(0, 6), ylim=(0, 5.2))
box(ax, 0.1, 4.2, 2.6, 0.8, "175 seed tasks\nwritten by people", GREY, size=14)
box(ax, 3.3, 4.2, 2.6, 0.8, "task pool", NAVY, size=15)
box(ax, 3.3, 2.3, 2.6, 0.9, "teacher writes\nnew instructions", VIOLET, size=14)
box(ax, 3.3, 0.4, 2.6, 0.9, "teacher writes\nanswers", VIOLET, size=14)
box(ax, 0.1, 0.4, 2.6, 0.9, "drop near-\nduplicates", GREY, size=14)
arrow(ax, 2.75, 4.6, 3.25, 4.6)
arrow(ax, 4.6, 4.15, 4.6, 3.25, text="")
ax.text(4.7, 3.7, "sample a few", fontsize=13, color=GREY, va="center")
arrow(ax, 4.6, 2.25, 4.6, 1.35)
arrow(ax, 3.25, 0.85, 2.75, 0.85)
ax.annotate("", xy=(3.25, 4.35), xytext=(1.4, 1.35), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=2))
ax.text(0.2, 2.7, "add to pool,\nrepeat to 52K", fontsize=14, color=NAVY)
ax.text(0.2, 1.8, "teacher errors\nenter the pool", fontsize=14, color=PINK)
save(fig, "04_self_instruct")

# 20. Labels for one padded row (notebook section 4), coloured as in 04_label_mask.
ids = [10, 11, 12, 20, 21, 2, 0, 0]
kind = ["prompt"] * 3 + ["response"] * 2 + ["end"] + ["pad"] * 2
fill = {"prompt": "#D9D9D9", "response": BLUE, "end": BLUE, "pad": "white"}
fig, ax = new_fig(wide=True, height=2.9)
for i, (t, kd) in enumerate(zip(ids, kind)):
    lab = t if kd in ("response", "end") else "\u2212100"
    scored = kd in ("response", "end")
    for row, text, fc, ec, tc in [(2, i, "none", "none", GREY), (1, t, SMOKE, GREY, "black"),
                                  (0, lab, fill[kd], GREY, "white" if scored else "black")]:
        ax.add_patch(plt.Rectangle((i, row), 0.94, 0.8, facecolor=fc, edgecolor=ec))
        ax.text(i + 0.47, row + 0.4, str(text), ha="center", va="center", fontsize=16, color=tc)
    ax.text(i + 0.47, -0.3, kd, ha="center", va="center", fontsize=13, color=GREY)
for row, name in [(2, "position"), (1, "input ID"), (0, "label")]:
    ax.text(-0.15, row + 0.4, name, ha="right", va="center", fontsize=16)
ax.set_xlim(-1.8, 8); ax.set_ylim(-0.6, 2.9); ax.axis("off")
save(fig, "04_label_row")

# 21. One target answer: a second valid answer is scored as an error.
fig, ax = diagram(wide=False, height=4.6, xlim=(0, 6), ylim=(0, 4.6))
card(ax, 0.1, 3.6, 5.8, 0.8, ["Translate into Hausa: good morning"], NAVY, size=14)
arrow(ax, 1.5, 3.55, 1.5, 2.75); arrow(ax, 4.5, 3.55, 4.5, 2.75)
box(ax, 0.1, 1.9, 2.8, 0.8, "Ina kwana", BLUE, size=16)
box(ax, 3.1, 1.9, 2.8, 0.8, "Barka da safiya", PINK, size=16)
ax.text(1.5, 1.6, "the target:\nloss rewards it", ha="center", va="top", fontsize=14, color=BLUE)
ax.text(4.5, 1.6, "also valid:\nloss counts it\nas an error", ha="center", va="top", fontsize=14, color=PINK)
save(fig, "04_one_target")
