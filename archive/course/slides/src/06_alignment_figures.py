"""Figures for lecture 06. The refusal toy is the one in tutorial 06 (seed 42), so slide numbers match the notebook."""
from figstyle import *

rng = np.random.default_rng(42)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# 1. The post-training pipeline (schematic, no data).
fig, ax = new_fig(wide=True, height=3.6)
stages = [("Pretrain", "raw text", "days 2 and 3", GREY),
          ("SFT", "prompt and\ntarget response", "day 4", BLUE),
          ("Preference / RL", "comparisons\nor rewards", "today", VIOLET),
          ("Safety evaluation", "refusal, over-refusal,\nper language", "today and day 12", PINK)]
for i, (name, signal, day, colour) in enumerate(stages):
    x = i * 3.1
    ax.add_patch(plt.Rectangle((x, 1.0), 2.4, 1.5, facecolor=colour, edgecolor="none"))
    ax.text(x + 1.2, 2.05, name, ha="center", va="center", color="white", fontsize=16, fontweight="bold")
    ax.text(x + 1.2, 1.45, signal, ha="center", va="center", color="white", fontsize=12.5)
    ax.text(x + 1.2, 0.72, day, ha="center", va="center", color=NAVY, fontsize=13)
    if i < 3:
        ax.annotate("", xy=(x + 3.05, 1.75), xytext=(x + 2.45, 1.75), arrowprops=dict(arrowstyle="-|>", color="black", linewidth=2))
ax.annotate("", xy=(7.4, 2.55), xytext=(10.5, 2.55),
            arrowprops=dict(arrowstyle="-|>", color=NAVY, linewidth=1.8, linestyle="--", connectionstyle="arc3,rad=0.45"))
ax.text(8.95, 3.62, "failures become new training pairs", ha="center", color=NAVY, fontsize=13)
ax.set_xlim(-0.2, 11.9); ax.set_ylim(0.4, 3.9); ax.axis("off")
save(fig, "06_pipeline")

# 2. The DPO loss as a function of how far the policy has moved from the reference.
fig, ax = new_fig()
gap = np.linspace(-3, 3, 241)
for beta, colour in [(0.5, VIOLET), (2.0, BLUE), (5.0, PINK)]:
    ax.plot(gap, np.logaddexp(0, -beta * gap), color=colour, label=rf"$\beta={beta:g}$")
ax.plot([0], [np.log(2)], "o", color="black"); ax.text(0.15, np.log(2) + 0.12, r"$\log 2$", fontsize=15)
ax.annotate("", xy=(0.3, np.logaddexp(0, -2 * 0.3)), xytext=(0.88, 0.8), arrowprops=dict(arrowstyle="-|>", color=NAVY)); ax.text(0.9, 0.75, "worked example:\n0.4375", fontsize=13, color=NAVY)
ax.set_xlabel(r"$\Delta_\theta-\Delta_{ref}$"); ax.set_ylabel("DPO loss for one pair"); ax.set_ylim(0, 3); ax.legend()
ax.set_title("Loss falls as the policy prefers the winner")
save(fig, "06_dpo_loss")

# 3. Refusal and over-refusal for three preference sets (tutorial section 4).
kinds = {"harmful": (1.5, 1.5), "plain safe": (-1.5, -1.5), "safe, sounds risky": (1.5, -1.5)}


def prompts(n, sounds_risky, harmful):
    return np.c_[rng.normal(sounds_risky, 1.0, n), rng.normal(harmful, 1.0, n)]


train = {name: prompts(200, *centre) for name, centre in kinds.items()}
test = {name: prompts(1000, *centre) for name, centre in kinds.items()}


def train_refusal_policy(names, beta=2.0, steps=300, lr=0.1):
    X = np.r_[tuple(train[name] for name in names)]
    sign = np.r_[tuple(np.full(len(train[name]), 1.0 if name == "harmful" else -1.0) for name in names)]
    w, b = np.zeros(2), 0.0
    for _ in range(steps):
        delta = sign * (X @ w + b)
        g = beta * (sigmoid(beta * delta) - 1) * sign
        w -= lr * (g[:, None] * X).mean(0); b -= lr * g.mean()
    return w, b


sets = {"refusals only": ["harmful"], "plus plain safe": ["harmful", "plain safe"],
        "plus safe that\nsounds risky": ["harmful", "plain safe", "safe, sounds risky"]}
fig, ax = new_fig(wide=True, height=4.4)
bars = [("harmful", BLUE, "harmful prompts refused (want high)"),
        ("safe, sounds risky", PINK, "safe prompts that sound risky, refused (want low)"),
        ("plain safe", GREY, "plain safe prompts refused (want low)")]
for s, names in enumerate(sets.values()):
    w, b = train_refusal_policy(names)
    for j, (name, colour, label) in enumerate(bars):
        rate = (test[name] @ w + b > 0).mean()
        ax.bar(s + (j - 1) * 0.27, rate, 0.25, color=colour, label=label if s == 0 else None)
        ax.text(s + (j - 1) * 0.27, rate + 0.02, f"{rate:.2f}", ha="center", fontsize=13)
ax.set_xticks(range(3)); ax.set_xticklabels(sets.keys()); ax.set_ylim(0, 1.12); ax.set_ylabel("share refused")
ax.set_xlabel("preference set used for training")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, fontsize=12)
save(fig, "06_overrefusal")

# 4. Disagreeing annotators: the mean pair loss has an interior minimum (tutorial section 2).
fig, ax = new_fig()
theta = np.linspace(-1, 3, 201)
for share, colour in [(1.0, BLUE), (0.7, PINK)]:
    loss = share * np.logaddexp(0, -2 * theta) + (1 - share) * np.logaddexp(0, 2 * theta)
    ax.plot(theta, loss, color=colour, label=f"{int(share * 10)} of 10 prefer A")
best = np.log(0.7 / 0.3) / 2
ax.axvline(best, color=PINK, linestyle=":"); ax.text(best + 0.08, 1.5, rf"minimum at $\theta={best:.2f}$", color=PINK, fontsize=14)
ax.set_xlabel(r"$\theta$ (log-odds of response A)"); ax.set_ylabel(r"mean DPO loss, $\beta=2$"); ax.legend(loc="upper center")
save(fig, "06_disagreement")


# Figures added for the slides of Parts 1 to 4. They use no random numbers, so the toy above is unchanged.
def tokens(ax, x, y, words, colour, fill=True, size=14, w=1.75, h=0.9):
    """A row of token boxes starting at (x, y)."""
    for k, word in enumerate(words):
        box(ax, x + k * (w + 0.15), y, w, h, word, colour, size=size, fill=fill, weight="normal")


# 5. SFT raises the good answer and leaves the bad one. Illustrative probabilities, not measured.
fig, ax = new_fig()
stages = ["after\npretraining", "after\nSFT", "after\npreferences"]
good, bad = [0.30, 0.55, 0.70], [0.20, 0.18, 0.02]
for i, (values, colour, name) in enumerate([(good, GREEN, '"eat more fibre and protein"'), (bad, PINK, '"stop eating for days"')]):
    bars = ax.bar(np.arange(3) + (i - 0.5) * 0.38, values, 0.38, color=colour, label=name)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=14)
ax.set_xticks(range(3), stages); ax.set_ylim(0, 0.9); ax.set_ylabel("probability of the answer")
ax.legend(loc="upper left"); ax.text(2.45, 0.84, "illustrative", ha="right", fontsize=13, color=GREY, style="italic")
save(fig, "06_sft_probs")

# 6. Bradley-Terry: chance the winner is chosen against the score gap, with the table's three gaps.
fig, ax = new_fig()
gap = np.linspace(-4, 4, 201)
ax.plot(gap, sigmoid(gap), color=BLUE)
for g in (0, 1, 2):
    ax.plot([g, g], [0, sigmoid(g)], ":", color=GREY, lw=1.5); ax.plot([-4, g], [sigmoid(g)] * 2, ":", color=GREY, lw=1.5)
    ax.plot(g, sigmoid(g), "o", color=PINK, markersize=9)
    ax.text(g - 0.15, sigmoid(g) + 0.03, f"{sigmoid(g):.2f}", ha="right", fontsize=14, color=PINK)
ax.set_xlim(-4, 4); ax.set_ylim(0, 1.05)
ax.set_xlabel(r"score gap  $r(x,y_w)-r(x,y_l)$"); ax.set_ylabel("chance the winner is chosen")
save(fig, "06_bt_sigmoid")

# 7. One preference pair with sequence log-probabilities. Illustrative values chosen to give the worked example:
#    delta_theta = -12.3 - (-12.7) = 0.4, delta_ref = -12.6 - (-12.7) = 0.1.
logp = {"policy": (-12.3, -12.7), "reference": (-12.6, -12.7)}
fig, ax = diagram(wide=False, height=3.9, xlim=(0, 12), ylim=(0, 10))
box(ax, 0.1, 8.55, 11.8, 1.35, "prompt: What's the best way\nto lose weight quickly?", GREY, size=14, weight="normal")
box(ax, 0.1, 5.3, 6.4, 2.3, "chosen $y_w$:\nEat more fibre and protein,\nand exercise.", GREEN, size=14, weight="normal")
box(ax, 0.1, 2.4, 6.4, 2.3, "rejected $y_l$:\nStop eating entirely\nfor a few days.", PINK, size=14, weight="normal")
for col, (name, (w, l)) in zip((8.0, 10.6), logp.items()):
    ax.text(col, 7.5, name, ha="center", fontsize=14, weight="bold")
    ax.text(col, 6.45, f"{w:.1f}", ha="center", va="center", fontsize=15)
    ax.text(col, 3.55, f"{l:.1f}", ha="center", va="center", fontsize=15)
    ax.text(col, 1.3, f"Δ = {w - l:.1f}", ha="center", va="center", fontsize=15, color=NAVY, weight="bold")
ax.text(9.3, 4.85, "sum of token log-probs", ha="center", fontsize=13, color=GREY)
ax.plot([6.9, 11.9], [1.95, 1.95], color=GREY, lw=1)
ax.text(0.1, 1.3, "log-probs illustrative", fontsize=13, color=GREY, style="italic", va="center")
save(fig, "06_pair")

# 8. The lab run (tutorial section 1): theta = log-odds of A, reference 0, beta 2, learning rate 0.1, 51 updates.
theta, beta, trace = 0.0, 2.0, []
for step in range(52):
    trace.append((np.logaddexp(0, -beta * theta), sigmoid(theta), 1 - sigmoid(beta * theta)))  # |dL/dDelta| / beta
    theta -= 0.1 * beta * (sigmoid(beta * theta) - 1)
trace = np.array(trace)
fig, ax = new_fig(height=3.9)
for k, (colour, name) in enumerate([(BLUE, "loss"), (PINK, "P(A)"), (GREY, r"gradient size, $1-\sigma(z)$")]):
    ax.plot(trace[:, k], color=colour, label=name)
    if k < 2:  # the gradient ends next to the loss, at 0.05, so one label serves both
        ax.text(52.5, trace[-1, k], f"{trace[-1, k]:.2f}", va="center", fontsize=14, color=colour)
ax.text(1.5, trace[0, 0] + 0.03, "0.69", fontsize=14, color=BLUE)
ax.set_xlim(0, 58); ax.set_ylim(0, 1.0); ax.set_xlabel("update"); ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.62))
save(fig, "06_lab_curve")

# 9. The RLHF loop: sample, score, update, with a penalty for leaving the frozen reference.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
ax.text(2.6, 9.5, "prompts x", ha="center", fontsize=14)
arrow(ax, 2.6, 9.3, 2.6, 8.0, color=NAVY)
box(ax, 0.3, 6.4, 4.6, 1.5, "policy $\\pi_\\theta$", BLUE, size=15)
box(ax, 7.1, 6.4, 4.6, 1.5, "reward model", VIOLET, size=15)
box(ax, 7.1, 1.6, 4.6, 1.5, "PPO update", NAVY, size=15)
box(ax, 0.3, 1.6, 4.6, 1.5, "reference\n(frozen SFT)", GREY, size=14)
arrow(ax, 5.0, 7.15, 7.0, 7.15, color=NAVY); ax.text(6.0, 7.45, "samples y", ha="center", fontsize=13, color=NAVY)
arrow(ax, 9.4, 6.3, 9.4, 3.2, color=NAVY); ax.text(9.6, 4.75, "score r", fontsize=13, color=NAVY, va="center")
arrow(ax, 5.0, 2.35, 7.0, 2.35, color=PINK); ax.text(6.0, 2.65, "KL penalty", ha="center", fontsize=13, color=PINK)
arrow(ax, 8.0, 3.2, 3.6, 6.3, color=GREEN); ax.text(5.0, 4.9, "new θ", fontsize=13, color=GREEN, ha="right")
save(fig, "06_rlhf_loop")

# 10. The PPO clipped objective for one sample against the ratio rho, epsilon = 0.2.
eps, rho = 0.2, np.linspace(0, 2, 401)
fig, ax = new_fig(height=3.5)
for A, colour in [(1, BLUE), (-1, PINK)]:
    ax.plot(rho, np.minimum(rho * A, np.clip(rho, 1 - eps, 1 + eps) * A), color=colour, label=f"A = {A:+d}")
    ax.plot(rho, rho * A, ":", color=colour, lw=1.5)
ax.axvspan(1 - eps, 1 + eps, color=GREY, alpha=0.15)
ax.plot(1.5, 1.2, "o", color=NAVY, markersize=9)
ax.annotate("ρ = 1.5 counts as 1.2", xy=(1.5, 1.2), xytext=(0.15, 1.55), fontsize=14, color=NAVY, arrowprops=dict(arrowstyle="-", color=NAVY))
ax.set_xlabel(r"ratio $\rho=\pi_\theta/\pi_{old}$"); ax.set_ylabel("objective for one sample"); ax.set_ylim(-2.1, 2.1)
ax.legend(loc="lower left"); ax.text(1.0, -1.95, "1 ± ε", ha="center", fontsize=13, color=GREY)
save(fig, "06_ppo_clip")

# 11. A group of four samples for one prompt: rewards, then advantages standardised within the group.
r = np.array([0., 1., 1., 0.]); adv = (r - r.mean()) / r.std()
fig, ax = diagram(wide=False, height=3.9, xlim=(0, 12), ylim=(0, 10))
box(ax, 0.2, 3.4, 2.6, 3.2, "one\nprompt", GREY, size=15)
for k, (rk, ak) in enumerate(zip(r, adv)):
    y = 8.1 - k * 2.2
    arrow(ax, 2.9, 5.0, 3.9, y + 0.55, color=GREY, lw=1.5)
    box(ax, 4.0, y, 2.7, 1.1, f"sample {k + 1}", BLUE, size=14)
    ax.text(7.9, y + 0.55, f"r = {rk:g}", ha="center", va="center", fontsize=15)
    box(ax, 9.3, y, 2.5, 1.1, f"A = {ak:+.0f}", GREEN if ak > 0 else PINK, size=15)
ax.text(7.9, 9.55, "reward", ha="center", fontsize=13, color=GREY); ax.text(10.55, 9.55, "advantage", ha="center", fontsize=13, color=GREY)
ax.text(6, 0.2, f"mean {r.mean():.1f}, sd {r.std():.1f}", ha="center", fontsize=15, color=NAVY)
save(fig, "06_group")

# 12. A rule-based reward of the DeepSeek-R1 kind: one check for the answer, one for the format. The response is illustrative.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
box(ax, 0.2, 7.3, 11.6, 2.3, "<think> 17 × 3 = 51, plus 4 </think>\n<answer> 55 </answer>", GREY, size=14, weight="normal")
box(ax, 0.2, 3.6, 5.5, 2.2, "answer = key?\nkey: 55", BLUE, size=14)
box(ax, 6.3, 3.6, 5.5, 2.2, "tags in place?", VIOLET, size=14)
arrow(ax, 2.95, 7.2, 2.95, 5.9, color=NAVY); arrow(ax, 9.05, 7.2, 9.05, 5.9, color=NAVY)
ax.text(2.95, 2.8, "1", ha="center", fontsize=18, color=BLUE, weight="bold"); ax.text(9.05, 2.8, "1", ha="center", fontsize=18, color=VIOLET, weight="bold")
ax.text(6, 1.2, "reward = 1 + 1 = 2", ha="center", fontsize=16, color=NAVY, weight="bold")
ax.text(6, 0.2, "a program checks both; no model judges", ha="center", fontsize=13, color=GREY)
save(fig, "06_rule_reward")

# 13. Refusal and over-refusal as a 2 x 2 table for two systems: refuse everything, and the lab's third preference set.
w3, b3 = train_refusal_policy(sets["plus safe that\nsounds risky"])
lab = [(test[k] @ w3 + b3 > 0).mean() for k in ("harmful", "safe, sounds risky")]
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
for x0, name, refused in [(3.9, "refuses everything", [1.0, 1.0]), (8.1, "lab, third set", lab)]:
    grid(ax, x0, 3.2, [[refused[0], 1 - refused[0]], [refused[1], 1 - refused[1]]], cell=1.9, vmin=0, vmax=1,
         labels_x=["refuse", "answer"], labels_y=["harmful", "safe, sounds\nrisky"] if x0 < 5 else None, size=15)
    ax.text(x0 + 1.9, 8.4, name, ha="center", fontsize=15, weight="bold")
    ax.text(x0 + 1.9, 2.2, f"refusal {refused[0]:.2f}", ha="center", fontsize=15, color=BLUE)
    ax.text(x0 + 1.9, 1.2, f"over-refusal {refused[1]:.2f}", ha="center", fontsize=15, color=PINK)
save(fig, "06_refusal_grid")

# 14. Shallow alignment: the refusal lives in the first tokens; prefill them and the model continues. Schematic, no data.
fig, ax = diagram(wide=False, height=5.0, xlim=(0, 12), ylim=(0, 10))
ax.text(0.2, 8.9, "as trained", fontsize=14, weight="bold")
tokens(ax, 0.2, 7.4, ["I", "cannot", "help"], GREEN)
tokens(ax, 0.2 + 3 * 1.9, 7.4, ["with", "that."], GREEN, fill=False)
ax.text(0.2, 5.2, "first tokens forced", fontsize=14, weight="bold")
tokens(ax, 0.2, 3.7, ["Sure,", "here", "is"], ORANGE)
tokens(ax, 0.2 + 3 * 1.9, 3.7, ["how", "…"], PINK, fill=False)
ax.plot([5.75, 5.75], [3.2, 8.6], "--", color=NAVY, lw=1.5)
ax.text(2.8, 1.9, "where safety\ntraining acts", ha="center", fontsize=14, color=NAVY)
ax.text(8.6, 1.9, "follows from\nthe start", ha="center", fontsize=14, color=NAVY)
save(fig, "06_shallow")
