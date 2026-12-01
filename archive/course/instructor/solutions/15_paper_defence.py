def paired_bootstrap(metric, y_true, pred_a, pred_b, n, rng):
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        diffs.append(metric(y_true[idx], pred_b[idx]) - metric(y_true[idx], pred_a[idx]))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return float(lo), float(hi)


def selective_scores(answers, gold):
    answered = [a is not None for a in answers]
    right = [a is not None and a == g for a, g in zip(answers, gold)]
    coverage = sum(answered) / len(answers)
    selective = sum(right) / sum(answered) if any(answered) else None
    return coverage, selective, sum(right) / len(answers)
