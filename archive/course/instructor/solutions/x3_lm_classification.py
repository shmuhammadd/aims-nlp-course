def bpe_merge_step(words):
    counts = pair_counts(words)
    best = min(counts, key=lambda pair: (-counts[pair], pair))
    new_words = Counter()
    for symbols, n in words.items():
        new_words[apply_pair(symbols, best)] += n
    return best, dict(new_words)


def precision_recall_f1(y_true, y_pred, positive_label):
    t, p = np.asarray(y_true) == positive_label, np.asarray(y_pred) == positive_label
    tp, fp, fn = float((t & p).sum()), float((~t & p).sum()), float((t & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1
