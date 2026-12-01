def response_only_labels(input_ids, attention_mask, prompt_lens):
    labels = input_ids.copy()
    for row, n in enumerate(prompt_lens):
        labels[row, :n] = -100
    labels[attention_mask == 0] = -100
    return labels


def order_spread(scores):
    scores = np.asarray(scores, dtype=float)
    return float(scores.min()), float(scores.max()), float(scores.mean())
