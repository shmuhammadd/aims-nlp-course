def multi_head_attention(x, Wq, Wk, Wv, Wo, n_heads, mask):
    B, T, d = x.shape
    assert d % n_heads == 0
    dh = d // n_heads
    split = lambda z: z.reshape(B, T, n_heads, dh).transpose(0, 2, 1, 3)       # (B, H, T, dh)
    q, k, v = split(x @ Wq), split(x @ Wk), split(x @ Wv)
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(dh)                         # (B, H, T, T)
    attn = softmax(np.where(mask, scores, -np.inf))
    assert attn.shape == (B, n_heads, T, T)
    out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, d) @ Wo
    assert out.shape == (B, T, d)
    return out, attn


def masked_lm_loss(logits, targets, mask):
    logp = logits - logits.max(-1, keepdims=True)
    logp = logp - np.log(np.exp(logp).sum(-1, keepdims=True))
    return float(-logp[mask, targets[mask]].mean())
