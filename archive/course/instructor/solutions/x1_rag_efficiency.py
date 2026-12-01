def mrr(ranks):
    return float(np.mean([0.0 if r is None else 1 / r for r in ranks])) if len(ranks) else 0.0


def kv_cache_bytes(B, T, L, H_kv, d_h, bytes_per=2):
    return 2 * B * T * L * H_kv * d_h * bytes_per                 # the leading 2 counts keys and values
