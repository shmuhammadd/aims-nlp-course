def lora_param_count(d_in, d_out, r):
    return r * (d_in + d_out)


def merge_lora(W, A, B, scale):
    return W + scale * A @ B


def quantise_rows(W, bits):
    qmax = 2 ** (bits - 1) - 1
    maxabs = np.abs(W).max(axis=1, keepdims=True)
    scale = np.where(maxabs == 0, 1.0, maxabs / qmax)             # an all-zero row keeps scale 1
    return np.clip(np.rint(W / scale), -qmax, qmax).astype(np.int8), scale
