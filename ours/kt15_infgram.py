"""Suffix keys and interpolated counts imported by the sequence harness. No standalone experiment."""
import numba as nb
import numpy as np

PRIME = np.uint64(1099511628211)
OFFSET = np.uint64(1469598103934665603)


@nb.njit(cache=True)
def _ig_row(c, q, r, sm, Kmax, out_k, out_v, k0, mode):
    L = c.shape[0]
    k = k0
    for t in range(L):
        if c[t] < 0:
            break
        if t >= 1 and sm[t] == 1 and r[t] >= 0:
            h = OFFSET
            qt1 = np.uint64(q[t] + 1)
            for o in range(Kmax):
                j = t - 1 - o
                if j < 0 or q[j] < 0 or r[j] < 0 or c[j] < 0:
                    break
                if mode == 0:
                    tok = np.uint64(q[j] * 2 + r[j] + 1)
                elif mode == 1:
                    tok = np.uint64(c[j] * 2 + r[j] + 1)
                else:
                    tok = np.uint64(r[j] + 1)
                h = (h ^ tok) * PRIME
                out_k[k, o] = ((h ^ (qt1 * np.uint64(0x9E3779B97F4A7C15))) * PRIME) ^ np.uint64(o + 1)
                out_v[k, o] = True
            k += 1
    return k


MODE = 0          # 0: (question, response) tokens, 1: (main concept, response), 2: response only


def ig_keys(rows, Kmax):
    total = sum(len(r[4]) for r in rows)
    Kk = np.zeros((total, Kmax), np.uint64); V = np.zeros((total, Kmax), np.bool_)
    k = 0
    for c, q, kc, nkc, r, sm, f in rows:
        k = _ig_row(c, q, r, sm, Kmax, Kk, V, k, MODE)
    return Kk[:k], V[:k]


def ig_tables(Kk, V, y):
    out = []
    for o in range(Kk.shape[1]):
        m = V[:, o]
        u, inv = np.unique(Kk[m, o], return_inverse=True)
        out.append((u, np.bincount(inv, weights=y[m]), np.bincount(inv).astype(np.float64)))
    return out


def ig_lookup(tabs, Kk, V, p0, beta):
    n_pos, Kmax = Kk.shape
    F = np.zeros((n_pos, 2 * Kmax + 2), np.float32)
    p = p0.astype(np.float64).copy(); longest = np.zeros(n_pos)
    for o, (u, s, n) in enumerate(tabs):
        kk = Kk[:, o]
        pos = np.clip(np.searchsorted(u, kk), 0, max(len(u) - 1, 0))
        hit = V[:, o] & (len(u) > 0) & (u[pos] == kk) if len(u) else np.zeros(n_pos, bool)
        ss = np.where(hit, s[pos] if len(u) else 0.0, 0.0); nn = np.where(hit, n[pos] if len(u) else 0.0, 0.0)
        p = (ss + beta * p) / (nn + beta)
        F[:, o] = p; F[:, Kmax + o] = np.log1p(nn)
        longest = np.where(nn > 0, o + 1, longest)
    F[:, 2 * Kmax] = longest
    lg = lambda x: np.log(np.clip(x, 1e-4, 1 - 1e-4) / (1 - np.clip(x, 1e-4, 1 - 1e-4)))
    F[:, 2 * Kmax + 1] = lg(p) - lg(p0)
    return F
