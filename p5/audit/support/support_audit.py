"""Ranking-support audit for paired binary predictions.

Requires NumPy. Use --self-test for an entirely synthetic check.
For authorised, aligned arrays call one_fit(y, scores, learner, item, weights)
for each fitted model and fold. Learner codes index a common nonnegative
vector of draw counts including test learners with no scored observation.
Pass unit weights for the point estimate. Pair models and targets on the same
draw, then average fold differences. P, PL, PI0 and PI pool the full, eligible
learner, original eligible item and draw-eligible item sets. L and W weight
eligible learners by copies and by copies times their original pair counts.
I, D, J and Q weight eligible items by events, by events in the original dense
set, equally and by weighted pair counts. Scores are in percentage points.
This implementation checks ranking arithmetic, not data or fit provenance.
"""
import argparse
import numpy as np


def ratio(a, b):
    x, y = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return np.divide(x, y, out=np.full(x.shape, np.nan), where=y > 0)


def group_counts(g, y, w, n):
    return (np.bincount(g, weights=w*y, minlength=n),
            np.bincount(g, weights=w*(1-y), minlength=n))


def rank_auc(g, y, s, w, n):
    """Count weighted concordances within groups, with half credit for ties."""
    idx = np.lexsort((s, g))
    gs, ss = g[idx], s[idx]
    change = np.r_[True, (np.diff(gs) != 0) | (ss[1:] != ss[:-1])]
    start = np.flatnonzero(change)
    key = gs[start]
    pos = np.add.reduceat((y*w)[idx], start)
    neg = np.add.reduceat(((1-y)*w)[idx], start)
    below = np.cumsum(neg)-neg
    first = np.flatnonzero(np.r_[True, np.diff(key) != 0])
    offset = np.zeros(n)
    offset[key[first]] = below[first]
    good = np.bincount(key, weights=pos*(below-offset[key]+neg/2), minlength=n)
    p, q = group_counts(g, y, w, n)
    return ratio(good, p*q)


def structure(y, learner, item, n):
    q, inv = np.unique(item, return_inverse=True)
    inv = inv.reshape(-1)
    ones = np.ones(len(y))
    a, b = group_counts(learner, y, ones, n)
    c, d = group_counts(inv, y, ones, len(q))
    pair = np.unique(np.stack([inv, learner, y]), axis=1)
    pc, nc = group_counts(pair[0], pair[2], np.ones(pair.shape[1]), len(q))
    return inv, a, b, c, d, pc, nc


def coverage(p, n):
    k = (p > 0) & (n > 0)
    affected = (p+n) > 0
    P, N = p.sum(), n.sum()
    r, t = p[k].sum(), n[k].sum()
    pairs = p @ n
    return dict(scored=int(affected.sum()), eligible=int(k.sum()),
                events=int(P+N), retained=int(r+t), all_pairs=int(P*N),
                subset_pairs=int(r*t), within_pairs=int(pairs))


def one_fit(y, scores, learner, item, weights):
    y, s, u, i, w = [np.asarray(t) for t in (y, scores, learner, item, weights)]
    if (not len(y) or any(v.ndim != 1 for v in (y, s, u, i, w))
            or not (len(y) == len(s) == len(u) == len(i))
            or not all(np.isfinite(x).all() for x in (y, s, u, i, w))
            or not np.isin(y, [0, 1]).all() or (u < 0).any() or (u >= len(w)).any()
            or (i < 0).any() or (w < 0).any()
            or any((x != np.floor(x)).any() for x in (u, i, w))):
        raise ValueError("invalid or unaligned inputs")
    y, u, i = (x.astype(np.int64) for x in (y, u, i))
    w = w.astype(float)
    q, a, b, c, d, pc, nc = structure(y, u, i, len(w))
    lmask = (a*b > 0)
    orig = (c*d > 0)
    dense = (c+d >= 10) & (pc >= 2) & (nc >= 2)
    v = w[u]
    p, n = group_counts(q, y, v, len(c))
    keep = p*n > 0
    learner_score = rank_auc(u, y, s, np.ones(len(y)), len(w))
    item_score = rank_auc(q, y, s, v, len(c))

    def mean(x, mass):
        ok = np.isfinite(x) & (mass > 0)
        return float(100*ratio(x[ok] @ mass[ok], mass[ok].sum()))

    def pool(mask):
        return float(100*rank_auc(np.zeros(len(y), dtype=int), y, s, v*mask, 1)[0])

    return dict(P=pool(1), PL=pool(lmask[u]), W=mean(learner_score, w*a*b),
                L=mean(learner_score, w), PI=pool(keep[q]), I=mean(item_score, p+n),
                D=mean(item_score, (p+n)*dense), PI0=pool(orig[q]),
                J=mean(item_score, np.ones(len(c))), Q=mean(item_score, p*n))


def paired(first, other):
    """Each argument is a list of fold dictionaries from one_fit."""
    if not first or len(first) != len(other):
        raise ValueError("unpaired folds")
    d = {k: float(np.mean([x[k]-y[k] for x, y in zip(first, other)]))
         for k in first[0]}
    for x, y in (("PL", "P"), ("W", "PL"), ("L", "W"), ("L", "P"),
                 ("PI", "P"), ("I", "PI"), ("I", "P"), ("D", "I"), ("PI", "PI0")):
        d[x+"-"+y] = d[x]-d[y]
    return d


def brute(y, s, u, i, w):
    """Small-fixture oracle using explicit positive-negative comparisons."""
    rows = list(range(len(y)))
    def units(g):
        return {a: [j for j in rows if g[j] == a] for a in set(g)}
    def auc(r, m):
        vals = [(m[j]*m[k], (1 if s[j] > s[k] else .5 if s[j] == s[k] else 0))
                for j in r for k in r if y[j] == 1 and y[k] == 0]
        z = sum(a for a, _ in vals)
        return (sum(a*b for a, b in vals)/z if z else np.nan), z
    def avg(x):
        z = sum(b for a, b in x if b)
        return 100*sum(a*b for a, b in x if b)/z if z else np.nan
    l, t = units(u), units(i)
    v, one = [w[j] for j in u], [1]*len(y)
    full = {a: auc(r, one) for a, r in l.items()}
    draw = {a: auc(r, v) for a, r in t.items()}
    dense = {a for a, r in t.items() if len(r) >= 10 and all(
        len({u[j] for j in r if y[j] == z}) >= 2 for z in (0, 1))}
    ok = {a for a, r in t.items() if auc(r, one)[1]}
    def pooled(r):
        return 100*auc(r, v)[0]
    def by_item(kind):
        values = []
        for a, (z, pairs) in draw.items():
            if not pairs or (kind == 'D' and a not in dense):
                continue
            mass = 1 if kind == 'J' else pairs if kind == 'Q' else sum(v[j] for j in t[a])
            values.append((z, mass))
        return avg(values)
    return dict(P=pooled(rows), PL=pooled([j for j in rows if full[u[j]][1]]),
                W=avg([(a, w[k]*b) for k, (a, b) in full.items()]),
                L=avg([(a, w[k]) for k, (a, b) in full.items() if b]),
                PI=pooled([j for j in rows if draw[i[j]][1]]),
                PI0=pooled([j for j in rows if i[j] in ok]),
                **{x: by_item(x) for x in ('I', 'J', 'D', 'Q')})


def self_test():
    y = np.array([1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1])
    u = np.array([0, 0, 0, 1, 1, 1, 1, 2, 3, 2, 3, 4, 1, 0, 4, 4, 5])
    i = np.array([7]*10+[9, 9, 9, 8, 6, 6, 5])
    s = np.array([3, 3, 0, 0, 2, 2, 1, 0, 3, 2, 2, 1, 3, 2, 4, 0, 3])
    checked = 0
    for w in ([1]*7, [0]*7, [3, 1, 0, 1, 0, 0, 2], [0, 0, 0, 2, 1, 2, 2],
              [1, 1, 1, 1, 0, 1, 1], [1, 0, 0, 0, 0, 0, 0]):
        for score in (s, -s, s*0):
            result = one_fit(y, score, u, i, w)
            oracle = brute(y.tolist(), score.tolist(), u.tolist(), i.tolist(), w)
            assert set(result) == set(oracle)
            for key, x in result.items():
                np.testing.assert_allclose(x, oracle[key], atol=1e-11, rtol=0, equal_nan=True)
                checked += 1
    r = one_fit(y, s, u, i, np.ones(7))
    t = one_fit(y, -s, u, i, np.ones(7))
    d = paired([r, r], [t, t])
    assert abs(d['PL-P']+d['W-PL']+d['L-W']-d['L-P']) < 1e-10
    assert abs(d['PI-P']+d['I-PI']-d['I-P']) < 1e-10
    assert abs(d['PI-PI0']) < 1e-10
    p, n = np.array([1., 2., 1.]), np.array([1., 2., 0.])
    assert coverage(p, n) == dict(scored=3, eligible=2, events=7, retained=6,
                                 all_pairs=12, subset_pairs=9, within_pairs=5)
    for bad in ([-1]*7, [.5]*7, [1]*2):
        try:
            one_fit(y, s, u, i, bad)
        except ValueError:
            continue
        raise AssertionError("invalid weights accepted")
    print("Synthetic ranking checks passed", checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", required=True, action="store_true")
    parser.parse_args()
    self_test()
