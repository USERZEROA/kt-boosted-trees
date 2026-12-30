"""Fixed-fit comparisons of four ways of weighting correct--incorrect pairs.

Python 3.10+. The offline check uses the standard library only.
    python -I -B rank_units.py --self-test
A separate, optional entry for authorized, locally aligned scores uses NumPy.
    python -I -B rank_units.py --aligned input.npz --index 0
The input must already be authorized and aligned. No downloads or fitting.
Use non-object arrays: label (N binary), group (N integer learner codes starting
at zero in sorted test-frame order), size (scalar number of ALL test learners,
including those without scored events), scores (five folds x four models x N).
Order the models as full tree, Best-LR+, augmented logistic, ablated tree.
Keep events in canonical order. Input validation cannot establish their origin.
Use a second input for a reference substitution. Index is the zero-based
benchmark position in the displayed order. This portable implementation favors
readability over speed. It writes aggregate JSON to stdout. To check the
single Holm family, pass eight such primary outputs in benchmark order to
    python -I -B rank_units.py --family a.json b.json c.json d.json e.json f.json g.json h.json
No panel retesting, candidate search or claim of independent confirmation.
"""
import argparse
import json
import math
from itertools import groupby
from operator import itemgetter

UNITS = ("P", "PL", "W", "L")
STEPS = ((1, 0), (2, 1), (3, 2), (3, 0), (2, 0), (3, 1))
RIVALS = ("B", "U", "A")


def require(condition):
    if not condition:
        raise ValueError("invalid input or failed invariant")


def summarize_draws(point, draws):
    """Linear percentile interpolation after restricting to paired draws."""
    z = sorted(float(x) for x in draws if math.isfinite(x))
    n = len(z)

    def q(prob):
        if not n:
            return None
        i, f = divmod((n - 1) * prob, 1)
        return z[int(i)] * (1 - f) + z[min(n - 1, int(i) + 1)] * f

    return dict(point=float(point) if math.isfinite(point) else None,
                low=q(.025), high=q(.975), valid=n, missing=len(draws) - n,
                left=sum(x <= 0 for x in z), right=sum(x >= 0 for x in z))


def adjust(ps):
    out = [1.] * len(ps)
    m = 0.
    for j, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        require(0 <= ps[i] <= 1)
        m = max(m, ps[i] * (len(ps) - j))
        out[i] = min(1., m)
    return out


def family(rows):
    require(len(rows) == 8)
    tests = []
    for r in rows:
        n, u = r["valid"], r["missing"]
        k = min(r["left"], r["right"])
        require(n + u == 2000 and n >= 0 and u >= 0 and 0 <= k <= n)
        good = n and r["point"] is not None
        tests.append(dict(drop=min(1., 2*(k+1)/(n+1)) if good else 1.,
                          adverse=min(1., 2*(k+u+1)/(n+u+1)) if good else 1.))
    for method in ("drop", "adverse"):
        for t, q in zip(tests, adjust([t[method] for t in tests])):
            t["holm_" + method] = q
    for t, r in zip(tests, rows):
        t["flag"] = bool(r["point"]) and max(t["holm_drop"], t["holm_adverse"]) <= .05
    return tests


def exact_units(y, g, s, w):
    """Reference calculation using doubled concordances to retain ties."""
    require(len(y) == len(g) == len(s) > 0 and all(int(v) == v >= 0 for v in w))
    groups = {}
    for a, b, c in zip(y, g, s):
        require(a in (0, 1) and int(b) == b and 0 <= b < len(w) and 0 <= c <= 1)
        groups.setdefault(int(b), []).append((float(c), int(a), 1))

    def count(records):
        hit = pos = neg = 0
        for _, same in groupby(sorted(records), itemgetter(0)):
            p = n = 0
            for _, a, m in same:
                if a:
                    p += m
                else:
                    n += m
            hit += p * (2 * neg + n)
            neg += n
            pos += p
        return hit, pos * neg

    def rate(h, d):
        return 50. * h / d if d else math.nan

    total, kept = [], []
    hit = pairs = people = 0
    z = []
    for b, entries in groups.items():
        m = int(w[b])
        weighted = [(c, a, m) for c, a, _ in entries]
        total.extend(weighted)
        h, d = count(entries)
        if d:
            kept.extend(weighted)
            people += m
            pairs += m * d
            hit += m * h
            z.append(m * rate(h, d))
    return (rate(*count(total)), rate(*count(kept)), rate(hit, pairs),
            math.fsum(z) / people if people else math.nan)


def weights(size, index):
    import numpy as np
    require(0 <= index < 8 and size > 0)
    rng = np.random.default_rng(np.random.SeedSequence([2026, 5]).spawn(11)[index])
    v = rng.multinomial(size, np.full(size, 1. / size), size=2000)
    return np.vstack([np.ones((1, size), dtype=np.int32), v.astype(np.int32)])


def within(y, u, s, size):
    """Doubled hit counts and pair counts by learner, without any resampling."""
    import numpy as np
    order = np.lexsort((s, u))
    a, b, c = y[order], u[order], s[order]
    first = np.flatnonzero(np.r_[True, (b[1:] != b[:-1]) | (c[1:] != c[:-1])])
    p = np.add.reduceat(a, first)
    n = np.diff(np.r_[first, len(b)]) - p
    ids = b[first]
    span = np.bincount(u, weights=1-y, minlength=size).astype(np.int64)
    pairs = span * (np.bincount(u, minlength=size) - span)
    below = n.cumsum() - n - (span.cumsum() - span)[ids]
    twice = np.zeros(size, np.int64)
    np.add.at(twice, ids, p * (2*below + n))
    require(np.all((0 <= twice) & (twice <= 2*pairs)))
    return twice, pairs


def pooled(y, u, s, w, keep):
    import numpy as np
    order = np.argsort(s, kind="stable")
    a, b, c = y[order], u[order], s[order]
    start = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    out = np.full((len(w), 2), np.nan)
    eligible = keep[b]
    for j, row in enumerate(w):
        m = row[b].astype(np.int64)
        for k, mass in enumerate((m, m * eligible)):
            pos = np.add.reduceat(mass * a, start)
            neg = np.add.reduceat(mass * (1-a), start)
            den = pos.sum() * neg.sum()
            if den:
                out[j, k] = 50. * (pos @ (2*neg.cumsum()-neg)) / den
    return out


def unit_scores(y, u, s, w, engine=pooled):
    import numpy as np
    twice, pairs = within(y, u, s, w.shape[1])
    eligible = pairs > 0
    out = np.full((len(w), 4), np.nan)
    out[:, :2] = engine(y, u, s, w, eligible)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[:, 2] = 50. * (w @ twice) / (w @ pairs)
        out[:, 3] = w[:, eligible] @ (50. * twice[eligible] / pairs[eligible]) / w[:, eligible].sum(1)
    return out


def describe(delta):
    import numpy as np
    out = {}
    for j, k in enumerate((*RIVALS, "U-B")):
        z = delta[:, j] if j < 3 else delta[:, 1] - delta[:, 0]
        cols = {n: z[:, i] for i, n in enumerate(UNITS)}
        for i, h in STEPS:
            cols[UNITS[i]+"-"+UNITS[h]] = z[:, i] - z[:, h]
        np.testing.assert_allclose(cols["PL-P"] + cols["W-PL"] + cols["L-W"],
                                   cols["L-P"], rtol=0, atol=1e-10, equal_nan=True)
        out[k] = {name: summarize_draws(x[0], x[1:]) for name, x in cols.items()}
    return out


def aligned(path, index):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        y, u, size, predictions = (data[k] for k in ("label", "group", "size", "scores"))
    require(y.ndim == 1 and u.shape == y.shape and y.size and np.isin(y, [0, 1]).all())
    require(size.ndim == 0 and int(size) == size and np.isfinite(u).all())
    require(np.all((u >= 0) & (u < int(size)) & (u == np.floor(u))))
    require(predictions.shape == (5, 4, len(y)) and np.all((predictions >= 0) & (predictions <= 1)))
    w = weights(int(size), index)
    parts = []
    for vectors in predictions:
        z = np.stack([unit_scores(y.astype(np.int64), u.astype(np.int64), s, w)
                      for s in vectors], axis=1)
        parts.append(z[:, :1] - z[:, 1:])
    return dict(index=index, comparisons=describe(np.mean(parts, axis=0)))


def self_test():
    y, g = [0, 1, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1, 2]
    s = [.2, .2, .3, .3, .1, .2, .9]
    a = exact_units(y, g, s, [2, 1, 1, 0])
    require(all(math.isclose(x, z) for x, z in zip(a, (35., 18.75, 100/6, 100/3))))
    require(all(math.isnan(x) for x in exact_units(y, g, s, [0, 0, 1])))
    require(exact_units(y, g, [0.] * len(y), [1, 1, 1]) == (50.,)*4)
    v = summarize_draws(0., [1., -1., math.nan, 0.])
    require(v["left"] == v["right"] == 2 and v["missing"] == 1 and math.isclose(v["low"], -.95))
    v = summarize_draws(-1., [-1.] * 2000)
    z = family([v] * 7 + [summarize_draws(math.nan, [math.nan] * 2000)])
    require(z[0]["holm_drop"] == 16/2001 and z[0]["flag"] and not z[7]["flag"])
    require(adjust([.03, .01, .03]) == [.06, .03, .06])
    print("Synthetic ranks, ties, repeated learners, empty draws and Holm checks passed.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--aligned")
    mode.add_argument("--family", nargs=8)
    cli.add_argument("--index", type=int)
    args = cli.parse_args()
    if args.self_test:
        self_test()
    elif args.aligned:
        print(json.dumps(aligned(args.aligned, args.index), allow_nan=False))
    else:
        records = []
        for i, f in enumerate(args.family):
            with open(f, encoding="utf-8") as stream:
                item = json.load(stream)
            require(i == item["index"])
            records.append(item["comparisons"]["U"]["L-P"])
        print(json.dumps(family(records), allow_nan=False))
