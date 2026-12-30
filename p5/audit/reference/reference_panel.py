"""Audit paired comparisons using aggregate resamples. Run --self-test.

Each side of compare() is a (fold points, fold by replicate AUC) tuple.
The resampled fold indices are replicate by fold. All three arrays should
come from a common, authenticated draw plan. For a panel use max_item on
the raw comparison probabilities. Use replace() separately for each family
and missing-draw treatment, retaining all unchanged benchmarks. Inputs and
outputs stay in memory. This module does not select opponents or fit models.
"""
import argparse
import numpy as np


def check(test):
    if not test:
        raise ValueError("invalid paired design or family")


def tails(d, direction, alpha):
    d = np.asarray(d, float)
    check(d.ndim == 1 and len(d) and 0 < alpha < 1)
    check(direction in ("greater", "less", "different"))
    z = d[np.isfinite(d)]
    k = [int((z <= 0).sum()), int((z >= 0).sum())]
    out = {"valid": len(z), "tails": k}
    out["ci"] = np.quantile(z, [alpha/2, 1-alpha/2]).tolist() if len(z) else None
    for key, denom in (("drop", len(z)), ("unfav", len(d))):
        probs = [(1+t+denom-len(z))/(1+denom) for t in k]
        out[key] = dict(greater=probs[0], less=probs[1],
                        different=min(1., 2*min(probs)))[direction] if denom else None
    return out


def compare(left, right, indices, direction, alpha):
    x, y = (np.asarray(side[1], float) for side in (left, right))
    a, b = (np.asarray(side[0], float) for side in (left, right))
    j = np.asarray(indices)
    check(x.shape == y.shape == j.T.shape and x.ndim == 2 and x.size)
    check(j.dtype.kind in "iu" and j.min() >= 0 and j.max() < len(a))
    check(a.shape == b.shape == (len(x),) and np.isfinite(a+b).all())
    def sample(v):
        return np.take_along_axis(v.T, j, axis=1).mean(axis=1)
    return {"fixed": dict(point=float((a-b).mean()),
                          **tails((x-y).mean(axis=0), direction, alpha)),
            "two": dict(point=float(a.mean()-b.mean()),
                        **tails(sample(x)-sample(y), direction, alpha))}


def max_item(parts):
    """Each component holds an unadjusted probability and a direction flag."""
    pairs = list(parts)
    if not pairs or any(x is None for x, _ in pairs):
        return 1., False
    check(all(0 <= x <= 1 for x, _ in pairs))
    return max(x for x, _ in pairs), all(flag for _, flag in pairs)


def replace(original, changes, alpha):
    """Reorder and adjust the full family after explicit key substitutions."""
    check(original and changes and set(changes) <= set(original) and 0 < alpha < 1)
    tests = {**original, **changes}
    ps = {k: 1. if p is None else float(p) for k, (p, _) in tests.items()}
    check(all(0 <= p <= 1 for p in ps.values()))
    labels = sorted(ps, key=ps.get)
    step = np.asarray([ps[q] for q in labels])*np.arange(len(ps), 0, -1)
    adj = dict(zip(labels, np.minimum(1., np.maximum.accumulate(step)).tolist()))
    return adj, {k for k in adj if adj[k] <= alpha and tests[k][1]}


def self_test():
    a = (np.array([.6, .9]), np.array([[.5, .875, .625], [.75, .125, .875]]))
    b = (np.array([.5, .5]), np.full((2, 3), .5))
    j = np.array([[0, 0], [1, 1], [0, 1]])
    t = compare(a, b, j, "greater", .1)
    check(t["fixed"]["tails"] == [1, 3] and t["two"]["tails"] == [2, 2])
    z = tails([.5, np.nan, -.1], "greater", .1)
    check(z["drop"] == 2/3 and z["unfav"] == .75)
    p = {"a": (.01, True), "b": (.04, True)}
    adj, passed = replace(p, {"a": max_item([(.02, True), (.6, True)])}, .05)
    check(not passed and adj["b"] == .08 and p["a"][0] == .01)
    check(max_item([(.01, True), (None, False)]) == (1., False))
    try:
        replace(p, {"absent": (.4, True)}, .05)
    except ValueError:
        print("PASS: fold selection, ties, undefined draws, joint tests and family order")
        return
    raise RuntimeError("unexpected replacement accepted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()

