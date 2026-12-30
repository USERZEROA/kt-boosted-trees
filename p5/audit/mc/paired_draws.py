"""Post hoc paired learner and fold resampling.

From this directory run python -I -B paired_draws.py --self-test with NumPy.
This portable implementation groups tied scores, counts weighted pairs
and checks them against direct enumeration. It replaces a compiled counting
kernel used in the audit. It has no stored study inputs, uses no external
libraries beyond NumPy and is intended for independent small-case checks.
The weights and resampled folds are shared by the two members of a contrast.
"""
import argparse
import numpy as np


def random_blocks(index, size=49999):
    """Return an iterator factory. One call to the factory per benchmark."""
    if not 0 <= index < 8 or size != 49999:
        raise ValueError("unexpected sensitivity design")
    def blocks(learners):
        rng = np.random.default_rng(np.random.SeedSequence([2026, 5, 15, 16, size, index]))
        prob = np.full(learners, 1.0/learners)
        for offset in range(0, size, 512):
            b = min(512, size-offset)
            yield rng.multinomial(learners, prob, size=b).astype(np.int32), rng.integers(0, 5, (b, 5))
    return blocks


def prepare(scores, labels, ids, learners):
    scores, labels, ids = map(np.asarray, (scores, labels, ids))
    if (not (scores.shape == labels.shape == ids.shape) or scores.ndim != 1
            or not 0 < len(scores) < 2**31 or not np.isfinite(scores).all()
            or ids.dtype.kind not in "iu" or not 0 < learners < 2**31
            or ids.min() < 0 or ids.max() >= learners or not np.isin(labels, [0, 1]).all()):
        raise ValueError("invalid inputs")
    order = np.argsort(scores, kind="mergesort")
    codes = ((ids.astype(np.int64)+1)*np.where(labels == 1, 1, -1))[order]
    s = scores[order]
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])+1
    return ends.astype(np.int32), codes.astype(np.int32)


def evaluate(packed, weights):
    """Compute an AUC in points for each draw, allowing missing classes."""
    ends, codes = packed
    w = np.asarray(weights)
    if (w.ndim != 2 or not 0 < w.shape[0] < 2**31 or not 0 < w.shape[1] < 2**31
            or w.dtype.kind not in "iu" or w.min() < 0 or w.max() >= 2**31
            or not (codes.ndim == ends.ndim == 1 and codes.size and ends.size)
            or len(codes) >= 2**31 or codes.dtype != np.int32 or ends.dtype != np.int32
            or ends[-1] != len(codes) or ends[0] <= 0 or np.any(ends[1:] <= ends[:-1])
            or np.any(codes == 0) or codes.min() < -w.shape[1] or codes.max() > w.shape[1]):
        raise ValueError("invalid packed arrays")
    starts = np.r_[0, ends[:-1]]
    indices = np.abs(codes) - 1
    positive = codes > 0
    out = np.full(len(w), np.nan)
    for i, row in enumerate(w):
        mass = row[indices].astype(np.float64)
        up = np.add.reduceat(np.where(positive, mass, 0.), starts)
        down = np.add.reduceat(np.where(positive, 0., mass), starts)
        denom = up.sum() * down.sum()
        if denom:
            num = np.sum(up * (np.cumsum(down) - .5 * down))
            out[i] = 100. * (num / denom)
    return out


def contrasts(left, right, fold_indices):
    """Each score matrix has five rows and one column per paired draw."""
    a, b, f = map(np.asarray, (left, right, fold_indices))
    if (a.shape != b.shape or a.ndim != 2 or a.shape[0] != 5
            or f.shape != (a.shape[1], 5) or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= 5):
        raise ValueError("invalid five-fold arrays")
    def sampled(x):
        s = np.zeros(a.shape[1])
        for row in f.T:
            s += x[row, np.arange(len(row))]
        return s/5
    return {"fixed":(a-b).mean(axis=0), "two":sampled(a)-sampled(b)}


def self_test():
    scores = np.array([.2, .2, .1, .9, .8, .9])
    y = np.array([1, 0, 0, 1, 1, 0])
    ids = np.array([0, 1, 1, 2, 2, 3])
    e, c = prepare(scores, y, ids, 4)
    assert list(e) == [1, 3, 4, 6] and list(c) == [-2, 1, -2, 3, 3, -4]
    w, f = next(random_blocks(0)(4))
    assert (w.sum(1) == 4).all() and f.shape == (512, 5)
    x = np.arange(35).reshape(5, 7).astype(float)
    h = contrasts(x, -x, f[:7])
    np.testing.assert_allclose(h["fixed"], 2*x.mean(0))
    np.testing.assert_allclose(h["two"], [2*x[f[i], i].mean() for i in range(7)])
    z = evaluate((e, c), w[:67])
    for p, row in zip(z, w[:67]):
        masses = row[ids]
        denom = masses[y == 1].sum()*masses[y == 0].sum()
        num = sum(masses[i]*masses[j]*float((scores[i] > scores[j])+0.5*(scores[i] == scores[j]))
                  for i in range(len(y)) for j in range(len(y)) if y[i] == 1 and y[j] == 0)
        if denom:
            assert abs(p-100*num/denom) < 1e-12
        else:
            assert np.isnan(p)
    assert np.isnan(evaluate((e, c), np.zeros((1, 4), np.int32))[0])
    try:
        evaluate((e, c), -w[:3])
    except ValueError:
        pass
    else:
        raise AssertionError("negative weights")
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()
