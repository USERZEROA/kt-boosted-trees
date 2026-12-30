"""Exact signs of learner-level mean AUC differences across aligned folds.

NumPy only. Run with --self-test for a synthetic check. Call doubled once
per score vector with identical labels and learner codes, then use the sign
of the difference of integer totals over folds for each eligible learner.
Every fold must contain the same outcome pairs for each learner. This
condition is essential because it gives a common denominator. Ties have
half credit. The function returns intermediate values for in-memory use.
Never export learner-level arrays.
"""
import argparse
import numpy as np


def doubled(y, u, scores, size):
    """Count twice the number of concordant pairs, including half ties."""
    y, u, s = map(np.asarray, (y, u, scores))
    if (not len(y) or y.ndim != 1 or y.shape != u.shape or y.shape != s.shape
            or not np.isin(y, [0, 1]).all() or not np.isfinite(s).all()
            or not np.issubdtype(u.dtype, np.integer) or not (u >= 0).all()
            or not (u < size).all() or len(y)**2 > np.iinfo(np.int64).max):
        raise ValueError("invalid aligned arrays")
    y = y.astype(np.int64)
    u = u.astype(np.int64)
    n = np.bincount(u[y == 0], minlength=size)
    before = np.r_[0, np.cumsum(n)[:-1]]
    total = np.zeros(size, np.int64)
    for label_order in (y, -y):
        order = np.lexsort((label_order, s, u))
        learners = u[order]
        below = np.cumsum(1-y[order], dtype=np.int64)-before[learners]
        np.add.at(total, learners, below*y[order])
    return total


def self_test():
    rng = np.random.default_rng(821)
    checks = 0
    for length in (1, 2, 9, 31, 82):
        for _ in range(32):
            y = rng.integers(0, 2, length)
            u = rng.integers(0, 7, length)
            s = rng.integers(-2, 3, length)
            expected = np.zeros(9, np.int64)
            for i in np.flatnonzero(y == 1):
                for j in np.flatnonzero(y == 0):
                    if u[i] == u[j]:
                        expected[u[i]] += int(s[i] > s[j])*2+int(s[i] == s[j])
            np.testing.assert_array_equal(expected, doubled(y, u, s, 9))
            a = doubled(y, u, -s, 9)
            b = doubled(y, u, s*0, 9)
            assert np.array_equal(a+expected, 2*b)
            checks += 1
    y = [0, 0, 1, 1]
    u = [0, 0, 0, 0]
    up = doubled(y, u, [0, 0, 1, 1], 1)
    down = doubled(y, u, [1, 1, 0, 0], 1)
    equal = doubled(y, u, [2, 2, 2, 2], 1)
    assert (up+down-2*equal).item() == 0
    for bad in ([-1, 1, 1, 1], [0., 0., 0., 0.], [0, 0, 0, 1]):
        try:
            doubled(y, bad, y, 1)
        except ValueError:
            continue
        raise AssertionError("invalid learner codes accepted")
    print("Synthetic integer checks passed", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", required=True, action="store_true")
    parser.parse_args()
    self_test()
