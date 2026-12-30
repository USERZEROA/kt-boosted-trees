"""Finite bootstrap precision for a minimum of marginal percentile endpoints.

All ranks are one-based. Counts include ties in the adverse direction.
Bounds condition on iid replicates of fixed fits; opponents may be dependent.
The command-line check uses only small deterministic examples.
"""
import argparse
from fractions import Fraction


def require(ok):
    if not ok:
        raise ValueError("invalid input or failed check")


def cdf(n, k, prob):
    """Exact binomial probability of at most k successes."""
    p = Fraction(prob)
    require(isinstance(n, int) and n > 0 and isinstance(k, int) and 0 <= p <= 1)
    if k < 0 or k >= n or p == 0 or p == 1:
        return Fraction(int(k >= n or (k >= 0 and p == 0)))
    if k > n // 2:
        return 1 - cdf(n, n - k - 1, 1 - p)
    a, d = p.numerator, p.denominator
    b = d - a
    term = total = b ** n
    for j in range(k):
        term = term * (n - j) * a // ((j + 1) * b)
        total += term
    return Fraction(total, d ** n)


def upper(n, cap, error, scale=10**9):
    """Enclose the one-sided exact upper limit given a count ceiling."""
    require(isinstance(n, int) and n > 0 and isinstance(cap, int) and
            0 <= cap <= n and 0 < error < 1 and isinstance(scale, int) and scale > 0)
    if cap == n:
        return Fraction(1), Fraction(1)
    left, right = 0, scale
    while right - left > 1:
        mid = (left + right) // 2
        if cdf(n, cap, Fraction(mid, scale)) > error:
            left = mid
        else:
            right = mid
    return Fraction(left, scale), Fraction(right, scale)


def support(n, level, rank=None):
    """Exact rank or the bounding ranks of linear interpolation."""
    require(isinstance(n, int) and n > 0 and 0 < level < 1)
    if rank is not None:
        require(isinstance(rank, int) and 1 <= rank <= n)
        return rank, rank
    h = 1 + (n - 1) * Fraction(level)
    return h.numerator // h.denominator, -(-h.numerator // h.denominator)


def implications(n, ranks, side):
    """For min endpoint below/above target, cap min upper/max lower counts."""
    lo, hi = ranks
    require(1 <= lo <= hi <= n and side in ("below", "above", "unclear"))
    return n - lo if side == "below" else n, hi - 1 if side == "above" else n


def rank_band(n, level, error):
    """Equal-tail rank envelope; 0 and n+1 denote infinite limits."""
    p = Fraction(level)
    require(isinstance(n, int) and n > 0 and 0 < p < 1 and 0 < error < Fraction(1, 2))
    if p > Fraction(1, 2):
        lo, hi = rank_band(n, 1 - p, error)
        return n + 1 - hi, n + 1 - lo
    lo = 0
    while lo < n and cdf(n, lo, p) <= error:
        lo += 1
    hi = lo + 1
    while hi <= n and 1 - cdf(n, hi - 1, p) > error:
        hi += 1
    return lo, hi


def repeat_lower(n, rank, opponents, limit, side):
    """Lower bound for an independent repeat of the exact-rank comparison."""
    require(1 <= rank <= n and opponents > 0 and 0 <= limit <= 1 and
            side in ("below", "above", "unclear"))
    if side == "below":
        return cdf(n, n - rank, limit)
    if side == "above":
        return max(Fraction(0), 1 - opponents * (1 - cdf(n, rank - 1, limit)))
    return Fraction(0)


def self_test():
    half = Fraction(1, 2)
    require(cdf(4, 1, half) == Fraction(5, 16))
    require(cdf(4, 3, half) == Fraction(15, 16))
    require(cdf(3, -1, 0) == cdf(3, 1, 1) == 0)
    require(cdf(3, 0, 0) == cdf(3, 3, 1) == 1)
    require(upper(2, 0, Fraction(1, 4))[1] == half)
    require(upper(3, 3, half) == (1, 1))
    require(support(6, half) == (3, 4))
    require(support(6, half, 5) == (5, 5))
    require(implications(6, (3, 4), "below") == (3, 6))
    require(implications(6, (3, 4), "above") == (6, 3))
    require(implications(6, (3, 4), "unclear") == (6, 6))
    require(rank_band(4, half, Fraction(1, 16)) == (1, 4))
    require(rank_band(4, half, Fraction(1, 32)) == (0, 5))
    require(repeat_lower(4, 3, 2, half, "below") == Fraction(5, 16))
    require(repeat_lower(4, 4, 2, half, "above") == Fraction(7, 8))
    # Different rivals set the two endpoints; ties count against exclusion.
    rivals = [(-5, -1, 0, 2), (-2, -2, -1, 0)]
    require(min(x[0] for x in rivals) == -5 and min(x[2] for x in rivals) == -1)
    counts = [sum(v >= 0 for v in x) for x in rivals]
    require(min(counts) == implications(4, (3, 3), "below")[0] < max(counts))
    # Interpolation below zero need not put both neighbours below zero.
    x = (-3, -2, 0, 1)
    require(x[1] + x[2] < 0 and sum(v >= 0 for v in x) == 2)
    for bad in (lambda: upper(3, 4, half), lambda: support(4, half, 0),
                lambda: rank_band(4, 1, half), lambda: cdf(4, 2, -1)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    print("Synthetic quantile checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()
