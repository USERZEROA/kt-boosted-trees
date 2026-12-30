"""Partition tree-minus-comparator AUC contrasts in percentage points.

Use integer pair counts and unrounded decimal strings or Fractions. Ties
receive half credit. Only compare contrasts from the same fold and the
same two fits. No data files or external packages are needed for the test.
"""
import argparse
from fractions import Fraction as F
from itertools import product

LIMIT = F(100)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def point(value):
    if value is None:
        return None
    check(type(value) in (int, str, F), "supply exact text or rational values")
    number = F(value)
    check(abs(number) <= LIMIT, "contrast outside the AUC scale")
    return number


def counts(*values):
    check(all(type(v) is int and v >= 0 for v in values),
          "expected nonnegative integer pair counts")


def partition(total, same, pooled, within):
    """Separate contributions, conditional contrasts and algebraic bounds.

    A missing conditional contrast on an empty stratum has zero contribution
    to a nonempty parent. A missing parent has no defined contributions.
    """
    counts(total, same)
    check(same <= total, "too many same-learner pairs")
    pooled, within = map(point, (pooled, within))
    check(same or within is None, "within contrast on empty support")
    check(total or pooled is None, "pooled contrast on empty support")
    cross = total - same
    keys = ("share", "same_part", "cross_part", "between",
            "cross_low", "cross_high", "between_low", "between_high")
    result = dict.fromkeys(keys)
    result.update(total=total, same=same, cross=cross, pooled=pooled, within=within)
    if not total:
        return result
    q = result["share"] = F(same, total)
    if not cross:
        if pooled is not None and within is not None:
            check(pooled == within, "inconsistent all-within contrast")
        result["same_part"] = pooled if pooled is not None else within
        result["cross_part"] = F(0)
        return result
    if not same:
        result["same_part"] = F(0)
    elif within is not None:
        result["same_part"] = q * within
    if pooled is not None and result["same_part"] is not None:
        result["cross_part"] = pooled - result["same_part"]
        result["between"] = point(result["cross_part"] / (1 - q))
        check(total * pooled == same * (within or 0) + cross * result["between"],
              "pair-mass identity")
    elif pooled is not None:
        lo = max(-LIMIT * (1 - q), pooled - LIMIT * q)
        hi = min(LIMIT * (1 - q), pooled + LIMIT * q)
        check(lo <= hi, "empty range")
        result.update(cross_low=lo, cross_high=hi,
                      between_low=lo / (1 - q), between_high=hi / (1 - q))
    return result


def decompose(total, eligible, same, pooled, selected, within):
    """Use the same within-learner pairs in both pools.

    The additional terms use the full denominator. The outside stratum
    includes every pair with at least one learner lacking an outcome class.
    """
    counts(total, eligible, same)
    check(same <= eligible <= total and bool(eligible) == bool(same),
          "incompatible eligible counts")
    full = partition(total, same, pooled, within)
    kept = partition(eligible, same, selected, within)
    outer = partition(total, eligible, pooled, selected)
    nested = dict(eligible_part=outer["same_part"], outside=total - eligible,
                  outside_part=outer["cross_part"], outside_delta=outer["between"],
                  eligible_cross_part=None)
    if total and kept["cross_part"] is not None:
        nested["eligible_cross_part"] = F(eligible, total) * kept["cross_part"]
    if total and not eligible:
        nested["eligible_cross_part"] = F(0)
    terms = full["same_part"], nested["eligible_cross_part"], nested["outside_part"]
    if pooled is not None and None not in terms:
        check(sum(terms) == full["pooled"], "nested identity")
    return full, kept, nested


def mean_complete(values):
    """Equal fold mean, propagating missing values."""
    seq = tuple(values)
    if not seq or None in seq:
        return None
    return sum(seq, F(0)) / len(seq)


def same_weights(triples):
    """When true, constant coefficients commute with equal fold means."""
    def ratios(t):
        d, e, s = t
        counts(d, e, s)
        check(s <= e <= d and bool(e) == bool(s), "incompatible counts")
        return (F(e, d) if d else None, F(s, d) if d else None,
                F(s, e) if e else None)
    return len({ratios(t) for t in triples}) == 1


def average_folds(rows, order):
    """Rows are keyed by fold, with one comparator and one fit version."""
    order = tuple(order)
    check(order and len(set(order)) == len(order), "invalid fold list")
    check(set(rows) == set(order), "missing or unexpected fold")
    parts = [decompose(*rows[f]) for f in order]
    return tuple({k: mean_complete(part[k] for part in panel) for k in panel[0]}
                 for panel in zip(*parts))


def self_test():
    # Exhaustively vary synthetic labels. Compute signed concordance
    # directly on each pair before comparing with the aggregate formula.
    learner = (0, 0, 1, 1, 1, 2)
    a, b = (2, 1, 1, 3, 0, 1), (0, 1, 2, 2, 1, 1)
    def sign(v):
        return (v > 0) - (v < 0)
    for y in product((0, 1), repeat=len(learner)):
        both = {u for u in set(learner)
                if len({v for w, v in zip(learner, y) if w == u}) == 2}
        pairs = [(i, j) for i, v in enumerate(y) if v
                 for j, w in enumerate(y) if not w]
        sel = [(i, j) for i, j in pairs if learner[i] in both and learner[j] in both]
        same = [(i, j) for i, j in pairs if learner[i] == learner[j]]
        for left, right in ((a, b), (b, a), (a, a)):
            def direct(ps, denominator=None):
                d = len(ps) if denominator is None else denominator
                if not d:
                    return None
                return F(50 * sum(sign(left[i] - left[j]) - sign(right[i] - right[j])
                                  for i, j in ps), d)
            full, kept, extra = decompose(len(pairs), len(sel), len(same),
                                          direct(pairs), direct(sel), direct(same))
            for ps, audit in ((pairs, full), (sel, kept)):
                cross = [p for p in ps if p not in same]
                check(audit["same_part"] == direct(same, len(ps)), "direct same")
                check(audit["cross_part"] == direct(cross, len(ps)), "direct cross")
                check(audit["between"] == direct(cross), "direct conditional")
            rest = [p for p in pairs if p not in sel]
            check(extra["outside_delta"] == direct(rest), "outside conditional")
            check(extra["outside_part"] == direct(rest, len(pairs)), "outside part")
            check(extra["eligible_cross_part"] ==
                  direct([p for p in sel if p not in same], len(pairs)), "retained cross")
    check(partition(1, 1, -5, -5)["between"] is None, "no cross pairs")
    check(partition(5, 0, -1, None)["between"] == -1, "no same pairs")
    check(partition(10**18, 1, "1e-13", -90)["same_part"] == F(-90, 10**18),
          "sparse mass")
    check(partition(100, 99, 1, 0)["between"] == 100, "one cross pair")
    interval = partition(100, 1, -99, None)
    check((interval["between_low"], interval["between_high"]) ==
          (-100, F(-9800, 99)), "bounded missing contrast")
    folds = {0: (100, 25, 5, 10, 8, 30), 1: (100, 50, 25, 10, 8, -30)}
    full, _, _ = average_folds(folds, [0, 1])
    check(full["same_part"] == -3 and full["cross_part"] == 13, "fold order")
    check(not same_weights([r[:3] for r in folds.values()]), "varying weights")
    check(same_weights([(100, 25, 5), (200, 50, 10)]), "constant weights")
    check(mean_complete([F(0), None]) is None, "missing fold")
    for reject in (lambda: partition(0, 0, 1, None),
                   lambda: partition(8, 4, 80, -80),
                   lambda: partition(3, 0, 0, 0),
                   lambda: partition(1, 1, -1, 1),
                   lambda: partition(3, 4, 0, 0),
                   lambda: partition(4, 1, 0.1, 0),
                   lambda: decompose(4, 1, 0, 0, None, None),
                   lambda: decompose(4, 2, 1, 0, -90, 70),
                   lambda: average_folds(folds, [0, 0]),
                   lambda: average_folds(folds, [0, 1, 2])):
        try:
            reject()
        except ValueError:
            continue
        raise AssertionError("invalid input passed")
    print("Synthetic pair, fold and boundary checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()
