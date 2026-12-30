"""Independent arithmetic for paired catalogue comparisons.

The input to paired() is two five-by-draw matrices of fold AUC points,
and the common draw-by-five matrix of resampled folds. Values inside a
column must come from the same resample of all test learners. Supply
the AUC matrices in memory. No predictions or external files are needed
for --self-test. The routines use only the Python standard library.
"""
import math
import sys


def require(ok):
    if not ok:
        raise ValueError("Invalid paired input")


def weighted_auc(score, label, weight):
    """Small reference implementation with half weight for tied ranks."""
    n = len(score)
    require(n == len(label) == len(weight) and n > 0)
    require(all(math.isfinite(v) and 0 <= v <= 1 for v in score))
    require(all(y in (0, 1) for y in label))
    require(all(math.isfinite(w) and w >= 0 for w in weight))
    groups = {}
    for s, y, w in zip(score, label, weight):
        groups.setdefault(s, [0.0, 0.0])[int(y)] += w
    concordant = pos = neg = 0.0
    for s in sorted(groups):
        a, b = groups[s]
        concordant += b * (neg + a * 0.5)
        pos += b
        neg += a
    return 100 * (concordant / (pos * neg)) if pos and neg else math.nan


def average(values):
    # Sequential addition matches the five-place within-draw accumulation.
    acc = 0.0
    for v in values:
        acc += float(v)
    return acc / len(values)


def paired(left, right, selections):
    n = len(selections)
    require(n > 0 and len(left) == len(right) == 5)
    for m in (left, right):
        require(all(len(x) == n for x in m))
    fixed, two = [], []
    for b, take in enumerate(selections):
        require(len(take) == 5 and all(j in range(5) and int(j) == j for j in take))
        x, y = ([float(row[b]) for row in m] for m in (left, right))
        require(all(math.isnan(v) or -1e-12 <= v <= 100 + 1e-12 for v in x + y))
        fixed.append(average([a - z for a, z in zip(x, y)]))
        two.append(average([x[int(j)] for j in take]) - average([y[int(j)] for j in take]))
    return fixed, two


def quantile(sorted_values, probability):
    if not sorted_values:
        return None
    x = (len(sorted_values) - 1) * probability
    i = math.floor(x)
    j = math.ceil(x)
    return sorted_values[i] + (x - i) * (sorted_values[j] - sorted_values[i])


def summarize(draws):
    require(len(draws) > 0 and not any(math.isinf(d) for d in draws))
    v = sorted(float(d) for d in draws if math.isfinite(d))
    n = len(v)
    missing = len(draws) - n
    low = sum(d <= 0 for d in v)
    high = sum(d >= 0 for d in v)

    def probability(add):
        return min(1.0, 2 * ((1 + min(low, high) + add) / (1 + n + add)))

    return dict(valid=n, missing=missing, nonpositive=low, nonnegative=high,
                ci=[quantile(v, q) for q in (0.025, 0.975)],
                drop=probability(0) if n else None, unfav=probability(missing))


def adjust(raw):
    """Holm family. Keep all eight entries, including incomplete ones."""
    require(len(raw) == 8)
    p = {k: 1.0 if v is None else float(v) for k, v in raw.items()}
    require(all(math.isfinite(v) and 0 <= v <= 1 for v in p.values()))
    order = sorted(p, key=lambda k: (p[k], k))
    out = {}
    for i, k in enumerate(order):
        out[k] = min(1.0, max((8 - j) * p[order[j]] for j in range(i + 1)))
    return out


def decisions(drop, unfavorable):
    require(set(drop) == set(unfavorable))
    a, b = adjust(drop), adjust(unfavorable)
    return {k: a[k] <= 0.05 and b[k] <= 0.05 for k in drop}


def self_test():
    assert weighted_auc([0, 0, 1], [0, 1, 1], [2, 1, 3]) == 87.5
    assert math.isnan(weighted_auc([0, 1], [0, 1], [0, 1]))
    m = [[i + 1, 50 + i] for i in range(5)]
    z = [[0, 50] for _ in range(5)]
    take = [[4] * 5, [0] * 5]
    fx, tw = paired(m, z, take)
    assert fx == [3.0, 2.0] and tw == [5.0, 0.0]
    assert paired(z, m, take) == ([-3.0, -2.0], [-5.0, 0.0])
    assert paired(m, m, take) == ([0.0, 0.0], [0.0, 0.0])
    q = summarize([0, 0, 0])
    assert q["nonpositive"] == q["nonnegative"] == 3 and q["drop"] == 1
    assert summarize([math.nan])["drop"] is None
    q = summarize([1, 2, 3, 4, math.nan])
    assert q["drop"] == 0.4 and q["unfav"] == 4 / 6 and q["missing"] == 1
    p = dict(enumerate([0.00625, 0.007, 0.1, 0.1, 0.2, 0.3, 0.4, None]))
    a = adjust(p)
    assert a[0] == a[1] == 0.05 and a[7] == 1
    assert sum(decisions(p, p).values()) == 2
    assert not any(decisions(p, {**p, 0: 1}).values())
    for case in (lambda: paired(m[:-1], z, take),
                 lambda: paired(z, z, [[5] * 5, [1] * 5]),
                 lambda: adjust({1: 0.01}),
                 lambda: adjust({**p, 0: -0.1}),
                 lambda: weighted_auc([0], [1], [-1])):
        try:
            case()
        except ValueError:
            continue
        raise AssertionError("Invalid fixture accepted")
    print("PASS synthetic checks for ties, pairing, undefined draws and adjustment")


if __name__ == "__main__":
    if sys.argv[1:] != ["--self-test"]:
        raise SystemExit("Use --self-test or import the paired functions.")
    self_test()
