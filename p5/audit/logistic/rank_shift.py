"""Check ordered exports and decompose the scored AUC difference.

python -I -B rank_shift.py --self-test
python -I -B rank_shift.py --input FILE

FILE has one tab-separated record for each position of two synchronized
exports. The canonical label and membership bit must be supplied by the
authorized evaluator. Use local opaque position numbers. This calculation
does not certify the evaluator's universe or the origin of a fit. Only
aggregate statistics are printed.
"""
import argparse
import csv
import itertools
import json
import math

FIELDS = "position label scored left_position left_label left right_position right_label right".split()


def ranking(scores):
    ordered = sorted(scores)
    c = ties = pos = neg = 0
    for _, group in itertools.groupby(ordered, key=lambda r: r[0]):
        u = v = 0
        for _, y in group:
            u += y
            v += 1 - y
        c += u * neg
        ties += u * v
        pos += u
        neg += v
    if not (pos and neg):
        raise ValueError("both labels are required")
    return c, ties, pos * neg


def review(rows):
    seen = set()
    l, r = [], []
    counts = [0, 0]
    changed = [0, 0]
    maxima = [None, None]
    totals = [0., 0.]
    for row in rows:
        i, y, used, j, a, x, k, b, z = row
        if i != j or i != k or y != a or y != b or i < 0 or i in seen:
            raise ValueError("different or repeated coordinates or labels")
        if y not in (0, 1) or used not in (0, 1) or not (0 <= x <= 1 and 0 <= z <= 1):
            raise ValueError("invalid label, mask or probability")
        seen.add(i)
        if used:
            l.append((x, y))
            r.append((z, y))
        d = abs(x - z)
        counts[used] += 1
        totals[used] += d
        changed[used] += int(d > 0)
        maxima[used] = max(d, maxima[used] or 0.)
    p, q, n = ranking(l)
    s, t, m = ranking(r)
    if n != m:
        raise ValueError("different denominators")
    out = dict(pairs=n, concordant_change=p-s, tie_change=q-t,
               difference_points=100 * (2*(p-s) + q-t) / (2*n))
    for i, name in enumerate(("outside", "inside")):
        out[name] = dict(size=counts[i], changed=changed[i], maximum=maxima[i],
                         mean=totals[i] / counts[i] if counts[i] else None)
    return out


def read(src):
    rd = csv.reader(src, delimiter="\t")
    if next(rd, None) != FIELDS:
        raise ValueError("check header")
    for row in rd:
        yield tuple((float if i in (5, 8) else int)(x) for i, x in enumerate(row))


def self_test():
    import io
    def toy(i, y, used, l, r):
        return (i, y, used, i, y, l, i, y, r)
    g = [toy(0, 0, 1, .1, .6), toy(1, 1, 1, .1, .4), toy(2, 1, 1, .7, .7),
         toy(3, 0, 0, 0., 1.)]
    text = "\t".join(FIELDS) + "\n" + "".join("\t".join(map(str, row)) + "\n" for row in g)
    a = review(read(io.StringIO(text)))
    assert a["pairs"] == 2 and a["tie_change"] == 1 and a["difference_points"] == 25.
    assert a["inside"]["maximum"] == .5 and a["outside"]["maximum"] == 1.
    assert review(g[:-1])["outside"]["maximum"] is None
    for bad in (g + g[:1], g[:1], [g[0][:5] + (math.nan,) + g[0][6:]] + g[1:],
                [g[0][:6] + (7,) + g[0][7:]] + g[1:]):
        try:
            review(bad)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    return {"self_test": "passed"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--input", metavar="FILE")
    a = p.parse_args()
    if a.self_test:
        result = self_test()
    else:
        with open(a.input, encoding="utf-8", newline="") as f:
            result = review(read(f))
    print(json.dumps(result, allow_nan=False, sort_keys=True))

