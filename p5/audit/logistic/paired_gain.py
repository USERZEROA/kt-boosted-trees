"""Paired conditional gains from aggregate fold AUCs (percentage points).

Usage: python -I -B paired_gain.py --self-test
       python -I -B paired_gain.py --input FILE [--envelope]

The optional envelope enumerates all choices of the two references on
folds with distinguishable trajectories, then readjusts each family.
Runtime grows exponentially in the number of such folds.

FILE is a tab-separated table. One row per benchmark, replicate and fold.
Use benchmark aliases without any participant information. Draw zero is
the point estimate. Other draws use synchronized learner multiplicities
for all five models, including both unaugmented references. In row f,
'pick' is the index drawn for slot f in the resampled-fold analysis.
Use 'nan' for a single-class draw. All folds of each fit must be present.
No predictions, keys or learner identifiers are required.
"""
import argparse
import csv
import json
import math

FIELDS = "site draw fold pick default factorial augmented tree tree_augmented".split()
PAIRS = ("logistic", "tree", "interaction", "base_gap", "augmented_gap", "shift")
N_FOLDS = 5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def holm(raw):
    """Step-down adjustment with the complete denominator."""
    clean = {k: (1.0 if x is None else x) for k, x in raw.items()}
    require(all(0 <= x <= 1 for x in clean.values()), "invalid tail probability")
    adj, running = {}, 0.0
    for i, k in enumerate(sorted(clean, key=lambda v: (clean[v], v))):
        running = max(running, min(1.0, (len(clean) - i) * clean[k]))
        adj[k] = running
    return adj


def quantile(a, f):
    loc = (len(a) - 1) * f
    lo = int(loc)
    return a[lo] + (loc - lo) * (a[min(lo + 1, len(a) - 1)] - a[lo])


def tails(v, adverse):
    """Both directions count ties against the proposed improvement."""
    ok = sorted(x for x in v if math.isfinite(x))
    n, missing = len(ok), len(v) - len(ok)
    fail = missing if adverse else 0
    def side(k):
        return (1 + k + fail) / (1 + n + fail) if n else 1.0
    low = sum(x <= 0 for x in ok)
    high = sum(x >= 0 for x in ok)
    pos, neg = side(low), side(high)
    return dict(valid=n, undefined=missing, le=low, ge=high,
                interval=[quantile(ok, g) for g in (.025, .975)] if n else None,
                positive=pos, negative=neg, raw=min(1.0, 2 * min(pos, neg)))


def contrast(folds, resample, use_default):
    """Subtract within folds for fixed fits. Resample whole arms in lockstep."""
    require(len(folds) == N_FOLDS, "incomplete fold set")
    selected = [folds[r[0]] for r in folds] if resample else folds
    b, l, p, t, q = zip(*(x[1:] for x in selected))
    ref = b if use_default else l
    def delta(a, z):
        if resample:
            return sum(a) / len(a) - sum(z) / len(z)
        return sum(x - y for x, y in zip(a, z)) / len(a)
    g, h = delta(p, ref), delta(q, t)
    return (g, h, h - g, delta(t, ref), delta(q, p), delta(l, b))


def read_blocks(stream, draws=2000, sites=8):
    rd = csv.DictReader(stream, delimiter="\t")
    require(rd.fieldnames == FIELDS, "check header and field order")
    blocks = {}
    for r in rd:
        require(None not in r and None not in r.values(), "invalid row width")
        s = r["site"]
        require(s and s.isascii() and s.replace("_", "").isalnum(), "invalid alias")
        j, k, pick = (int(r[x]) for x in FIELDS[1:4])
        require(0 <= j <= draws and 0 <= k < N_FOLDS and 0 <= pick < N_FOLDS,
                "invalid draw or fold")
        require(j or k == pick, "point folds must be in order")
        vals = tuple(float(r[x]) for x in FIELDS[4:])
        require(all(0 <= x <= 100 or (j > 0 and math.isnan(x)) for x in vals),
                "invalid AUC in points")
        require(len({math.isnan(x) for x in vals}) == 1, "models have different support")
        row = blocks.setdefault(s, {}).setdefault(j, {})
        require(k not in row, "duplicate fold")
        row[k] = (pick,) + vals
    require(len(blocks) == sites, "incomplete benchmark family")
    for by_draw in blocks.values():
        require(len(by_draw) == draws + 1, "incomplete draw set")
        for j, rows in by_draw.items():
            require(len(rows) == N_FOLDS, "incomplete fold set")
            by_draw[j] = [rows[k] for k in range(N_FOLDS)]
    return blocks


def report(blocks):
    rows = []
    for ref in ("factorial", "default"):
        for method in ("fixed", "resampled"):
            for site, units in blocks.items():
                columns = list(zip(*(contrast(units[j], method == "resampled",
                                              ref == "default") for j in range(len(units)))))
                for rule in ("drop", "adverse"):
                    meta = dict(reference=ref, method=method, site=site, undefined_rule=rule)
                    tests = {}
                    for name, values in zip(PAIRS, columns):
                        t = tails(values[1:], rule == "adverse")
                        tests[name] = t
                        rows.append(dict(**meta, test=name, effect=values[0], **t))
                    joint = max(tests[a]["positive"] for a in PAIRS[:2])
                    rows.append(dict(**meta, test="joint", effect=None, raw=joint,
                                     both_positive=columns[0][0] > 0 and columns[1][0] > 0))
    families = {}
    for r in rows:
        key = tuple(r[x] for x in ("reference", "method", "undefined_rule", "test"))
        families.setdefault(key, {})[r["site"]] = r
    for family in families.values():
        adj = holm({s: r["raw"] for s, r in family.items()})
        for s, r in family.items():
            r["holm"] = adj[s]
            r["passed"] = adj[s] <= .05 and r.get("both_positive", True)
    return rows



def assignments(blocks):
    """All distinct choices by fold from supplied paired AUC trajectories."""
    import itertools
    trials = {}
    for s, data in blocks.items():
        varying = [k for k in range(N_FOLDS)
                   if any(row[k][1] != row[k][2] and not math.isnan(row[k][1])
                          for row in data.values())]
        opts = []
        for bits in itertools.product((False, True), repeat=len(varying)):
            replace = {k for k, use in zip(varying, bits) if use}
            local = {}
            for j, row in data.items():
                local[j] = [(f, b, b if i in replace else l, p, t, q)
                            for i, (f, b, l, p, t, q) in enumerate(row)]
            tests = {}
            for r in report({s: local}):
                if r["reference"] != "factorial" or r["test"] == "shift":
                    continue
                key = (r["test"], r["method"], r["undefined_rule"])
                tests[key] = (r["raw"], r.get("both_positive", True), r["effect"])
            opts.append(tests)
        trials[s] = opts
    sites = list(trials)
    total = math.prod(len(x) for x in trials.values())
    result = []
    for test, method, rule in trials[sites[0]][0]:
        key = (test, method, rule)
        limits = {s: [1., 0., True, False] for s in sites}
        low_count, high_count = len(sites), 0
        for combination in itertools.product(*(trials[s] for s in sites)):
            chosen = {s: r[key] for s, r in zip(sites, combination)}
            adj = holm({s: chosen[s][0] for s in sites})
            passed = 0
            for s, p in adj.items():
                ok = chosen[s][1] and p <= .05
                mn, mx, all_, ever = limits[s]
                limits[s] = [min(mn, p), max(mx, p), all_ and ok, ever or ok]
                passed += int(ok)
            low_count, high_count = min(low_count, passed), max(high_count, passed)
        for s in sites:
            mn, mx, all_, ever = limits[s]
            effects = [r[key][2] for r in trials[s] if r[key][2] is not None]
            result.append(dict(site=s, test=test, method=method, undefined_rule=rule,
                               assignments=total, holm_min=mn, holm_max=mx,
                               always=all_, ever=ever, min_count=low_count, max_count=high_count,
                               effect_min=min(effects, default=None), effect_max=max(effects, default=None)))
    return result

def self_test():
    import io
    require(holm({"a": .03, "b": None, "c": .02}) == {"c": .06, "a": .06, "b": 1},
            "Holm denominator")
    vec = [math.nan, 1., 2., 3., 0.]
    require(tails(vec, False)["positive"] == 2 / 5 and
            tails(vec, True)["positive"] == 3 / 6, "undefined or tied draws")
    header = "\t".join(FIELDS) + "\n"
    toy = [f"{s}\t{j}\t{k}\t{k if j == 0 else 0}\t{50+k}\t52\t55\t50\t51\n"
           for s in ("u", "v") for j in range(4) for k in range(N_FOLDS)]
    data = read_blocks(io.StringIO(header + "".join(toy)), 3, 2)
    result = report(data)
    require(len(result) == 112, "coverage")
    b, l = [contrast(data["u"][1], True, x) for x in (True, False)]
    require(b[0] - l[0] == l[-1] and b[2] - l[2] == -l[-1], "paired identities")
    require(contrast(data["u"][1], False, True)[0] == 3 and b[0] == 5, "fold draws")
    for bad in (toy[:-1], toy + toy[:1], toy[:1] + [toy[1].replace("\t52\t", "\tnan\t")] + toy[2:]):
        try:
            read_blocks(io.StringIO(header + "".join(bad)), 3, 2)
        except ValueError:
            continue
        raise AssertionError("accepted malformed input")
    ranges = assignments(data)
    require(len(ranges) == 48 and all(r["assignments"] == 256 for r in ranges),
            "identical fold must have no effect on the assignment count")
    return {"self_test": "passed"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--input", metavar="FILE")
    parser.add_argument("--envelope", action="store_true")
    args = parser.parse_args()
    if args.envelope and args.self_test:
        parser.error("use --envelope only with --input")
    if args.self_test:
        out = self_test()
    else:
        with open(args.input, encoding="utf-8", newline="") as src:
            out = (assignments if args.envelope else report)(read_blocks(src))
    print(json.dumps(out, allow_nan=False, sort_keys=True))

