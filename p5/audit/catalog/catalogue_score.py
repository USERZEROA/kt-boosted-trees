"""Paired post hoc catalogue contrasts. No dataset or prediction file included.

The evaluate function takes a verified XBench object and a namespace with the
original comparison functions. Use each benchmark's original learner and fold
draws in every stratum. Build strata from complete training-period item sets.
A 'probe' entry denotes the frozen reference, C the new tree, D its paired
refit with all transition columns removed. Run --self-test without data.
"""
import math
import statistics
import sys

OPP = ("akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt", "dtransformer",
       "qdktb", "cokt", "bestlrplus", "iekt")
MODELS = ("C", "D", "probe", *OPP)
STRATA = ("overall", "seen", "unseen", "outside", "validation")
FAMILIES = ("C_all", "D_all", "gain", "cost")
VERSIONS = ("fixed_drop", "fixed_unfav", "two_drop", "two_unfav")
PAIR = {"gain": ("C", "D", "pos"), "cost": ("probe", "C", "two")}


def split_sets(by_fold):
    assert len(by_fold) == 5
    catalogue = set.union(*by_fold)
    fit_sets = [set.union(*(g for j, g in enumerate(by_fold) if j != k)) for k in range(5)]
    return catalogue, fit_sets


def masks(np, x, by_fold, qids):
    catalogue, train = split_sets(by_fold)
    out = np.fromiter((int(q) not in catalogue for q in qids), bool, len(qids))
    unseen = {k: np.fromiter((int(q) not in t for q in qids), bool, len(qids))
              for k, t in enumerate(train)}
    assert all(not np.any(out & ~u) for u in unseen.values())
    m = {"overall": {k: np.ones(len(qids), bool) for k in range(5)},
         "seen": {k: ~v for k, v in unseen.items()}, "unseen": unseen,
         "outside": {k: out for k in range(5)},
         "validation": {k: v & ~out for k, v in unseen.items()}}
    return {s: x.Subset(s, m[s]) for s in STRATA}


def enough(support):
    return len(support) == 5 and all(r["learners"] >= 50 and r["events"] >= 2000
        and r["pos"] > 0 and r["neg"] > 0 for r in support)


def evaluate(xb, x, s, subset):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    assert s in STRATA and xb.B == 2000
    ok, support = x.estimable(xb, subset)
    assert ok == enough(support)
    folds, points, absent = {}, {}, []
    for m in MODELS:
        values = []
        for k in range(5):
            if not xb.exists(m, k):
                values.append(None)
                absent.append([m, k])
                continue
            if not support[k]["pos"] or not support[k]["neg"]:
                values.append(None)
                continue
            mask = subset.mask[k]
            expected = 100 * roc_auc_score(xb.ref[k][1][mask], xb.pvec(m, k)[mask])
            if ok:
                # Cache the identical per-fold draws shared by all contrasts.
                pt = xb.rep(m, k, subset)["pt"]
                assert abs(pt - expected) < 1e-9
            else:
                pt = expected
            values.append(float(pt))
        folds[m] = values
        points[m] = None if None in values else float(np.mean(values))
    eligible = [m for m in OPP if points[m] is not None]
    star = max(eligible, key=points.get) if eligible else None

    def diff(l, r):
        a, b = points[l], points.get(r)
        return None if a is None or b is None else a - b

    panels, pairs, items = {}, {}, {}
    for arm in ("C", "D"):
        f = arm + "_all"
        if ok and points[arm] is not None:
            result = x.iut_x(xb, arm, {m: m for m in OPP}, label=f, subset=subset)
            assert result["strongest"] == star
            for m in eligible:
                assert abs(result["opponents"][m]["D"] - diff(arm, m)) < 1e-9
            items[f] = result.pop("item")
        else:
            result = dict(strongest=star, lead=diff(arm, star), a_auc=points[arm],
                          opponents={m: dict(D=diff(arm, m), auc=points[m]) for m in OPP})
            items[f] = x.item_max([], f)
        panels[arm] = result
    for f, (l, r, direction) in PAIR.items():
        if ok and diff(l, r) is not None:
            comp = x.compare(xb, l, r, direction, name=f, subset=subset)
            assert abs(comp["D"] - diff(l, r)) < 1e-9
            items[f] = x.item_max([comp], f)
        else:
            comp = {"D": diff(l, r)}
            items[f] = x.item_max([], f)
        pairs[f] = comp
    return x.clean(dict(estimable=ok, support=support, absent=absent, folds=folds,
                        points=points, panels=panels, pairs=pairs, items=items))


def combine(x, datasets):
    assert len(datasets) == 8
    families = {}
    for s in STRATA:
        families[s] = {}
        for name in FAMILIES:
            items = {d: b["results"][s]["items"][name] for d, b in datasets.items()}
            f = x.family(items, exploratory=True, label=f"post hoc {s} {name}")
            f.pop("wording")
            for mode in ("fixed", "two"):
                a, b = (f["versions"][mode + "_" + t] for t in ("drop", "unfav"))
                f[mode + "_both"] = [d for d in datasets if d in a["pass"] and d in b["pass"]]
                f[mode + "_mc"] = [d for d in datasets if d in a["mc_flip_possible"]
                                    or d in b["mc_flip_possible"]]
            if s == "overall" and name.endswith("_all"):
                f["median"] = statistics.median([
                    b["results"][s]["panels"][name[0]]["lead"] if items[d]["complete"] else 0
                    for d, b in datasets.items()])
            families[s][name] = f
    return x.clean(families)


def self_test():
    all_items, fit = split_sets([{1, 2}, {2, 3}, {3}, {4}, {4}])
    assert 1 in all_items and 1 not in fit[0] and 2 in fit[0]
    assert 9 not in all_items and all(9 not in g for g in fit)
    ok = dict(learners=50, events=2000, pos=1, neg=1999)
    assert enough([ok] * 5)
    for key, n in (("learners", 49), ("events", 1999), ("pos", 0), ("neg", 0)):
        assert not enough([ok] * 4 + [{**ok, key: n}])
    assert len(set(MODELS)) == 14 and len(OPP) == 11 and len(STRATA) == 5
    print("PASS fold exposure, panel membership and stratum boundaries")


if __name__ == "__main__":
    if sys.argv[1:] != ["--self-test"]:
        raise SystemExit("Use --self-test, or import evaluate and combine.")
    self_test()
