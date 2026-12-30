"""Independent checks on catalogue benchmark summaries.

Run --self-test with only the standard library, or supply the path to a
privately generated summary. No source files, logs or predictions are read.
"""
import json
import math
import statistics
import sys
from pathlib import Path

SCHEMES = ("fixed", "two")
V = [f"{s}_{rule}" for s in SCHEMES for rule in ("drop", "unfav")]
TESTS = ("C_all", "D_all", "gain", "cost")
LAYERS = ("overall", "seen", "unseen", "outside", "validation")
OPP = ("akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt",
       "dtransformer", "qdktb", "cokt", "bestlrplus", "iekt")


def holm(p):
    # Closed testing of all nonempty intersections of the elementary
    # hypotheses, independent of any ranking or sequential implementation.
    keys = list(p)
    assert all(0 <= v <= 1 for v in p.values())
    adj = dict.fromkeys(keys, 0.0)
    for mask in range(1, 1 << len(keys)):
        subset = [k for j, k in enumerate(keys) if mask & (1 << j)]
        test = min(1.0, len(subset) * min(p[k] for k in subset))
        for k in subset:
            adj[k] = max(adj[k], test)
    return adj


def close(a, b, tol=1e-10):
    if a is None or b is None:
        assert a is None and b is None
    else:
        assert math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol, (a, b)


def raw(tail, undefined, rule, total):
    assert 0 <= tail <= total - undefined and 0 <= undefined <= total
    if rule == "drop":
        return None if total == undefined else (tail + 1) / (total - undefined + 1)
    assert rule == "unfav"
    return (tail + undefined + 1) / (total + 1)


def pair(c, diff, two_sided, version, total):
    scheme, rule = version.split("_")
    v = c[scheme]
    close(c["D"], diff)
    close(v["D"], diff)
    assert c["direction"] == ("two" if two_sided else "pos")
    u = v["pos"]["undefined"]
    assert v["neg"]["undefined"] == u and v["pos"]["V"] == v["neg"]["V"] == total - u
    assert v["pos"]["tail"] + v["neg"]["tail"] >= total - u
    val = []
    for side in ("pos", "neg"):
        p = raw(v[side]["tail"], u, rule, total)
        close(p, v[side]["p_" + rule])
        val.append(p)
    p = min(1, 2 * min(val)) if two_sided and None not in val else val[0]
    close(p, c["p"][version])
    lo, hi = v["ci"]
    assert (lo is None and hi is None and total == u) or -100 <= lo <= hi <= 100
    return 1.0 if p is None else p


def audit(obj):
    data = obj["datasets"]
    assert len(data) == 8 and obj["B"] == 2000 and obj["alpha"] == 0.05
    assert list(obj["opponents"]) == list(OPP) and set(obj["families"]) == set(LAYERS)
    checked = dict(folds=0, decisions=0, pairs=0, support=0, unavailable=0, absent=0)
    for d, b in data.items():
        assert set(b["results"]) == set(LAYERS)
        for k in range(5):
            for field in ("pos", "neg", "events"):
                n = {s: b["results"][s]["support"][k][field] for s in LAYERS}
                assert n["seen"] + n["unseen"] == n["overall"]
                assert n["outside"] + n["validation"] == n["unseen"]
        for layer, rec in b["results"].items():
            support = rec["support"]
            assert len(support) == 5
            assert all(v["pos"] + v["neg"] == v["events"] for v in support)
            ok = all(min(v["pos"], v["neg"]) >= 1 and v["learners"] >= 50 and
                     v["events"] >= 2000 for v in support)
            assert ok == rec["estimable"]
            checked["support"] += 1
            checked["absent"] += len(rec["absent"])
            checked["unavailable"] += int(not ok)
            means = {}
            assert set(rec["folds"]) == {"C", "D", "probe", *OPP}
            for m, row in rec["folds"].items():
                assert len(row) == 5
                for k, a in enumerate(row):
                    missing = [m, k] in rec["absent"] or min(support[k]["pos"], support[k]["neg"]) == 0
                    assert missing == (a is None)
                    assert missing or 0 <= a <= 100
                    checked["folds"] += 1
                means[m] = None if None in row else statistics.fmean(row)
                close(means[m], rec["points"][m])
            rivals = [m for m in OPP if rec["points"][m] is not None]
            top = max(rivals, key=rec["points"].get) if rivals else None
            for arm in ("C", "D"):
                row = rec["panels"][arm]
                assert set(row["opponents"]) == set(OPP) and top == row["strongest"]
                close(row["a_auc"], means[arm])
                close(row["lead"], None if top is None or means[arm] is None else means[arm]-means[top])
                for m, c in row["opponents"].items():
                    close(c["auc"], means[m])
                    close(c["D"], None if None in (means[m], means[arm]) else means[arm]-means[m])
                    checked["pairs"] += 1
            for f, l, r in (("gain", "C", "D"), ("cost", "probe", "C")):
                diff = None if None in (means[l], means[r]) else means[l]-means[r]
                close(rec["pairs"][f]["D"], diff)
                checked["pairs"] += 1

    for layer in LAYERS:
        assert set(obj["families"][layer]) == set(TESTS)
        for f in TESTS:
            fam = obj["families"][layer][f]
            assert fam["n_items"] == 8 and fam["exploratory"]
            for ver in V:
                one = fam["versions"][ver]
                p, eligible, lo, hi = {}, {}, {}, {}
                for d, b in data.items():
                    rec = b["results"][layer]
                    it = rec["items"][f]
                    if f in TESTS[:2]:
                        comps = list(rec["panels"][f[0]]["opponents"].values())
                    else:
                        comps = [rec["pairs"][f]]
                    complete = rec["estimable"] and all(c["D"] is not None for c in comps)
                    assert complete == it["complete"]
                    eligible[d] = complete and (f == "cost" or all(c["D"] > 0 for c in comps))
                    assert eligible[d] == (it["D_ok"] and complete)
                    if complete:
                        p[d] = max(pair(c, c["D"], f == "cost", ver, obj["B"]) for c in comps)
                        lo[d] = max(c["cp"][ver][0] for c in comps)
                        hi[d] = max(c["cp"][ver][1] for c in comps)
                    else:
                        p[d] = lo[d] = hi[d] = 1.0
                    close(p[d], one["p"][d])
                adj, lower, upper = holm(p), holm(lo), holm(hi)
                for d in data:
                    close(adj[d], one["p_holm"][d])
                    assert (d in one["pass"]) == (eligible[d] and adj[d] <= .05)
                    assert (d in one["mc_flip_possible"]) == (eligible[d] and lower[d] <= .05 < upper[d])
                    checked["decisions"] += 1
                assert one["n_pass"] == len(one["pass"])
            for s in SCHEMES:
                a, b = [fam["versions"][s+"_"+t] for t in ("drop", "unfav")]
                assert set(fam[s+"_both"]) == set(a["pass"]) & set(b["pass"])
                assert set(fam[s+"_mc"]) == set(a["mc_flip_possible"]) | set(b["mc_flip_possible"])
            if layer == "overall" and f in TESTS[:2]:
                vals = [b["results"][layer]["panels"][f[0]]["lead"]
                        if b["results"][layer]["items"][f]["complete"] else 0 for b in data.values()]
                close(statistics.median(vals), fam["median"])
    assert checked["folds"] == 2800 and checked["pairs"] == 960 and checked["decisions"] == 640
    return checked


def self_test():
    assert holm(dict(a=.01, b=.03, c=.03, d=1)) == dict(a=.04, b=.09, c=.09, d=1)
    assert raw(0, 720, "drop", 2000) == 1/1281
    assert raw(0, 720, "unfav", 2000) == 721/2001
    assert raw(0, 2000, "drop", 2000) is None and raw(0, 2000, "unfav", 2000) == 1
    assert holm(dict(first=.01, missing=1, other=.5))["first"] == .03
    print("PASS exhaustive Holm, ties, missing cells and undefined draws")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    elif len(sys.argv) == 2:
        print(json.dumps(audit(json.loads(Path(sys.argv[1]).read_bytes())), sort_keys=True))
    else:
        raise SystemExit("Supply --self-test or the path of a summary.")
