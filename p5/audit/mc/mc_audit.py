"""Paper 5. Check one-sided bootstrap counts and Holm envelopes with Python and SciPy.

Run with --self-test, or supply a JSON object with fields B and panels.
panels maps a panel to eight benchmark keys. Each benchmark maps each required
component to [k, V], the nonpositive count and number defined. An empty mapping
means a missing required contrast. Treat a conjunction as one panel containing
all component tests. Put both sampling procedures in separate panels.
Optional --budget sets a Bonferroni divisor at least as large as twice the
number of component entries. Include the count for any shared inputs.
The optional --level controls the overall simulation error rate.
"""
import argparse
import json
import math
from functools import lru_cache
from scipy.stats import beta, binom


@lru_cache(maxsize=None)
def cp(k, n, alpha=0.05):
    if type(k) is not int or type(n) is not int or not 0 <= k <= n or not 0 < alpha < 1:
        raise ValueError("invalid binomial input")
    lo = 0.0 if k == 0 else float(beta.ppf(alpha/2, k, n-k+1))
    hi = 1.0 if k == n else float(beta.isf(alpha/2, k+1, n-k))
    return lo, hi


def holm(raw):
    if len(raw) != 8 or any(not 0 <= x <= 1 for x in raw.values()):
        raise ValueError("expected eight probabilities")
    adjusted = {}
    last = 0.0
    for i, key in enumerate(sorted(raw, key=raw.get)):
        last = min(1.0, max(last, (len(raw)-i)*raw[key]))
        adjusted[key] = last
    return adjusted


def diagnose(k, v, b, penalty, budget, alpha=0.05):
    if not (type(k) is type(v) is type(b) is int and 0 <= k <= v <= b and b > 0):
        raise ValueError("invalid draw counts")
    if type(budget) is not int or budget < 1:
        raise ValueError("invalid multiplicity")
    x, n = (k+b-v, b) if penalty else (k, v)
    q = x/n if n else None
    lo, hi = cp(x, n)
    lower, upper = cp(x, n, alpha/budget)
    return dict(k=k, v=v, u=b-v, x=x, n=n, p=(1+x)/(1+n),
                se=math.sqrt(q*(1-q)/n) if n else None,
                lo=lo, hi=hi, lower=lower, upper=upper)


def propagate(rows):
    """All endpoints pass through both maxima and a fresh full-family ranking."""
    if len(rows) != 8:
        raise ValueError("incomplete family")
    out = {}
    for key in ("p", "lo", "hi", "lower", "upper"):
        raw = {b:max((c[key] for c in comps.values()), default=1.0)
               for b, comps in rows.items()}
        out[key] = holm(raw)
    return {b:{k:v[b] for k, v in out.items()} for b in rows}


def order_info(v, rivals):
    if v <= 0 or rivals < 1:
        raise ValueError("positive draw and rival counts required")
    a = .05/(2*rivals)
    r = math.floor((v+1)*a)
    left, right = (int(x) for x in binom.ppf([.025, .975], v, a))
    return dict(tail=a, expected=v*a, rank=r, upper_rank=v+1-r,
                binomial=[left, right], bracket=[left, right+1],
                mass=float(binom.cdf(right, v, a)-binom.cdf(left-1, v, a)))


def audit(panels, b, budget=None, alpha=.05):
    total = 2*sum(len(d) for fam in panels.values() for d in fam.values())
    if budget is None:
        budget = total
    if budget < max(total, 1):
        raise ValueError("Bonferroni budget too small")
    results = {}
    for name, fam in panels.items():
        versions = {}
        for penalty in (False, True):
            rows = {ds:{r:diagnose(k, v, b, penalty, budget, alpha)
                        for r, (k, v) in cs.items()} for ds, cs in fam.items()}
            versions["unfavourable" if penalty else "drop"] = propagate(rows)
        versions["both"] = {
            ds:{key:max(versions[t][ds][key] for t in ("drop", "unfavourable"))
                for key in versions["drop"][ds]} for ds in fam}
        results[name] = versions
    return {"divisor":budget, "alpha":alpha, "panels":results}


def self_test():
    assert cp(0, 0) == (0.0, 1.0)
    assert math.isclose(cp(0, 10)[1], 1-.025**.1)
    assert math.isclose(cp(10, 10)[0], .025**.1)
    assert math.isclose(cp(4, 11)[1], 1-cp(7, 11)[0])
    assert order_info(2000, 11)["rank"] == 4
    assert order_info(2000, 10)["rank"] == 5
    raw = dict(enumerate([.2, .01, .005, .3, .8, .6, .4, .01]))
    h = holm(raw)
    assert h[2] == .04 and h[1] == h[7] and math.isclose(h[7], .07)
    assert h[0] == h[4] == 1
    fam = {i:{"a":[0, 999], "b":[1, 999]} for i in range(8)}
    fam[0] = {}
    fam[1]["a"] = [0, 499]
    r = audit({"toy":fam}, 999)
    z = r["panels"]["toy"]
    assert r["divisor"] == 28
    assert z["both"][0]["p"] == 1
    assert z["drop"][1]["p"] == .016 < z["both"][1]["p"]
    for method in z.values():
        for row in method.values():
            assert 0 <= row["lower"] <= row["lo"] <= row["hi"] <= row["upper"] <= 1
    assert diagnose(0, 0, 50, False, 1)["p"] == 1
    assert diagnose(1, 30, 50, True, 1)["x"] == 21
    for f in (lambda:cp(5, 4), lambda:holm({1:1}), lambda:audit({"toy":fam}, 999, 1),
              lambda:diagnose(1, 1, 0, False, 1), lambda:diagnose(-1, 1, 1, True, 1)):
        try:
            f()
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    print("PASS")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", nargs="?")
    cli.add_argument("--self-test", action="store_true")
    cli.add_argument("--budget", type=int)
    cli.add_argument("--level", type=float, default=.05)
    opt = cli.parse_args()
    if opt.self_test:
        self_test()
    elif opt.input:
        with open(opt.input, encoding="utf-8") as src:
            data = json.load(src)
        print(json.dumps(audit(data["panels"], data["B"], opt.budget, opt.level),
                         sort_keys=True, allow_nan=False))
    else:
        cli.error("choose --self-test or a JSON input")
