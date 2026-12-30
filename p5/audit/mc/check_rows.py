"""Paper 5. Independently check the simulation table, reading plain TeX as text.

Supply the companion macro file, or use --self-test. This check needs SciPy.
Each audit vector gives a benchmark index (zero based), eight maximum counts,
the refreshed component's original count, the maximum of its remaining rivals,
and the fresh count. A negative placeholder means that component is absent.
All draws must be defined. Intervals are checked to the displayed precision.
No LaTeX commands are executed.
"""
import argparse
import math
import re
from functools import lru_cache
from pathlib import Path
from scipy.stats import binom


@lru_cache(maxsize=None)
def exact(k, n, error):
    if not 0 <= k <= n or not 0 < error < 1:
        raise ValueError("invalid tail")
    def invert(i):
        a, b = 0., 1.
        for _ in range(60):
            m = (a+b)/2
            if binom.cdf(i, n, m) > error/2:
                a = m
            else:
                b = m
        return (a+b)/2
    return (1-invert(n-k) if k else 0., invert(k) if k < n else 1.)


def step(ps, index):
    if len(ps) != 8 or not all(0 <= p <= 1 for p in ps):
        raise ValueError("invalid family")
    # Closed form in terms of the number strictly below each ordered value.
    return min(1., max(p*sum(q >= p for q in ps) for p in ps if p <= ps[index]))


def check_value(s, number):
    if not math.isclose(float(s), number, rel_tol=0., abs_tol=.000050001):
        raise ValueError("point value mismatch")


def check_interval(s, pair):
    a, b = map(float, s.strip("[]").split(","))
    if not (-1e-12 <= pair[0]-a <= .000100001 and -1e-12 <= b-pair[1] <= .000100001):
        raise ValueError("interval mismatch")


def check(vector, row, n, m, divisor, fresh):
    i, *nums = vector
    counts, (component, other, new) = nums[:8], nums[8:]
    if not 0 <= i < 8 or len(row) != 9 or int(row[2]) != counts[i]:
        raise ValueError("invalid simulation row")
    check_interval(row[3], exact(counts[i], n, .05))
    check_value(row[4], step([(x+1)/(n+1) for x in counts], i))
    def envelope(update, side):
        error = (.04 if update else .05)/divisor
        ps = [exact(x, n, error)[side] for x in counts]
        if update:
            ps[i] = max(exact(other, n, error)[side] if other >= 0 else 0.,
                        exact(new, m, .01/fresh)[side])
        return step(ps, i)
    check_interval(row[5], [envelope(False, j) for j in range(2)])
    if new < 0:
        if row[6:] != ["---"]*3:
            raise ValueError("unplanned replacement")
    else:
        if int(row[6]) != new or max(component, other) != counts[i]:
            raise ValueError("replacement count mismatch")
        raw = [(x+1)/(n+1) for x in counts]
        raw[i] = max((other+1)/(n+1), (new+1)/(m+1))
        check_value(row[7], step(raw, i))
        check_interval(row[8], [envelope(True, j) for j in range(2)])


def read(text):
    entries = re.findall(r"^\\providecommand\{\\McAudit([a-zA-Z]+)\}\{(.*)\}$", text, re.M)
    values = dict(entries)
    if len(entries) != len(values):
        raise ValueError("duplicate macro")
    args = [int(values[x].replace("{,}", "")) for x in ("Draws", "More", "Budget", "FreshBudget")]
    for tag in "ABCDEFGHIJKL":
        vector = list(map(int, values["Vector"+tag].split(",")))
        row = [x.strip() for x in values["Tail"+tag].split("&")]
        check(vector, row, *args)


def self_test():
    assert math.isclose(exact(0, 7, .05)[1], 1-.025**(1/7))
    assert math.isclose(exact(7, 7, .05)[0], .025**(1/7))
    assert math.isclose(exact(2, 6, .01)[1], 1-exact(4, 6, .01)[0])
    assert math.isclose(step([.08, .01, .02, .03, .04, .05, .06, .07], 1), .08)
    assert math.isclose(step([.3, .1, .001, .01, .01, .2, .5, .6], 4), .07)
    for f in (lambda:check_value(".3000", .31), lambda:check_interval("[.20, .30]", [.1, .3]),
              lambda:read(""), lambda:step([.2], 0)):
        try:
            f()
        except (KeyError, ValueError):
            continue
        raise AssertionError("bad input accepted")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("macros", nargs="?")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.macros:
        read(Path(args.macros).read_text(encoding="utf-8"))
    else:
        p.error("supply the macro file or use --self-test")
    print("PASS")
