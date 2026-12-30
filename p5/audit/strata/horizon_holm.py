"""Post hoc horizon audit. Python standard library only.

Use families(slots, applicable, observed, branch) on aggregate probabilities.
The clock defines applicability, independently of support. Supply None for
an applicable but unusable value. Omission of an applicable key is an error.
The panel keeps every slot. The historical gain keeps applicable slots.
The sensitivity analysis keeps every slot for both branches.

The command line exercises synthetic fixtures only. No files are needed.
"""

import argparse
import math
from fractions import Fraction


def probability(x):
    if isinstance(x, bool) or not isinstance(x, (float, int, Fraction)):
        raise ValueError("expected a real probability")
    if not 0 <= x <= 1 or not math.isfinite(x):
        raise ValueError("probability outside [0,1]")
    return x


def tails(k, valid, total):
    """Nonpositive bootstrap differences are adverse for a positive gain."""
    if (not all(type(x) is int for x in (k, valid, total))
            or not 0 <= k <= valid <= total or total < 1):
        raise ValueError("inconsistent draw counts")
    drop = (k + 1) / (valid + 1) if valid else None
    adverse = (k + 1 + total - valid) / (total + 1)
    return drop, adverse


def intersect(components):
    """Largest component probability, with no claim for an absent contrast."""
    ps = [probability(p) if p is not None else None for p in components]
    return max(ps) if ps and None not in ps else 1.0


def holm(raw):
    """Return adjusted probabilities on the entire input domain."""
    if not raw:
        raise ValueError("empty family")
    ordered = sorted((probability(value), key) for key, value in raw.items())
    adjusted = {}
    prior = 0
    for rank, (p, key) in enumerate(ordered):
        prior = min(1, max(prior, p * (len(ordered) - rank)))
        adjusted[key] = prior
    return {key: adjusted[key] for key in raw}


def families(slots, applicable, observed, branch):
    """Yield (input, adjusted) pairs for the historical and padded versions."""
    slots, applicable = tuple(slots), tuple(applicable)
    if (not applicable or len(set(slots)) != len(slots)
            or len(set(applicable)) != len(applicable)
            or not set(applicable).issubset(slots)
            or set(observed) != set(applicable)
            or branch not in ("panel", "gain")):
        raise ValueError("invalid clock, branch or missing slot")
    padded = {s: 1.0 if observed.get(s) is None else probability(observed[s])
              for s in slots}
    history = {s: padded[s] for s in slots if branch == "panel" or s in applicable}
    return (history, holm(history)), (padded, holm(padded))


def passes(adjusted, eligible, complete, positive, alpha=0.05):
    return bool(eligible and complete and positive
                and probability(adjusted) <= probability(alpha))


def self_test():
    def check(ok):
        if not ok:
            raise AssertionError("synthetic regression failed")

    def reject(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return
        raise AssertionError("expected invalid input to fail")

    slots = tuple("ABCDEFGH")
    days = tuple(k for k in slots if k != "C")
    thirds = ("C",)
    # At the first rank these two draw counts reverse the gain decision.
    for clock, count, numerator in ((days, 7, 13), (thirds, 1, 20)):
        peak = clock[0]
        p = tails(numerator - 1, 2000, 2000)[0]
        inputs = {k: (p if k == peak else 0.8) for k in clock}
        (old, adj), (full, pad) = families(slots, clock, inputs, "gain")
        check(len(old) == count and len(full) == 8)
        check(adj[peak] == count * p and pad[peak] == 8 * p)
        check(passes(adj[peak], True, True, True))
        check(not passes(pad[peak], True, True, True))
        check(all(full[k] == pad[k] == 1 for k in slots if k not in clock))
        panel, other = families(slots, clock, inputs, "panel")
        check(panel == other == (full, pad))
        # A low-support slot still belongs to the historical gain family.
        inputs[clock[-1]] = None
        (old, adj), (full, pad) = families(slots, clock, inputs, "gain")
        check(len(old) == count and len(full) == 8)
        check(old[clock[-1]] == adj[clock[-1]] == pad[clock[-1]] == 1)
        if count == 7:
            check(adj[peak] == 7 * p and pad[peak] == 8 * p)
        del inputs[clock[-1]]
        for branch in ("panel", "gain"):
            reject(families, slots, clock, inputs, branch)

    # A structural gap at C and a low-support entry at E are different.
    # Synthetic fourth- and seventh-rank reversals test later divisors too.
    small = 1 / 2001
    early = dict(zip(days, (small, small, small, None, 22 / 2001, 0.4, 0.6)))
    late = dict(zip(days, (small, small, small, small, small, small, 60 / 2001)))
    for values, key, rank in ((early, "F", 4), (late, "H", 7)):
        (raw, adj), (full, pad) = families(slots, days, values, "gain")
        check(len(raw) == 7 and "C" not in raw and full["C"] == 1)
        check(len(full) == 8 and sum(q < raw[key] for q in raw.values()) + 1 == rank)
        check(adj[key] == (8 - rank) * values[key])
        check(pad[key] == (9 - rank) * values[key])
        check(adj[key] <= 0.05 < pad[key])
        if rank == 4:
            check(raw["E"] == full["E"] == adj["E"] == pad["E"] == 1)
        before, after = families(slots, days, values, "panel")
        check(before == after == (full, pad))

    # Exact rational checks exercise later ranks, ties and the running maximum.
    seq = [1, 3, 3, 4, 16, 100, 500]
    raw = dict(zip(days, (Fraction(k, 1000) for k in seq)))
    (u, v), (w, x) = families(slots, days, raw, "gain")
    check([v[k] * 1000 for k in days] == [7, 18, 18, 18, 48, 200, 500])
    check([x[k] * 1000 for k in days] == [8, 21, 21, 21, 64, 300, 1000])
    for before, after in ((u, v), (w, x)):
        for key, value in before.items():
            ref = min(1, max(q * sum(t >= q for t in before.values())
                             for q in before.values() if q <= value))
            check(ref == after[key])
        check(holm(dict(reversed(list(before.items())))) == after)
    check(holm({"a": 0, "b": 1}) == {"a": 0, "b": 1})
    check(passes(0.05, True, True, True))
    check(not passes(0.05000000001, True, True, True))
    check(not any(passes(0.001, *state) for state in
                  ((False, True, True), (True, False, True), (True, True, False))))
    check(tails(0, 1280, 2000) == (1 / 1281, 721 / 2001))
    check(tails(0, 0, 2000) == (None, 1))
    check(intersect([0.02, 0.01]) == 0.02)
    check(intersect([0.001, None]) == intersect([]) == 1)
    reject(families, slots, days, dict(raw, C=0.4), "gain")
    reject(families, slots + ("A",), days, raw, "panel")
    reject(families, slots, days + ("B",), raw, "gain")
    reject(families, slots, days, raw, "pooled")
    reject(families, slots, (), {}, "gain")
    reject(tails, 4, 3, 10)
    reject(tails, 1, 3, 2)
    reject(tails, 1.0, 3, 10)
    for invalid in (-0.01, 1.01, float("nan"), float("inf"), True, "0", None):
        reject(holm, {"x": invalid})
    print("Synthetic horizon tests passed for both branches and both clocks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", required=True, action="store_true")
    parser.parse_args()
    self_test()
