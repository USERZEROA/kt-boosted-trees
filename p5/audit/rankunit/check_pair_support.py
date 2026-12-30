"""Audit matched denominators without disclosing membership or predictions.

Python 3.10+, standard library. No input is needed for the synthetic checks.
    python -I -B check_pair_support.py --self-test
Optional local validation using authorized targets only:
    python -I -B check_pair_support.py --match original.csv reference.csv
Each CSV has columns row,position,label,group, one distinct canonical scored
target per row. Supply the same original test-frame group coding for both
inputs. Check each fold separately. Use only files you have verified and
are permitted to access. Output contains aggregate pair counts and shares.
Optional table check on a local aggregate JSON (list of dictionaries):
    python -I -B check_pair_support.py --check counts.json
Each row must contain version (O or R), pool (Full or Kept), positive,
negative, total, same, cross, eligible and share (exact fraction string).
This table check cannot certify whether an input join was lawful or correct.
It never infers a concordance rate from a denominator.
"""
import argparse
import csv
import json
from fractions import Fraction


def require(condition):
    if not condition:
        raise ValueError("inconsistent target membership, counts or shares")


def coordinates(records):
    by_key = {}
    for i, j, y, g in records:
        require(int(i) == i >= 0 and int(j) == j >= 0 and y in (0, 1))
        require((i, j) not in by_key and g is not None and g != "")
        by_key[i, j] = (y, g)
    require(by_key)
    return by_key


def support(version, groups):
    """groups maps group codes to (positive, negative) counts."""
    valid = [(a, b) for a, b in groups.values() if a * b]
    same = sum(a*b for a, b in valid)
    rows = []
    for pool, pairs in (("Full", groups.values()), ("Kept", valid)):
        p, n = sum(x[0] for x in pairs), sum(x[1] for x in pairs)
        total = p * n
        rows.append(dict(version=version, pool=pool, positive=p, negative=n,
                         total=total, same=same, cross=total-same, eligible=len(valid),
                         share=str(Fraction(same, total)) if total else None))
    return rows


def check_table(rows):
    names = ("positive", "negative", "total", "same", "cross", "eligible")
    fields = names + ("share",)
    index = {(r["version"], r["pool"]): r for r in rows}
    require(len(index) == len(rows) == 4)
    for pool in ("Full", "Kept"):
        require(("O", pool) in index and ("R", pool) in index)
        x, y = index["O", pool], index["R", pool]
        require(all(k in x and k in y and x[k] == y[k] for k in fields))
        for r in (x, y):
            require(all(type(r[k]) is int and r[k] >= 0 for k in names))
            require(r["total"] == r["positive"] * r["negative"] == r["same"] + r["cross"])
            require(r["eligible"] <= min(r["positive"], r["negative"], r["same"]))
            require(bool(r["eligible"]) == bool(r["same"]))
            require(r["share"] == (str(Fraction(r["same"], r["total"])) if r["total"] else None))
    full, kept = index["O", "Full"], index["O", "Kept"]
    require(all(kept[k] <= full[k] for k in ("positive", "negative", "total", "cross")))
    require(all(kept[k] == full[k] for k in ("same", "eligible")))
    require(bool(kept["total"]) == bool(kept["same"]))


def matched(left, right):
    a, b = coordinates(left), coordinates(right)
    require(a == b)
    rows = []
    for version, series in (("O", a), ("R", b)):
        groups = {}
        for y, g in series.values():
            groups.setdefault(g, [0, 0])[1-y] += 1
        rows.extend(support(version, groups))
    check_table(rows)
    return rows


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as stream:
        for x in csv.DictReader(stream):
            yield int(x["row"]), int(x["position"]), int(x["label"]), x["group"]


def self_test():
    a = [(0, 1, 1, "a"), (1, 1, 0, "b"), (2, 1, 0, "a"), (2, 2, 1, "a")]
    rows = matched(a, reversed(a))
    require(rows[0]["share"] == "1/2" and rows[1]["share"] == "1")
    for bad in (a[1:], a + a[:1], [(0, 1, 1, "b"), *a[1:]], [(0, 1, 0, "a"), *a[1:]],
                [(0, 2, 1, "a"), *a[1:]]):
        try:
            matched(a, bad)
        except ValueError:
            continue
        raise AssertionError("accepted a changed key, label or group")
    for k, v in (("same", None), ("share", "1/3"), ("cross", 0), ("total", 5)):
        try:
            check_table([*rows[:2], dict(rows[2], **{k: v}), rows[3]])
        except ValueError:
            continue
        raise AssertionError("accepted a changed denominator")
    require(matched(a[:2], a[:2])[1]["share"] is None)
    print("Synthetic membership, support and negative checks passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--match", nargs=2)
    g.add_argument("--check")
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.match:
        print(json.dumps(matched(*(read_rows(x) for x in args.match))))
    else:
        with open(args.check, encoding="utf-8") as source:
            check_table(json.load(source))
        print("Matched aggregate counts and shares are consistent.")
