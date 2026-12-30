"""Count prefix and eligibility discrepancies on authorized question-level rows.

Python 3.10 or later, standard library only. No network access.
    python -I -B length_audit.py --self-test
    python -I -B length_audit.py --training-csv FILE
Use one private, already authenticated training/validation split at a time.
The CSV needs fold, questions, responses, concepts and selectmasks. Sequences
are comma-separated integers in quoted fields, with underscores between
components, contiguous valid records and trailing -1 padding. The program
prints aggregate counts only. It cannot authenticate a split, inspect a
historical cache, fit a model or infer the effect on predictive performance.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def require(ok):
    if not ok:
        raise ValueError("Unsupported sequence or failed invariant")


def measure(q, r, s, c):
    """Use unshifted masked items for length and shifted selection for export."""
    width = len(q)
    require(width == len(r) == len(s) == len(c))
    n = r.index(-1) if -1 in r else width
    require(n >= 2)
    require(all(y in (0, 1) for y in r[:n]) and all(y == -1 for y in r[n:]))
    require(min(q[:n]) >= 0 and all(v == -1 for v in q[n:]))
    require(all(v in (0, 1) for v in s[:n]) and all(v == -1 for v in s[n:]))
    require(all(v != "-1" and v for v in c[:n]) and all(v == "-1" for v in c[n:]))
    adj = [x != -1 and y != -1 for x, y in zip(r, r[1:])]
    packed = [x * m for x, m in zip(q, adj)]
    old = 1 + sum(v != 0 for v in packed)
    new = 1 + sum(adj)
    zeros = q[:n].count(0)
    last = int(q[n - 1] == 0)
    require(new == n and new - old == zeros - last)
    missed = list(range(old, n))
    selected = [i for i in range(1, width) if adj[i - 1] and s[i] != -1]
    require(selected == list(range(1, n)))
    short = old < n
    dropped_zero = sum(q[i] == 0 for i in missed)
    counts = dict(
        rows=1, valid=n, shifted=n - 1, zero_events=zeros, zero_rows=int(zeros > 0),
        first_zero=int(q[0] == 0), last_zero=last,
        inner_zeros=zeros - last - int(q[0] == 0), repeated=int(zeros > 1),
        last_only=int(zeros == 1 and last == 1), clean=int(not zeros),
        short=int(short), equal=int(old == n), long=int(old > n),
        old=old, masked=new, omitted=len(missed), extra=max(0, old - n),
        omit_zero=dropped_zero, omit_nonzero=len(missed) - dropped_zero,
        omit_yes=sum(r[old:n]), omit_no=len(missed) - sum(r[old:n]),
        omit_first=int(old <= 0), retained_on_short=old * int(short),
        eligible=len(selected), eligible_zero=zeros - int(q[0] == 0),
        select_one=s[1:n].count(1), select_zero=s[1:n].count(0),
        omitted_eligible=sum(i >= old for i in selected),
        omitted_select_one=s[old:n].count(1), padding=width - n,
        full_width=int(n == width), first_valid=1, all_zero=int(zeros == n),
        short_full=int(short and n == width), short_padded=int(short and n < width),
        short_one=int(n - old == 1), short_multiple=int(n - old > 1))
    return counts


def parse(row):
    return ([int(v) for v in row["questions"].split(",")],
            [int(v) for v in row["responses"].split(",")],
            [int(v) for v in row["selectmasks"].split(",")],
            row["concepts"].split(","))


def collapse(parts):
    require(set(parts) == set(range(5)) and all(v["rows"] for v in parts.values()))
    columns = list(parts[0])
    require(all(set(p) == set(columns) for p in parts.values()))
    total = {k: sum(v[k] for v in parts.values()) for k in columns}
    folds = [{k: total[k] - parts[i][k] for k in columns} for i in range(5)]
    require(all(sum(f[k] for f in folds) == 4 * total[k] for k in columns))
    return {"once": total, "training": folds,
            "validation": [dict(parts[i]) for i in range(5)]}


def aggregate(rows):
    parts = {i: Counter() for i in range(5)}
    for row in rows:
        k = int(row["fold"])
        require(k in parts)
        parts[k].update(measure(*parse(row)))
    return collapse(parts)


def self_test():
    for q, old, lost_zero in [
            ([3, 4, 5], 3, 0), ([0, 4, 5], 2, 0), ([3, 0, 5], 2, 0),
            ([3, 4, 0], 3, 0), ([0, 1, 0], 2, 1), ([0, 0, 0], 1, 2),
            ([1, 0, 0, 2, 3, 4], 4, 0), ([1] * 199 + [0], 200, 0)]:
        n = len(q)
        for pad in (0, 2):
            z = [-1] * pad
            v = measure(q + z, [0] * n + z, [1, 0] + [1] * (n - 2) + z,
                        ["0_1"] * n + ["-1"] * pad)
            require((v["old"], v["masked"], v["omit_zero"]) == (old, n, lost_zero))
            require(v["eligible"] == n - 1 and v["select_one"] == n - 2)
            require(v["omitted"] == v["omitted_eligible"] == n - old)
    for q, r, s, c in [([1, -1, 1], [0, -1, 1], [1, -1, 1], ["1", "-1", "1"]),
                       ([0, -1], [0, 1], [1, 1], ["0", "1"]),
                       ([0, 2], [0, 2], [1, 1], ["0", "1"]),
                       ([0, 2], [0, 1], [1, 1], ["0", "-1"])]:
        try:
            measure(q, r, s, c)
        except ValueError:
            continue
        raise AssertionError("Malformed record accepted")
    rows = [dict(fold=i, questions="2,0,1", responses="1,1,0", concepts="1,2,0",
                 selectmasks="1,1,1") for i in range(5)]
    result = aggregate(rows + rows[:1])
    require(result["once"]["omitted"] == 6)
    require([v["rows"] for v in result["training"]] == [4, 5, 5, 5, 5])
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--training-csv", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        with args.training_csv.open(encoding="utf-8-sig", newline="") as stream:
            report = aggregate(csv.DictReader(stream))
        print(json.dumps(report, sort_keys=True))
