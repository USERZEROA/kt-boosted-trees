"""Check the printed pair decomposition without evaluating TeX.

Only the companion macros are read in file mode. Closed rounding cells
allow either convention for a tie at the last displayed decimal. This
checks arithmetic compatibility, not the provenance of fitted scores.
"""
import argparse
from fractions import Fraction as F
import re
from pathlib import Path

FIELDS = ("Total", "Same", "Share", "Pooled", "Within", "PartS", "PartD", "Cross")
PREFIX = r"\newcommand{\BetweenAudit"
MISSING = r"\text{--}"


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def read_macros(text):
    rows = {}
    pattern = re.compile(r"\\newcommand\{\\BetweenAudit(Full|Kept)([A-Za-z]+?)("
                         + "|".join(FIELDS) + r")\}\{(.*)\}")
    for line in text.splitlines():
        if not line.startswith((PREFIX + "Full", PREFIX + "Kept")):
            continue
        match = pattern.fullmatch(line)
        require(match, "unrecognized column syntax")
        pool, label, key, value = match.groups()
        row = rows.setdefault((pool, label), {})
        require(key not in row, "duplicate cell")
        row[key] = value
    require(rows and all(set(row) == set(FIELDS) for row in rows.values()),
            "incomplete table")
    require({k for p, k in rows if p == "Full"} == {k for p, k in rows if p == "Kept"},
            "unmatched pools")
    return rows


def count(text):
    if text == MISSING:
        return None
    digits = text.replace(r"\,", "")
    require(re.fullmatch(r"\d+", digits), "expected an integer pair count")
    return int(digits)


def cell(text):
    if text == MISSING:
        return None
    require(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text), "expected a decimal")
    value = F(text)
    require(abs(value) <= 100, "outside AUC scale")
    if text == "0":
        return F(0), F(0)
    half = F(1, 2 * 10**len(text.partition(".")[2]))
    return max(F(-100), value - half), min(F(100), value + half)


def intersect(left, right):
    require(left is not None and right is not None, "undefined input")
    lo, hi = max(left[0], right[0]), min(left[1], right[1])
    require(lo <= hi, "incompatible rounding cells")
    return lo, hi


def scaled(x, interval):
    if x == 0:
        require(interval is None, "conditional value for empty support")
        return F(0), F(0)
    require(interval is not None, "missing conditional value")
    return x * interval[0], x * interval[1]


def check_rows(rows):
    checked, unavailable = 0, 0
    for (pool, label), row in rows.items():
        t, s = count(row["Total"]), count(row["Same"])
        rate, pooled, within, cs, cd, cross = (cell(row[k]) for k in FIELDS[2:])
        if pool == "Kept":
            full = rows["Full", label]
            d = count(full["Total"])
            if t is not None and d is not None:
                require(t <= d and s == count(full["Same"]), "inconsistent subsets")
                require((s is None or bool(t) == bool(s)), "invalid eligible pool")
                require(row["Within"] == full["Within"], "different within contrast")
        if t is None or s is None:
            require(rate is None and cs is None and cd is None and cross is None,
                    "claims without denominators")
            unavailable += 1
            continue
        require(0 <= s <= t, "impossible pair counts")
        if not t:
            require(not any((rate, pooled, within, cs, cd, cross)), "empty pool")
            unavailable += 1
            continue
        q = F(s, t)
        intersect((100*q, 100*q), rate)
        if not s:
            require(within is None, "within support absent")
        if s == t:
            require(cross is None, "cross support absent")
        if None in (pooled, cs, cd) or (s and within is None) or (s < t and cross is None):
            if cs is not None and (within is not None or s == 0):
                intersect(cs, scaled(q, within))
            if cd is not None and (cross is not None or s == t):
                intersect(cd, scaled(1-q, cross))
            unavailable += 1
            continue
        lo1, hi1 = intersect(cs, scaled(q, within))
        lo2, hi2 = intersect(cd, scaled(1-q, cross))
        intersect(pooled, (lo1 + lo2, hi1 + hi2))
        checked += 1
    return checked, unavailable


def self_test():
    def row(pool, label, values):
        return "\n".join(PREFIX + pool + label + key + "}{" + value + "}"
                         for key, value in zip(FIELDS, values)) + "\n"
    absent = [MISSING] * len(FIELDS)
    x = row("Full", "Alpha", ("10", "2", "20.00", "+1.40", "-1.00",
                              "-0.20", "+1.60", "+2.00"))
    y = row("Kept", "Alpha", ("4", "2", "50.00", "-0.25", "-1.00",
                              "-0.50", "+0.25", "+0.50"))
    z = row("Full", "Beta", ("3", "0", "0", "-0.75", MISSING, "0", "-0.75", "-0.75"))
    z += row("Kept", "Beta", ("0", "0", *absent[2:]))
    for p in ("Full", "Kept"):
        z += row(p, "Gamma", ("1", "1", "100.0", "0", "0", "0", "0", MISSING))
        z += row(p, "Delta", absent)
    require(check_rows(read_macros(x+y+z)) == (5, 3), "synthetic coverage")
    for bad in (x, x+x+y, x.replace("1.60", "1.62")+y,
                x+y.replace("50.00", "49.88"), x+y.replace("0.50", "0.40"),
                x+y.replace("Kept", "Other"), x.replace("{10}", "{1}")+y):
        try:
            check_rows(read_macros(bad))
        except ValueError:
            continue
        raise AssertionError("altered table passed")
    print("Synthetic rounding, missingness and tampering checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--check-macros", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        fields = read_macros(args.check_macros.read_text(encoding="utf8"))
        valid, missing = check_rows(fields)
        print("Compatible complete rows:", valid, "Unavailable rows:", missing)
