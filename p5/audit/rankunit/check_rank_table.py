"""Cross-check the printed EdNet pair decomposition. Python 3.10+, stdlib.

    python -I -B p5/audit/rankunit/check_rank_table.py --self-test
    python -I -B p5/audit/rankunit/check_rank_table.py --check-macros manuscript/approved_macros.tex --base manuscript/between_macros.tex

The optional base checks the earlier original-series counts. A fully blank
legacy reference triple is retained as a historical omission. Any populated
legacy reference triple must agree with the original. The new shared counts
must always be present. Macro checks test arithmetic and rounding, not the
underlying join or fit. No TeX is executed and no files are written.
"""
import argparse
import re
from fractions import Fraction as F
from pathlib import Path


def require(ok):
    if not ok:
        raise ValueError("missing or inconsistent decomposition fields")


def parse(text):
    out = {}
    for line in text.splitlines():
        m = re.fullmatch(r"\\newcommand\{\\((?:Rankunit|Between)Audit[A-Za-z]+)\}\{(.*)\}",
                         line.split("%", 1)[0].strip())
        if m:
            key, raw = m.groups()
            require(key not in out)
            out[key] = raw
    return out


def count(v):
    require(re.fullmatch(r"[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,3}(?:\\,[0-9]{3})+", v))
    return int(v.replace("\\,", "").replace(",", ""))


def point(v, places):
    require(re.fullmatch(r"[+-]?[0-9]+\.[0-9]{" + str(places) + "}", v))
    return F(v)


def printed(values, base=None):
    def field(s):
        name = "RankunitAudit" + s
        require(name in values)
        return values[name]

    full = count(field("PairsFullTotal"))
    kept = count(field("PairsKeptTotal"))
    same = count(field("PairsFullSame"))
    require(0 < same <= kept <= full)
    for kind, total in (("Full", full), ("Kept", kept)):
        root = "Pairs" + kind
        require(total - same == count(field(root + "Cross")))
        pct = F(100 * same, total)
        require(abs(pct - point(field(root + "Share"), 4)) <= F(1, 20000))
        if base is not None:
            for suffix in ("", "Ref"):
                keys = ["BetweenAudit" + kind + "Ednet" + suffix + k for k in ("Total", "Same", "Share")]
                require(all(k in base for k in keys))
                raw = [base[k] for k in keys]
                if suffix and raw == [r"\text{--}"] * 3:
                    continue
                require(count(raw[0]) == total and count(raw[1]) == same)
                require(abs(pct - point(raw[2], 4)) <= F(1, 20000))

    # Joint interval feasibility, allowing half a printed unit on each term.
    def interval(key, factor=F(1)):
        x, r = point(field(key), 3), F(1, 2000)
        return (x-r)*factor, (x+r)*factor

    def overlap(a, b):
        lo, hi = max(a[0], b[0]), min(a[1], b[1])
        require(lo <= hi)
        return lo, hi

    share = F(same, full)
    s = overlap(interval("ReferenceSame"), interval("EchoRBW", share))
    d = overlap(interval("ReferenceCross"), interval("ReferenceBetween", 1-share))
    overlap(interval("EchoRBP"), (s[0]+d[0], s[1]+d[1]))


def self_test():
    raw = dict(PairsFullTotal="2,000", PairsFullSame="500", PairsFullCross="1,500",
               PairsFullShare="25.0000", PairsKeptTotal="1,000", PairsKeptCross="500",
               PairsKeptShare="50.0000", EchoRBW="+2.000", EchoRBP="-0.250",
               ReferenceSame="+0.500", ReferenceCross="-0.750", ReferenceBetween="-1.000")
    values = parse("\n".join(r"\newcommand{\RankunitAudit" + k + "}{" + v + "}% field" for k, v in raw.items()))
    base = {}
    for pool in ("Full", "Kept"):
        for k in ("Total", "Same", "Share"):
            key = "BetweenAudit" + pool + "Ednet"
            base[key+k] = raw["Pairs"+("Full" if k == "Same" else pool)+k].replace(",", r"\,")
            base[key+"Ref"+k] = r"\text{--}"
    printed(values, base)
    for field, value in (("PairsKeptTotal", "2,000"), ("PairsFullSame", "501"),
                         ("PairsFullShare", "25.0010"), ("ReferenceCross", "-0.810"),
                         ("EchoRBW", "+1.900"), ("PairsFullTotal", r"\text{--}")):
        faulty = dict(values)
        faulty["RankunitAudit"+field] = value
        try:
            printed(faulty, base)
        except ValueError:
            continue
        raise AssertionError("accepted inconsistent printed fields")
    for k in ("BetweenAuditFullEdnetRefSame", "BetweenAuditKeptEdnetSame"):
        altered = dict(base)
        altered[k] = "499"
        try:
            printed(values, altered)
        except ValueError:
            continue
        raise AssertionError("accepted an inconsistent base")
    print("Synthetic table and tampering checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--self-test", action="store_true")
    action.add_argument("--check-macros")
    parser.add_argument("--base")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        printed(parse(Path(args.check_macros).read_text("utf-8-sig")),
                parse(Path(args.base).read_text("utf-8-sig")) if args.base else None)
        print("Shared denominators, shares and rounded contributions are compatible.")
