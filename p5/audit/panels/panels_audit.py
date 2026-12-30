"""Reconstruct the paper's post hoc matched panels from its TeX aggregate macros.

Use --self-test without files.  Use --macros panels_macros.tex for the paper.
Only literal text is parsed.  No TeX is executed.  The input contains one
record per contrast, never predictions.  Each record has the panel, benchmark,
opponent, number of folds, then the point, lower and upper limits, and forward
p values with undefined draws dropped and counted against the tree, first for
fixed fits and then for two levels. A dot denotes absence. The alternative cuts
are descriptive and have no p values here. This checks arithmetic conditional
on the supplied aggregates. It cannot establish provenance or cohort coverage.
"""
import argparse
from decimal import Decimal
from pathlib import Path
import re
from statistics import median

MAIN = "assist2017 algebra2005 assist2009 nips_task34 ednet assist2012 bridge2algebra2006 xes3g5m".split()
ADDED = ["junyi2015", "slepemapy"]
CORE = "akt simplekt sparsekt qdkt dkt sakt dtransformer qdktb".split()
ALL = CORE + ["cokt", "bestlrplus", "iekt"]
LIMIT = Decimal("0.05")
ONE = Decimal(1)


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def adjust(values):
    """Sequential Holm correction, preserving every slot including missing ones."""
    adjusted = {}
    running = Decimal(0)
    for i, b in enumerate(sorted(values, key=values.get)):
        p = values[b]
        require(0 <= p <= 1, "invalid probability")
        running = min(ONE, max(running, p * (len(values) - i)))
        adjusted[b] = running
    return adjusted


def passed(rows, names, position):
    # Within each block of five, the point comes before the two limits and p values.
    raw = {}
    signs = set()
    j = 0 if position < 5 else 5
    for b, row in rows.items():
        parts = [row.get(n) for n in names]
        if any(x is None or x[j] is None or x[position] is None for x in parts):
            raw[b] = ONE
            continue
        raw[b] = max(x[position] for x in parts)
        if all(x[j] > 0 for x in parts):
            signs.add(b)
    return {b for b, p in adjust(raw).items() if b in signs and p <= LIMIT}


def signed(rows, names, index):
    """Return the smallest full-precision lead, preserving panel order for ties."""
    leads = {}
    for b, row in rows.items():
        have = [n for n in names if row.get(n) is not None and row[n][index] is not None]
        require(have, "no observed contrasts")
        strongest = min(have, key=lambda n: row[n][index])
        leads[b] = (strongest, row[strongest][index], len(have))
    return leads


def read(text):
    data = {code: {b: {} for b in (ADDED if code == "S" else MAIN)} for code in "PILRABS"}
    seen = set()
    pattern = r"\\def\\PanelsAuditRaw([A-Z]+)\{([^{}]+)\}"
    for rid, body in re.findall(pattern, text):
        values = body.split("|")
        require(len(values) == 14 and rid not in seen, "invalid record")
        seen.add(rid)
        code, b, name, folds = values[:4]
        require(code in data and b in data[code], "unexpected context")
        row = data[code][b]
        require(name not in row and folds in "0 1 2 3 4 5".split(), "duplicate or invalid folds")
        z = tuple(None if s == "." else Decimal(s) for s in values[4:])
        require(all(x is None or x.is_finite() for x in z), "non-finite number")
        if folds != "5":
            require(all(x is None for x in z), "partial cell used")
            row[name] = None
            continue
        for j in [0, 5]:
            present = (code in "PILS") if j == 0 else (code in "PRABS")
            d, lo, hi, drop, unfav = z[j:j + 5]
            if not present:
                require(all(x is None for x in z[j:j + 5]), "unsupported version")
                continue
            require(None not in (d, lo, hi) and -100 <= lo <= hi <= 100 and abs(d) <= 100,
                    "invalid difference or interval")
            if code in "AB":
                require(drop is None and unfav is None, "unexpected cutoff test")
            else:
                require(drop is not None and 0 < drop <= 1, "missing forward tail")
                if code == "R":
                    require(unfav is None, "unexpected sensitivity")
                else:
                    require(unfav is not None and drop <= unfav <= 1, "invalid sensitivity")
        if z[0] is not None and z[5] is not None:
            require(abs(z[0] - z[5]) < Decimal("1e-10"), "inconsistent point estimates")
        row[name] = z
    for code, rows in data.items():
        for row in rows.values():
            require(set(row) == set(ALL + (["gain"] if code in "PIL" else [])), "incomplete grid")
    return data


def compute(data):
    metrics = {}
    details = {}
    for code, rows in data.items():
        tests = {"Eight": CORE, "Full": ALL}
        if code in "PIL":
            tests.update(Gain=["gain"], Joint=ALL + ["gain"])
        for kind, names in tests.items():
            tag = code + kind
            if code in "PILS" and not (code == "S" and kind == "Full"):
                fd, fu = (passed(rows, names, index) for index in (3, 4))
                metrics[tag + "Fixed"] = str(len(fd & fu))
                metrics[tag + "Drop"] = str(len(fd))
                metrics[tag + "Unfav"] = str(len(fu))
                details[tag + "Fixed"] = sorted(fd & fu)
            if code in "PRS" and not (code == "S" and kind == "Full"):
                td = passed(rows, names, 8)
                metrics[tag + "Two"] = str(len(td))
                details[tag + "Two"] = sorted(td)
                if code != "R":
                    metrics[tag + "TwoUnfav"] = str(len(passed(rows, names, 9)))
            if kind not in ["Eight", "Full"]:
                continue
            leads = signed(rows, names, 0 if code in "IL" else 5)
            details[tag] = leads
            full = [n == len(names) for _, _, n in leads.values()]
            metrics[tag + "Complete"] = str(sum(full))
            if all(full):
                ds = [d for _, d, _ in leads.values()]
                metrics[tag + "Median"] = format(median(ds), ".6f")
                metrics[tag + "Positive"] = str(sum(d > 0 for d in ds))
                metrics[tag + "Negative"] = str(sum(d < 0 for d in ds))
                metrics[tag + "Zero"] = str(sum(d == 0 for d in ds))
    metrics["OmittedStrongest"] = str(sum(n not in CORE for n, _, _ in details["PFull"].values()))
    for tag, rivals in [("Logistic", ["bestlrplus"]), ("All", ALL)]:
        pairs = [(data["P"][b][m][0], data["L"][b][m][0]) for b in MAIN for m in rivals
                 if data["P"][b][m] is not None and data["L"][b][m] is not None]
        metrics[tag + "PlusMinus"] = str(sum(y < 0 < x for x, y in pairs))
        metrics[tag + "MinusPlus"] = str(sum(x < 0 < y for x, y in pairs))
        metrics[tag + "Zero"] = str(sum(x == 0 or y == 0 for x, y in pairs))
        metrics[tag + "Pairs"] = str(len(pairs))
    return metrics, details


def verify(text):
    metrics, details = compute(read(text))
    for key, value in metrics.items():
        tokens = re.findall(r"\\providecommand\{\\PanelsAudit" + key + r"\}\{([^{}]*)\}", text)
        require(tokens == [value], "macro mismatch in " + key)
    return metrics, details


def self_test():
    z = Decimal
    require(adjust({"a": z(".01"), "b": z(".012"), "c": ONE}) ==
            {"a": z(".03"), "b": z(".03"), "c": ONE}, "step-down")
    def pair(d, p, u):
        return tuple(map(z, [d, "-1", "1", p, u])) * 2
    x = pair(".001", ".025", ".026")
    y = pair("-.001", ".001", ".002")
    rows = {"a": {"x": x, "y": x}, "b": {"x": y, "y": None}}
    require(passed(rows, ["x", "y"], 3) == {"a"}, "threshold")
    require(not passed(rows, ["x", "y"], 4), "missing denominator")
    require(passed(rows, ["x"], 3) == {"a"}, "direction")
    require(signed(rows, ["y", "x"], 0)["a"][0] == "y", "tie order")
    require(signed(rows, ["y", "x"], 0)["b"][1:] == (z("-.001"), 1), "incomplete panel")
    for invalid in ["", r"\def\PanelsAuditRawA{X|unknown|extra|5}"]:
        try:
            read(invalid)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")
    print("Synthetic panel checks passed.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--self-test", action="store_true")
    modes.add_argument("--macros", type=Path)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    metrics, details = verify(args.macros.read_text(encoding="utf-8"))
    for k in sorted(metrics):
        print(k, metrics[k])
    for k in sorted(details):
        if isinstance(details[k], list):
            print(k, *details[k])
        else:
            for b, (rival, point, available) in details[k].items():
                print(k, b, rival, point, available)
    print("Matched-panel macro checks passed.")


if __name__ == "__main__":
    main()
