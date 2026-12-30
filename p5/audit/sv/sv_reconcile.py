"""Reconcile the development panels from the appendix's plain numeric TeX macros.

Use --self-test without files, or pass the appendix macro file as the sole
argument. Standard library only. No TeX is executed. The script consumes
benchmark aggregates and reported trace flags. It cannot establish custody,
dates, model provenance or the accuracy of those flags.

Each SvAuditInput{All,Deep}{A..H} record is pipe-delimited. The fields are a
benchmark code, ranked nominees, nominees kept at default, a three-letter
trace code (tree, first, second), strict completeness (C or I), the original
default and historical lead/p pairs, then default, historical, strict and
upgrade vectors. All-opponent rows append an original lead/p pair and a
vector for the transition contrast. A vector is lead, fixed drop, fixed
unfavourable, two-level drop, two-level unfavourable. Each p is unadjusted.
All required non-strict families must be complete in this format. Eligibility
codes are Y (traced), N (untraced), L (late), B (both), and E (per-fold
logistic selection, exempt). Missing evidence is an error.
"""
import argparse
import json
import math
import re
from statistics import median

FAMILIES = ("All", "Deep")
METHODS = ("fixed_drop", "fixed_unfav", "two_drop", "two_unfav")
COLUMNS = ("D", "T", "S", "U")
LETTER = "ABCDEFGH"
INPUT = re.compile(r"\\newcommand\{\\SvAuditInput(All|Deep)([A-H])\}\{([^{}]+)\}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def holm(raw):
    require(bool(raw) and all(math.isfinite(p) and 0 <= p <= 1 for p in raw.values()),
            "invalid p value")
    result = {}
    bound = 0.0
    for index, key in enumerate(sorted(raw, key=raw.get)):
        bound = max(bound, (len(raw) - index) * raw[key])
        result[key] = min(bound, 1.0)
    return result


def parse_record(group, raw):
    fields = raw.split("|")
    require(len(fields) == (13 if group == "All" else 11), "wrong record length")
    key, nominated, retained, flags, status = fields[:5]
    pair = nominated.split("/")
    kept = [] if retained == "-" else retained.split("/")
    require(key.isalnum() and len(pair) == len(set(pair)) == 2 and
            all(m.isalpha() for m in pair), "invalid nominees")
    require(len(set(kept)) == len(kept) and set(kept) <= set(pair), "unknown default")
    require(set(kept) == set(pair) - {"akt", "simplekt", "bestlrplus"}, "wrong defaults")
    require(group == "All" or "bestlrplus" not in pair, "ineligible deep nominee")
    require(status in ("C", "I") and len(flags) == 3 and flags[0] in "YN",
            "incomplete trace evidence")
    for model, flag in zip(pair, flags[1:]):
        valid = "E" if model == "bestlrplus" else ("YN" if model in ("akt", "simplekt") else "YNLB")
        require(flag in valid, "unresolved trace evidence")

    def numbers(text, length):
        values = list(map(float, text.split(",")))
        require(len(values) == length and all(math.isfinite(x) for x in values)
                and all(0 <= p <= 1 for p in values[1:]), "invalid numeric vector")
        return values

    record = {"key": key, "kept": kept, "eligible": all(f in "YE" for f in flags),
              "complete": status == "C", "Dreg": numbers(fields[5], 2),
              "Treg": numbers(fields[6], 2)}
    for col, text in zip(COLUMNS, fields[7:11]):
        record[col] = numbers(text, 5)
    if group == "All":
        record["Areg"] = numbers(fields[11], 2)
        record["A"] = numbers(fields[12], 5)
    return record


def parse(lines):
    found = {}
    for line in lines:
        if r"\SvAuditInput" not in line or line.lstrip().startswith("%"):
            continue
        match = INPUT.fullmatch(line.strip())
        require(match is not None, "malformed input macro")
        group, index, raw = match.groups()
        require((group, index) not in found, "duplicate macro")
        found[group, index] = parse_record(group, raw)
    require(len(found) == len(FAMILIES) * len(LETTER), "missing input macro")
    groups = {g: {found[g, i]["key"]: found[g, i] for i in LETTER} for g in FAMILIES}
    require(len(groups["All"]) == len(LETTER) and
            list(groups["All"]) == list(groups["Deep"]), "benchmark mismatch")
    return groups


def original(rows, panel):
    adj = holm({k: r[panel][1] for k, r in rows.items()})
    return {"wins": [k for k in rows if adj[k] <= .05], "adjusted": adj,
            "median": None if panel == "Areg" else median(r[panel][0] for r in rows.values())}


def extension(rows, panel):
    def value(r):
        if panel in ("S", "Sv"):
            if not r["complete"] or (panel == "Sv" and not r["eligible"]):
                return [0.] + [1.] * len(METHODS)
            return r["S"]
        if panel == "J":
            return [min(r["D"][0], r["U"][0])] + [
                max(a, b) for a, b in zip(r["D"][1:], r["U"][1:])]
        return r[panel]

    items = {k: value(r) for k, r in rows.items()}
    output = {"median": None if panel in ("J", "A") else median(v[0] for v in items.values())}
    for i, mode in enumerate(METHODS, 1):
        adj = holm({k: v[i] for k, v in items.items()})
        wins = [k for k, v in items.items() if v[0] > 0 and adj[k] <= .05]
        output[mode] = {"wins": wins, "adjusted": adj}
    output["robust"] = [k for k in rows if all(k in output[m]["wins"] for m in METHODS[:2])]
    return output


def grade(wins, margin, gain, deep):
    if wins >= 5 and margin >= 1.0 and gain >= 4:
        return "A"
    return "B" if deep >= 4 else "C"


def audit(groups):
    result = {}
    for name, rows in groups.items():
        summary = {col: original(rows, col) for col in ("Dreg", "Treg")}
        summary.update({col: extension(rows, col) for col in (*COLUMNS, "Sv", "J")})
        summary["excluded"] = [k for k, r in rows.items() if not r["eligible"]]
        summary["incomplete"] = [k for k, r in rows.items() if not r["complete"]]
        summary["retained"] = sum(len(r["kept"]) for r in rows.values())
        result[name] = summary
    result["Areg"] = original(groups["All"], "Areg")
    result["A"] = extension(groups["All"], "A")
    grades = {}
    for col in ("Dreg", "Treg"):
        a, b = result["All"][col], result["Deep"][col]
        grades[col] = grade(len(a["wins"]), a["median"], len(result["Areg"]["wins"]), len(b["wins"]))
    grades["final"] = max(grades.values())
    result["historical"] = grades
    return result


def self_test():
    # Synthetic examples exercise boundary behavior and rejection of incomplete evidence.
    require(holm({"a": .01, "b": .01, "c": .5}) == {"a": .03, "b": .03, "c": .5}, "ties")
    require(grade(5, 1., 4, 0) == "A" and grade(5, .99, 4, 4) == "B"
            and grade(4, 1., 4, 3) == "C" and grade(5, 1., 3, 3) == "C", "grade")
    lines = []
    for group in FAMILIES:
        for i, idx in enumerate(LETTER):
            seq = [idx, "akt/dkt", "dkt", "YYL" if i == 0 else "YYY", "C"]
            seq += ["1,0.001"] * 2 + ["1,0.001,0.001,0.001,0.001"] * 4
            if group == "All":
                seq += [seq[5], seq[7]]
            lines.append(r"\newcommand{\SvAuditInput" + group + idx + "}{" + "|".join(seq) + "}")
    groups = parse(lines)
    a = audit(groups)
    require(a["historical"]["final"] == "A" and a["All"]["excluded"] == ["A"], "late")
    rows = groups["Deep"]
    for key in LETTER[1:5]:
        rows[key]["eligible"] = False
    sv = extension(rows, "Sv")
    require(sv["median"] == 0 and sv["robust"] == list(LETTER[5:]), "zero and denominator")
    rows["H"]["S"][2] = 1.
    require("H" not in extension(rows, "S")["robust"], "intersection")
    rows["G"]["complete"] = False
    require("G" not in extension(rows, "S")["robust"], "missing")
    rows["F"]["D"][1] = .02
    rows["G"]["U"][1] = .02
    require("F" in extension(rows, "D")["robust"] and "G" in extension(rows, "U")["robust"], "margins")
    rows["F"]["D"][1] = rows["G"]["U"][1] = .04
    require("F" in extension(rows, "D")["robust"] and "G" in extension(rows, "U")["robust"]
            and "F" not in extension(rows, "J")["robust"], "max before Holm")
    for bad in (lines[:-1], lines + lines[:1], [lines[0].replace("YYL", "YY?")] + lines[1:],
                [lines[0].replace("0.001", "nan")] + lines[1:]):
        try:
            parse(bad)
        except ValueError:
            continue
        raise ValueError("invalid input accepted")
    print("Synthetic checks passed.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--self-test", action="store_true")
    cli.add_argument("macros", nargs="?")
    args = cli.parse_args()
    if args.self_test and args.macros is None:
        self_test()
    elif args.macros and not args.self_test:
        with open(args.macros, encoding="utf-8-sig") as source:
            print(json.dumps(audit(parse(source)), indent=2, allow_nan=False))
    else:
        cli.error("supply either --self-test or one macro file")
