"""Data-free arithmetic check of the example's manuscript macros.

    python -I -B check_example.py --self-test
    python -I -B check_example.py --paper example_macros.tex
    python -I -B check_example.py --paper example_macros.tex \
        --fit-receipt NEW_FIT/fit.json --fit-sha FIT_JSON_SHA
    python -I -B check_example.py --paper example_macros.tex --compare panel.json

Use the unmodified manuscript source, with or without TeX comments. No TeX
is executed. Each Fold vector contains the five unrounded AUC-point values
in fold order. Each contrast vector holds the point difference, lower and
upper percentile limits, nonpositive tail, valid count, undefined count,
and both one-sided p values (drop, adverse). Reconstruct the strongest
opponent and both unadjusted panel maxima from these sufficient summaries.
This cannot establish the underlying learner samples, fits or percentiles.

To check the tree without any archived predictions, use the private receipt
and digest from rebuild.py. This compares the input CSVs, scored key/label
digest and five scores against the paper. Byte identity of the metadata is
reported separately because the source directory is embedded by make_gt.
A locally supplied checksum alone cannot authenticate a historical dataset.
Alternatively compare to the private aggregate from paired.py with both trees,
never to a row file. A disagreement yields nonzero status and a count of
different fields. Keep local outputs private. Standard-library Python only.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

NAMES = "akt simplekt sparsekt qdkt dkt sakt dtransformer qdktb cokt bestlrplus iekt".split()
LABELS = "AKT simpleKT sparseKT qDKT DKT SAKT DTransformer qdktb CoKT Best-LR+ IEKT".split()
SIDES = {"Archived": "probe", "Rebuilt": "refit"}
METHODS = {"Fixed": "fixed", "Two": "two"}
PREFIX = "ExampleAudit"


def require(ok):
    if not ok:
        raise ValueError("invalid macro or inconsistent summary")


def literal(text):
    fields = {}
    for raw in text.splitlines():
        line = raw.split("%", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"\\newcommand\{\\ExampleAudit([A-Za-z]+)\}\{([^{}\\]*)\}", line)
        require(m and m[1] not in fields)
        fields[m[1]] = m[2]
    return fields


def numbers(s, n):
    a = [float(x) for x in s.split(",")]
    require(len(a) == n and all(math.isfinite(x) for x in a))
    return a


def probs(k, v, u, total):
    require(all(isinstance(i, int) for i in (k, v, u, total)))
    require(v > 0 and u >= 0 and 0 <= k <= v and v + u == total)
    return (1+k)/(v+1), (1+k+u)/(total+1)


def mean(a):
    return math.fsum(a)/len(a)


def check_fit(f, data, expected):
    require(hashlib.sha256(data).hexdigest() == expected)
    rec = json.loads(data)
    for key, name in [("TrainingSHA", "train_valid_sequences_quelevel.csv"),
                      ("TestSHA", "test_sequences_quelevel.csv")]:
        require(rec["inputs"][name] == f[key])
    require(rec["driver"] == f["DriverSHA"] and rec["targets"]["labels"] == f["TargetsSHA"])
    require(rec["targets"]["targets"] == int(f["Events"]))
    values = numbers(f["FoldProbe"], int(f["Folds"]))
    diffs = [x-y for x, y in zip(rec["fold_points"], values, strict=True)]
    require(all(math.isfinite(x) for x in diffs))
    return dict(fold_deltas=diffs, different=sum(abs(x) > 1e-10 for x in diffs),
                metadata_byte_equal=rec["inputs"]["gt_info.json"] == f["InfoSHA"])


def verify(f, other=None):
    n, count, b = int(f["Folds"]), int(f["Opponents"]), int(f["Draws"])
    require(n == 5 and count == len(NAMES) and b == 2000)
    folds = {key: numbers(f["Fold"+key.capitalize()], n) for key in [*SIDES.values(), *NAMES]}
    require(all(0 <= x <= 100 for a in folds.values() for x in a))
    means = {k: mean(z) for k, z in folds.items()}
    star = max(NAMES, key=lambda k: means[k])
    require(f["Opponent"] == LABELS[NAMES.index(star)])
    require(f["OpponentMean"] == format(means[star], ".6f"))
    mismatches = 0

    def compare(x, y):
        nonlocal mismatches
        mismatches += int(not math.isclose(x, y, rel_tol=0, abs_tol=1e-10))

    if other is not None:
        compare(b, other["draws"])
        compare(int(f["Events"]), other["targets"]["targets"])
        for k, a in folds.items():
            for x, y in zip(a, other["folds"][k], strict=True):
                compare(x, y)
    result = {}
    for side, tree in SIDES.items():
        summary = {}
        require(f[side+"Mean"] == format(means[tree], ".6f"))
        require(f[side+"Lead"] == format(means[tree]-means[star], "+.6f"))
        if other is not None:
            z = other[side.lower()]
            compare(means[tree], z["points"])
            mismatches += int(star != z["strongest"])
        for title, key in METHODS.items():
            maximum = [0., 0.]
            for model in NAMES:
                part = f[side+title+model.capitalize()].split(",")
                require(len(part) == 8)
                d, lo, hi = numbers(",".join(part[:3]), 3)
                require(-100 <= lo <= hi <= 100 and abs(d-(means[tree]-means[model])) <= 1e-10)
                k, v, u = map(int, part[3:6])
                pair = probs(k, v, u, b)
                require(list(pair) == numbers(",".join(part[6:]), 2))
                maximum = [max(x, y) for x, y in zip(maximum, pair)]
                if other is not None:
                    o = z["opponents"][model][key]
                    for x, y in zip((d, lo, hi, k, v, u, *pair),
                                    (o["D"], *o["ci"], o["tail"], o["V"], o["undefined"],
                                     o["p_drop"], o["p_unfav"]), strict=True):
                        compare(x, y)
            for j, suffix in enumerate(("Drop", "Adverse")):
                require(f[side+title+suffix] == format(maximum[j], ".7f"))
                if other is not None:
                    compare(maximum[j], z["iut"][key+("_drop" if j == 0 else "_unfav")])
            summary[key] = maximum
        result[side] = summary
    deltas = [x-y for x, y in zip(folds["refit"], folds["probe"])]
    require(f["MaxFold"] == format(max(map(abs, deltas)), ".8g"))
    result.update(strongest=star, compared=other is not None, different=mismatches)
    return result


def self_test():
    require(probs(0, 2, 1, 3) == (1/3, .5))
    require(probs(3, 3, 0, 3) == (1., 1.))
    line = r"\newcommand{\ExampleAuditDummy}{1}"
    require(literal(line) == {"Dummy": "1"})
    for fn, args in [(probs, (1, 2, 0, 3)), (probs, (1, 0, 1, 1)),
                     (literal, (line+"\n"+line,)), (literal, (r"\input{other}",)),
                     (numbers, ("nan", 1))]:
        try:
            fn(*args)
        except ValueError:
            continue
        raise ValueError("counterexample accepted")
    return {"synthetic": "pass"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--paper", type=Path)
    p.add_argument("--compare", type=Path)
    p.add_argument("--fit-receipt", type=Path)
    p.add_argument("--fit-sha")
    opt = p.parse_args()
    require(not opt.compare or opt.paper)
    require(bool(opt.fit_receipt) == bool(opt.fit_sha))
    require(not opt.fit_receipt or (opt.paper and not opt.compare))
    if opt.self_test:
        result = self_test()
    else:
        other = json.loads(opt.compare.read_bytes()) if opt.compare else None
        fields = literal(opt.paper.read_text("utf-8-sig"))
        result = verify(fields, other)
        if opt.fit_receipt:
            result = check_fit(fields, opt.fit_receipt.read_bytes(), opt.fit_sha)
    print(json.dumps(result, allow_nan=False))
    if result.get("different"):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, OSError, IndexError):
        raise SystemExit("Missing or inconsistent example summary.")
