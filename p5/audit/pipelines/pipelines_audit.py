"""Post hoc check of the four-pipeline comparison, using aggregate inputs only.

Run with --self-test, or pipe a JSON array into --aggregates. Supply one
object for each development benchmark in the order below. Use these fields:
  benchmark   benchmark name
  B           default Best-LR+ mean AUC in points
  L, P        sparse logistic baseline and augmented AUC in points
  T, Q        dense tree baseline and augmented AUC in points
  max_dp      five absolute probability maxima in original fold order

In the original S2 summary, L/P and T/Q are the b_auc/a_auc fields of
pop_gain_lr and pop_gain_tree by benchmark. max_dp comes from
lr_blr_vs_kt25_max_abs_dp. B is the default all_cells opponent bestlrplus
auc in the main summary. Use full precision, not the rounded display.
All AUCs must use the same cut-off and event rule and equal fold weights.
Maxima refer to full saved vectors, before applying the time filter.

The allocation of a total to the discrepant folds is CONDITIONAL on the
same scored labels, masks, keys and reference files throughout. This tool
cannot certify those premises. A nonzero maximum need not change a rank.
Bounds are necessary conditions only. No p-values or refits are produced.
"""
import argparse
import json
import math
import sys

BENCHMARKS = (
    "assist2017", "algebra2005", "assist2009", "nips_task34",
    "ednet", "assist2012", "bridge2algebra2006", "xes3g5m",
)
EPS = 1e-9
FOLDS = 5
FIELDS = {"benchmark", "B", "L", "P", "T", "Q", "max_dp"}


def require(test, message):
    if not test:
        raise ValueError(message)


def finite(value, upper):
    require(type(value) in (int, float) and 0 <= value <= upper
            and math.isfinite(value), "invalid bounded value")
    return float(value)


def direction(value):
    return "zero" if abs(value) <= EPS else "positive" if value > 0 else "negative"


def audit_row(row):
    require(isinstance(row, dict) and set(row) == FIELDS, "invalid fields")
    require(row["benchmark"] in BENCHMARKS, "unexpected benchmark")
    require(isinstance(row["max_dp"], list) and len(row["max_dp"]) == FOLDS,
            "five maxima in fold order required")
    maxima = [finite(x, 1) for x in row["max_dp"]]
    b, l, p, t, q = (finite(row[key], 100) for key in ("B", "L", "P", "T", "Q"))
    d, g, h = l - b, p - l, q - t
    values = dict(d=d, g=g, h=h, I=h - g, g_default=p - b, I_default=h - (p - b))
    require(abs(values["g_default"] - (g + d)) <= EPS and
            abs(values["I_default"] - (values["I"] - d)) <= EPS,
            "inconsistent contrast")
    changed = [i for i, val in enumerate(maxima) if val != 0]
    count = len(changed)
    total = FOLDS * d
    require(abs(total) <= 100 * count + FOLDS * EPS, "incompatible AUC and maxima")
    if count:
        lo = max(-100.0, total - 100 * (count - 1))
        hi = min(100.0, total + 100 * (count - 1))
        avg = total / count
        if lo > hi:  # round-off at a mathematical boundary
            lo = hi = min(100.0, max(-100.0, avg))
    else:
        lo = hi = avg = None
    effects = []
    for fold, maximum in enumerate(maxima):
        if maximum == 0:
            effect, lower, upper = 0.0, 0.0, 0.0
        else:
            effect = total if count == 1 else None
            lower, upper = lo, hi
        effects.append(dict(fold=fold, max_dp=maximum, conditional_effect=effect,
                            lower=lower, upper=upper))
    return dict(benchmark=row["benchmark"], levels={k: row[k] for k in "BLPTQ"},
                contrasts=values, signs={k: direction(v) for k, v in values.items()},
                discrepant_folds=changed, conditional_sum=total,
                conditional_mean=avg, min_largest_abs=abs(avg) if count else None,
                folds=effects)


def audit(records):
    require(isinstance(records, list) and len(records) == len(BENCHMARKS),
            "complete development panel required")
    rows = [audit_row(r) for r in records]
    require(tuple(r["benchmark"] for r in rows) == BENCHMARKS,
            "wrong order or duplicate benchmark")
    maxima = [fold["max_dp"] for r in rows for fold in r["folds"]]
    nonzero = [x for x in maxima if x > 0]
    return dict(scope="post hoc, conditional on aligned files and scoring",
                rows=rows, total=len(maxima), equal=maxima.count(0.0),
                different=len(nonzero), nonzero_range=(
                    [min(nonzero), max(nonzero)] if nonzero else None))


def self_test():
    artificial = [dict(benchmark=key, B=50, L=50, P=51, T=51, Q=52,
                       max_dp=[0] * FOLDS) for key in BENCHMARKS]
    clean = audit(artificial)
    require(clean["different"] == 0 and clean["nonzero_range"] is None,
            "equal-vector check")
    r = artificial[0]
    test = audit_row(dict(r, L=51, max_dp=[0, 0.1, 0, 0, 0]))
    require(test["folds"][1]["conditional_effect"] == 5 and
            test["contrasts"]["I_default"] == 0, "single-fold check")
    test = audit_row(dict(r, L=49, max_dp=[0.1, 0, 0, 0.2, 0]))
    require(test["conditional_mean"] == -2.5 and
            test["folds"][0]["conditional_effect"] is None and
            test["folds"][0]["upper"] == 95 and
            test["folds"][0]["lower"] == -100, "two-fold check")
    test = audit_row(dict(r, max_dp=[0.2, 0, 0.1, 0, 0]))
    require(test["folds"][0]["conditional_effect"] is None and
            test["signs"]["d"] == "zero", "cancellation check")
    test = audit_row(dict(r, Q=49, L=52, max_dp=[0.1] * FOLDS))
    require(test["signs"]["g"] == test["signs"]["h"] == "negative" and
            test["signs"]["g_default"] == "positive", "direction check")
    for bad in (dict(r, max_dp=[0]), dict(r, L=51), dict(r, B=None),
                dict(r, max_dp=[-1] * FOLDS), dict(r, L=float("nan")),
                dict(r, L=True), dict(r, Q=101), dict(r, extra=42),
                dict(r, max_dp=[float("inf")] * FOLDS)):
        try:
            audit_row(bad)
        except ValueError:
            continue
        raise AssertionError("invalid record accepted")
    for bad in (artificial[:-1], artificial[::-1], [r] * len(BENCHMARKS)):
        try:
            audit(bad)
        except ValueError:
            continue
        raise AssertionError("invalid panel accepted")
    print("Synthetic checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--self-test", action="store_true")
    modes.add_argument("--aggregates", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        print(json.dumps(audit(json.load(sys.stdin)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
