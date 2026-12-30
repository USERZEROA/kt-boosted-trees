"""Per-opponent leads on DBE-KT22, read from the aggregate results (post hoc reading of single rows).

    python -I -B p5/s9/dbe_opponents.py --self-test
    python -I -B p5/s9/dbe_opponents.py P5_S9_JSON OUT_CSV

P5_S9_JSON is the file that p5/p5_compare.py --analysis s9 writes. It holds AUCs and bootstrap summaries and no
learner-level data. It is not distributed; OUT_CSV is, as results/dbe_opponents.csv.

Before writing, the script reproduces two published numbers from the same file: the tree's lead over the strongest
opponent in recorded order (0.25 points) and the two-level p value of the test against all eleven opponents (.1159).
All values are in recorded order with the default fits. Intervals are pairwise 95% two-level percentile intervals from
2,000 draws, unadjusted. The planned test concerns all eleven opponents together.
"""
import csv
import json
import sys
from pathlib import Path

NAMES = {"akt": "AKT", "simplekt": "simpleKT", "sparsekt": "sparseKT", "qdkt": "qDKT", "dkt": "DKT", "sakt": "SAKT",
         "dtransformer": "DTransformer", "qdktb": "qdktb", "cokt": "CoKT", "bestlrplus": "Best-LR+", "iekt": "IEKT"}
PUBLISHED = {"lead": "0.25", "p": ".1159"}


def table(d):
    b = d["all_cells"]["benchmarks"]["dbe_kt22"]
    opp = b["opponents"]
    if set(opp) != set(NAMES):
        raise SystemExit("Expected the eleven opponents of the paper")
    lead = min(v["contrast"]["D"] for v in opp.values())
    p = max(v["contrast"]["p_pos"] for v in opp.values())
    if abs(lead - b["lead"]) > 1e-9 or abs(p - b["p_iut"]) > 1e-12:
        raise SystemExit("The rows do not reproduce the stored minimum lead and maximum p value")
    rows = []
    for k, v in sorted(opp.items(), key=lambda kv: -kv[1]["auc"]):
        c = v["contrast"]
        rows.append([NAMES[k], f"{v['auc']:.2f}", f"{c['D']:.2f}", f"{c['ci'][0]:.2f}", f"{c['ci'][1]:.2f}",
                     f"{c['p_pos']:.4f}"])
    return b["probe"]["auc"], lead, p, rows


def self_test():
    opp = {k: {"auc": 80 - i / 10, "contrast": {"D": 1 + i / 10, "ci": [0.5, 1.5], "p_pos": (i + 1) / 2001}}
           for i, k in enumerate(NAMES)}
    d = {"all_cells": {"benchmarks": {"dbe_kt22": {"probe": {"auc": 81.0}, "opponents": opp, "lead": 1.0,
                                                  "p_iut": 11 / 2001}}}}
    auc, lead, p, rows = table(d)
    assert (auc, lead, p) == (81.0, 1.0, 11 / 2001) and len(rows) == 11
    assert [r[0] for r in rows] == list(NAMES.values()) and rows[0][1:3] == ["80.00", "1.00"]
    d["all_cells"]["benchmarks"]["dbe_kt22"]["lead"] = 0.9
    try:
        table(d)
    except SystemExit:
        pass
    else:
        raise AssertionError("a wrong stored lead must stop the script")
    print("Self-test passed")


def main():
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    auc, lead, p, rows = table(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    if f"{lead:.2f}" != PUBLISHED["lead"] or f"{p:.4f}"[1:] != PUBLISHED["p"]:
        raise SystemExit("The published lead and p value were not reproduced")
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["opponent", "auc", "tree_minus_opponent", "ci_low", "ci_high", "p_one_sided"])
        w.writerows(rows)
    print(f"Reproduced lead {lead:.3f} and p {p:.4f}. Tree AUC {auc:.2f}. Wrote {len(rows)} rows.")


if __name__ == "__main__":
    main()
