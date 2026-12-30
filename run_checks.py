"""Run every check in this folder that needs no data.

    python -I -B run_checks.py            standard library only
    python -I -B run_checks.py --numpy    also the checks that need NumPy, SciPy, pandas and scikit-learn
    python -I -B run_checks.py --all      also the tests that need PyTorch, Numba or XGBoost
    python -I -B run_checks.py --list     print the commands without running them

A check whose packages are missing is reported as SKIP. The exit status is 1 if a check fails.
"""
import argparse
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
A = "p5/audit/"
SELF = ["--self-test"]

# (needed packages, script, arguments)
STDLIB = [
    ("test_release_sources.py", []),
    # numbers printed in the paper, read from manuscript/
    (A + "aggregate/test_aggregate.py", ["manuscript/aggregate_macros.tex"]),
    (A + "sv/sv_reconcile.py", ["manuscript/sv_macros.tex"]),
    (A + "panels/panels_audit.py", ["--macros", "manuscript/panels_macros.tex"]),
    (A + "example/check_example.py", ["--paper", "manuscript/example_macros.tex"]),
    (A + "rules/check_rules.py", ["--check", "manuscript/rules_macros.tex"]),
    (A + "between/verify_pair_table.py", ["--check-macros", "manuscript/between_macros.tex"]),
    (A + "rankunit/check_rank_table.py",
     ["--check-macros", "manuscript/approved_macros.tex", "--base", "manuscript/between_macros.tex"]),
    # synthetic self-tests
    (A + "adapters/add_alias.py", SELF),
    (A + "adapters/exercise_adapters.py", SELF),
    (A + "adapters/model_commands.py", SELF),
    (A + "adapters/prepare_runtime.py", SELF),
    (A + "aggregate/test_aggregate.py", SELF),
    (A + "between/pair_partition.py", SELF),
    (A + "between/verify_pair_table.py", SELF),
    (A + "catalog/catalogue.py", SELF),
    (A + "catalog/catalogue_score.py", SELF),
    (A + "catalog/check_catalogue.py", SELF),
    (A + "compact/quantile_bounds.py", SELF),
    (A + "crossrow/crossrow_audit.py", SELF),
    (A + "ednet/ednet_bounds.py", SELF),
    (A + "example/check_example.py", SELF),
    (A + "length/length_audit.py", SELF),
    (A + "logistic/paired_gain.py", SELF),
    (A + "logistic/rank_shift.py", SELF),
    (A + "matchcat/matched_catalogue.py", SELF),
    (A + "matchcat/paired_catalogue.py", SELF),
    (A + "panels/panels_audit.py", SELF),
    (A + "pipelines/pipelines_audit.py", SELF),
    (A + "rankunit/check_pair_support.py", SELF),
    (A + "rankunit/check_rank_table.py", SELF),
    (A + "rankunit/rank_units.py", SELF),
    (A + "route/prepare_route.py", SELF),
    (A + "route/score_route.py", SELF),
    (A + "route/train_route.py", SELF),
    (A + "rules/check_rules.py", SELF),
    (A + "strata/horizon_holm.py", SELF),
    (A + "sv/sv_reconcile.py", SELF),
    ("p5/s9/dbe_opponents.py", SELF),
    ("p5/tests_5c/test_claims_5c.py", []),
    ("p5/tests_a5/test_dispatch_top2.py", []),
]
SCIENTIFIC = [
    (A + "mc/check_rows.py", ["manuscript/mc_macros.tex"]),
    (A + "mc/check_rows.py", SELF),
    (A + "mc/mc_audit.py", SELF),
    (A + "mc/paired_draws.py", SELF),
    (A + "challenger/compare_challengers.py", SELF),
    (A + "example/paired.py", SELF),
    (A + "example/rebuild.py", SELF),
    (A + "keys/panel_keys.py", SELF),
    (A + "keys/verify_scored_keys.py", SELF),
    (A + "logistic/column_check.py", SELF),
    (A + "reference/paired_reference.py", SELF),
    (A + "reference/reference_panel.py", SELF),
    (A + "retrieval/history_windows.py", SELF),
    (A + "support/concordance_sign.py", SELF),
    (A + "support/support_audit.py", SELF),
    (A + "ties/tied_history.py", SELF),
    ("p5/test_select_tune.py", []),
    ("p5/tests_a5/test_c0_all.py", []),
]
COMPILED = [
    (("torch",), A + "retrieval/audit_index.py", SELF),
    (("torch",), A + "retrieval/peer_replay.py", SELF),
    (("torch",), A + "tworow/retrieval_boundary.py", SELF),
    (("numba",), "p5/s9/test_s9_extra.py", []),
    (("numba",), "p5/test_p5_compare.py", []),
    (("numba",), "p5/tests_a5/ext/test_p5_ext.py", []),
    (("numba", "xgboost"), "p5/tests_a5/test_kt14p5_var.py", []),
    (("numba", "xgboost"), "p5/test_kt25x.py", []),
]
PACKAGES = ("numpy", "scipy", "pandas", "sklearn")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--numpy", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    jobs = [((), s, x) for s, x in STDLIB]
    if a.numpy or a.all:
        jobs += [(PACKAGES, s, x) for s, x in SCIENTIFIC]
    if a.all:
        jobs += [(PACKAGES + need, s, x) for need, s, x in COMPILED]
    count = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    start = time.time()
    for need, script, args in jobs:
        line = " ".join(["python -I -B", script, *args])
        if a.list:
            print(line)
            continue
        missing = [p for p in need if importlib.util.find_spec(p) is None]
        if missing:
            state, note = "SKIP", "missing " + ", ".join(missing)
        else:
            r = subprocess.run([sys.executable, "-I", "-B", script, *args], cwd=ROOT, capture_output=True,
                               text=True, encoding="utf-8", errors="replace")
            state = "PASS" if r.returncode == 0 else "FAIL"
            note = "" if r.returncode == 0 else (r.stderr or r.stdout).strip().splitlines()[-1:]
        count[state] += 1
        print(f"{state}  {script} {' '.join(args)}  {note if note else ''}".rstrip(), flush=True)
    if not a.list:
        print(f"{count['PASS']} passed, {count['FAIL']} failed, {count['SKIP']} skipped in {time.time() - start:.0f} s")
        raise SystemExit(1 if count["FAIL"] else 0)


if __name__ == "__main__":
    main()
