"""Offline CPU test. From the source root run python -I -B p5/tests_a5/test_dispatch_top2.py.
No positional arguments. Synthetic inputs and derived files live only in a new temporary directory.

Synthetic test of p5/dispatch_top2.py (append 5).
D1 list = finalists (strongest or second, all_cells or deep_only) minus AKT, simpleKT, Best-LR+; benchmark order of
   p5_compare, model order of the registered opponent list; one entry per pair with the versions it is a finalist in;
   missing (None) entries and absent benchmarks are skipped.
D2 nothing but names leaves the script: the fixture's opponent AUC values (distinctive numbers) appear neither in the
   output file nor on stdout.
D3 credential line appended to --log with the script, input and output SHA-256, the input mtime and the number of pairs.
D4 an unknown model name stops the run.
"""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ != "__main__" or len(sys.argv) != 1:
    raise SystemExit("Run the offline test as a script without arguments")
_test_space = TemporaryDirectory(prefix="kt-check-")
W = Path(_test_space.name).resolve()
sys.dont_write_bytecode = True
os.environ.update(NUMBA_CACHE_DIR=str(W / "cache"), CUDA_VISIBLE_DEVICES="", XGB_DEVICE="cpu",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1")
for _option in ("FREEZE_BEFORE", "KT_KINDS", "DROP", "KEEP_ONLY", "TS_SHIFT", "NO_IDORDER", "NO_TS", "TCUT",
                "ASOF_BLOCKS", "ASOF_MODE", "ASOF_SEED", "INSAMPLE", "LEARNER", "FOLDS", "QM_TRAIN_ONLY",
                "QTE_KC_BACKOFF", "P5_KC_FIRST", "P5_KC_UNKNOWN", "P5_MERGE_R", "P5_CONST", "P5_NEUTRAL7"):
    os.environ.pop(_option, None)

import hashlib
import json
import subprocess

HERE = Path(__file__).resolve().parent; P5 = HERE.parent
RESULTS = []


def ok(name, cond, info=""):
    RESULTS.append((name, bool(cond))); print(f"{'PASS' if cond else 'FAIL'} {name} {info}", flush=True)


def bench(strongest, second, seed):
    opp = {m: {"auc": 70 + seed + i * 0.111111 + 0.004321, "complete": True} for i, m in enumerate(["akt", "simplekt", "iekt", "dkt"])}
    return {"strongest": strongest, "second": second, "opponents": opp, "lead": 1.234567, "p_iut": 0.0123}


main = {"all_cells": {"benchmarks": {
            "assist2017": bench("akt", "sparsekt", 1), "algebra2005": bench("iekt", "bestlrplus", 2), "assist2009": bench("simplekt", "akt", 3),
            "nips_task34": bench("dtransformer", None, 4), "ednet": bench(None, None, 5), "assist2012": bench("cokt", "iekt", 6),
            "bridge2algebra2006": bench("bestlrplus", "simplekt", 7), "xes3g5m": bench("qdktb", "akt", 8)}, "family": {"median_lead": 1.987654}},
        "deep_only": {"benchmarks": {
            "assist2017": bench("sparsekt", "dkt", 1), "algebra2005": bench("iekt", "akt", 2), "assist2009": bench("simplekt", "akt", 3),
            "nips_task34": bench("dtransformer", "sakt", 4), "ednet": bench("akt", "qdkt", 5), "assist2012": bench("iekt", "cokt", 6),
            "xes3g5m": bench("qdktb", "akt", 8)}, "family": {"median_lead": 1.987654}},
        "unread_cells": {"benchmarks": {"assist2017": bench("dkt", "sakt", 1)}}}
src = W / "p5_main.json"; src.write_text(json.dumps(main, indent=1))
import os  # noqa: E402
os.utime(src, (1767225600, 1767225600))          # fixed mtime (2026-01-01), so no stray digits can mimic a fixture value
log = W / "analysis_log.txt"; log.write_text("earlier line\n")
r = subprocess.run([sys.executable, "-I", "-B", str(P5 / "dispatch_top2.py"), str(src), "--out", str(W / "dispatch.json"), "--log", str(log)],
                   capture_output=True, text=True)
out = json.load(open(W / "dispatch.json")) if r.returncode == 0 else {"pairs": []}
want = [("assist2017", "sparsekt", ["all_cells", "deep_only"]), ("assist2017", "dkt", ["deep_only"]), ("algebra2005", "iekt", ["all_cells", "deep_only"]),
        ("nips_task34", "sakt", ["deep_only"]), ("nips_task34", "dtransformer", ["all_cells", "deep_only"]), ("ednet", "qdkt", ["deep_only"]),
        ("assist2012", "cokt", ["all_cells", "deep_only"]), ("assist2012", "iekt", ["all_cells", "deep_only"]), ("xes3g5m", "qdktb", ["all_cells", "deep_only"])]
order = ["akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt", "dtransformer", "qdktb", "cokt", "bestlrplus", "iekt"]
DS8 = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m"]
want = sorted(want, key=lambda x: (DS8.index(x[0]), order.index(x[1])))
got = [(p["benchmark"], p["model"], p["versions"]) for p in out["pairs"]]
ok("D1 finalists minus AKT / simpleKT / Best-LR+, ordered, versions per pair, None and absent skipped", r.returncode == 0 and got == want,
   f"({len(got)} pairs)")
text = (W / "dispatch.json").read_text() + r.stdout
leak = [s for s in ("70.", "71.", "72.", "73.", "74.", "75.", "76.", "77.", "78.", "1.234567", "0.0123", "1.987654", "0.004321") if s in text]
ok("D2 no AUC, lead or p value in the output or on stdout", r.returncode == 0 and not leak, str(leak))
lines = log.read_text().splitlines()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
c3 = (len(lines) == 2 and lines[0] == "earlier line" and f"sha256={sha(P5 / 'dispatch_top2.py')}" in lines[1]
      and f"input_sha256={sha(src)}" in lines[1] and f"output_sha256={sha(W / 'dispatch.json')}" in lines[1] and lines[1].endswith(f"pairs={len(want)}"))
ok("D3 credential line appended (script, input, output SHA-256, mtime, count)", c3, lines[-1][:160] if lines else "")
main["all_cells"]["benchmarks"]["assist2017"]["strongest"] = "lstm_x"
bad = W / "bad.json"; bad.write_text(json.dumps(main))
r4 = subprocess.run([sys.executable, "-I", "-B", str(P5 / "dispatch_top2.py"), str(bad), "--out", str(W / "bad_out.json")], capture_output=True, text=True)
ok("D4 unknown model name stops the run", r4.returncode != 0 and "unknown model name" in r4.stderr + r4.stdout)
print(f"{sum(c for _, c in RESULTS)}/{len(RESULTS)} PASS")
sys.exit(0 if all(c for _, c in RESULTS) else 1)
