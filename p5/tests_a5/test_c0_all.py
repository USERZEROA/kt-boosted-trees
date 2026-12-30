"""Offline CPU test. From the source root run python -I -B p5/tests_a5/test_c0_all.py.
No positional arguments. Synthetic inputs and derived files live only in a new temporary directory.

Synthetic test of p5/c0_all.py (append 5): a fake kit with all 40 cells (random arrays, no real data).
Cells built to pass: identical arrays and a log on the reference node (AS2017 fold 0 through the C0 files and the C0
job name; Bridge06 fold 0 with two logs, both on the reference node). Cells built to fail, one reason each:
  algebra2005 f1  one prediction differs by 1e-12 (not bitwise; within the 1e-6 of the off-node C0 rule)
  ednet f3        one key differs
  xes3g5m f4      rerun test file missing
  assist2009 f2   identical arrays, but the log names another node (node-zeta); c0_rule holds (<= 1e-6 off the node)
  nips_task34 f0  identical arrays, no log at all (node unknown)
  assist2012 f1   one label differs
Expected: 34/40 pass, exactly these 6 failed, exit code 1; the informational c0_rule (c0_check.py's rule: bitwise on the
reference node, |dp| <= 1e-6 elsewhere or when the node is unknown) holds for the 34 passing cells and for assist2009 f2
and nips_task34 f0 only; every file opened listed with SHA-256 (79 pairs x 2 = 158); no AUC anywhere.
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

import json
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent; P5 = HERE.parent
sys.path.insert(0, str(P5))
import c0_all as C  # noqa: E402

R = W / "ours_results"; (R / "gt").mkdir(parents=True); (R / "p5" / "ref_rerun").mkdir(parents=True); (R / "p5" / "probe_check").mkdir(parents=True)
(W / "logs").mkdir()
rng = np.random.default_rng(7); jid = 15000000
FAIL = {("algebra2005", 1), ("ednet", 3), ("xes3g5m", 4), ("assist2009", 2), ("nips_task34", 0), ("assist2012", 1)}
for ds in C.DS:
    for k in range(5):
        c0 = ds == "assist2017" and k == 0
        job = "p5c_c0_assist2017_f0" if c0 else f"p5c_a4ref_{ds}_f{k}"
        node = f"node-{C.REF[ds][k]}"
        for kind in C.KINDS:
            n = int(rng.integers(50, 200))
            a = np.stack([np.sort(rng.integers(0, 40, n)).astype(float), rng.integers(1, 200, n).astype(float),
                          rng.random(n).astype(np.float32), rng.integers(0, 2, n).astype(np.float32)])
            np.save(R / "gt" / f"{ds}_gt70_question_s_full_{kind}_fold{k}.npy", a)
            b = a.copy()
            if (ds, k) == ("algebra2005", 1) and kind == "test":
                b[2, 3] += 1e-12
            if (ds, k) == ("ednet", 3) and kind == "valid":
                b[1, 5] += 1
            if (ds, k) == ("assist2012", 1) and kind == "test":
                b[3, 2] = 1 - b[3, 2]
            rr = (R / "p5" / "probe_check" / f"assist2017_gt70_question_p5_c0_{kind}_fold0.npy" if c0
                  else R / "p5" / "ref_rerun" / f"{ds}_gt70_question_p5_ref_{kind}_fold{k}.npy")
            if not ((ds, k) == ("xes3g5m", 4) and kind == "test"):
                np.save(rr, b)
        jid += 1
        if (ds, k) == ("assist2009", 2):
            node = "node-zeta"
        if (ds, k) != ("nips_task34", 0):
            (W / "logs" / f"{job}_{jid}_{node}.out").write_text("")
        if (ds, k) == ("bridge2algebra2006", 0):
            (W / "logs" / f"{job}_{jid + 500}_{node}.out").write_text("")
r = subprocess.run([sys.executable, "-I", "-B", str(P5 / "c0_all.py"), str(W), "--out", str(W / "c0_all.json")], capture_output=True, text=True)
(W / "run.log").write_text(r.stdout + r.stderr)
js = json.load(open(W / "c0_all.json"))
got_fail = {(c["benchmark"], c["fold"]) for c in js["cells"] if not c["pass"]}
rule = {(c["benchmark"], c["fold"]) for c in js["cells"] if c["c0_rule"]}
checks = {
    "exit code 1 and 34/40 pass": r.returncode == 1 and js["n_pass"] == 34 and js["n_cells"] == 40,
    "exactly the 6 constructed cells fail": got_fail == FAIL,
    "c0_rule (info) holds for the 34 passing cells and the two identical off-node / unknown-node cells only":
        rule == ({(c["benchmark"], c["fold"]) for c in js["cells"]} - FAIL) | {("assist2009", 2), ("nips_task34", 0)},
    "AS2017 fold 0 read from the C0 files and job": any(c["job_name"] == "p5c_c0_assist2017_f0" and c["pass"] for c in js["cells"]),
    "two logs on the reference node accepted": any(c["benchmark"] == "bridge2algebra2006" and c["fold"] == 0 and len(c["job_logs"]) == 2 and c["pass"] for c in js["cells"]),
    "every opened file listed with SHA-256 (79 pairs x 2 = 158; one rerun missing)": len(js["files_opened"]) == 158 and all(len(f["sha256"]) == 64 for f in js["files_opened"]),
    "no AUC in the output": "auc" not in json.dumps(js).lower() and "auc" not in r.stdout.lower(),
}
for name, c in checks.items():
    print(("PASS " if c else "FAIL ") + "C" + " " + name, flush=True)
print(f"{sum(checks.values())}/{len(checks)} PASS")
sys.exit(0 if all(checks.values()) else 1)
