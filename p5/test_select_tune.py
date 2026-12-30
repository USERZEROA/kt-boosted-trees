"""Offline CPU test. From the source root run python -I -B p5/test_select_tune.py.
No positional arguments. Synthetic inputs and derived files live only in a new temporary directory.

Synthetic test of p5/select_tune.py: the configuration with the highest fold-0 validation AUC is chosen per benchmark x
model from the saved validation predictions; ties go to the smaller learning rate / depth, then the default dropout /
colsample; test files are never needed."""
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

import json, subprocess
import numpy as np
HERE = Path(__file__).resolve().parent
T = W / "ours_results/p5/tune/plugin_pred"; PT = W / "ours_results/p5/probe_tune"; T.mkdir(parents=True); PT.mkdir(parents=True)
rng = np.random.default_rng(3); y = rng.integers(0, 2, 400).astype(float)


def save(path, q):                 # validation predictions whose AUC grows with q (q = 0: constant)
    p = 0.5 + q * (y - 0.5) + 0.3 * rng.random(len(y)) * (q > 0)
    np.save(path, np.stack([np.arange(len(y)), np.ones(len(y)), p, y]))


best = {"akt": ("0.0003", "0.25"), "simplekt": ("0.0001", "def")}
for m in ("akt", "simplekt"):
    for lr in ("0.0001", "0.0003", "0.001"):
        for do in ("def", "0.25", "0.4"):
            q = 0.4 if (lr, do) == best[m] else 0.05
            save(T / f"ednet_gt70_{m}_none_p5tune_lr{lr}_do{do}_valid_fold0.npy", q)
for d in ("6", "8", "10"):                       # all equal: the tie rule must pick depth 6, colsample 0.7
    for c in ("0.5", "0.7", "0.9"):
        save(PT / f"ednet_gt70_question_p5tune_d{d}_c{c}_valid_fold0.npy", 0.0)
r = subprocess.run([sys.executable, "-I", "-B", str(HERE / "select_tune.py"), str(W), str(W / "sel.json")], capture_output=True, text=True)
sel = json.load(open(W / "sel.json")) if r.returncode == 0 else {}
ok = (r.returncode == 0 and sel["ednet_gt70|akt"]["setting"] == ["0.0003", "0.25"] and sel["ednet_gt70|simplekt"]["setting"] == ["0.0001", "def"]
      and sel["ednet_gt70|probe"]["setting"] == ["6", "0.7"])
print(("PASS" if ok else "FAIL") + " select_tune: best validation AUC, ties to the smaller learning rate / depth and the default", r.stderr[-300:], sel)
sys.exit(0 if ok else 1)
