"""Restricted workflow for authorised researchers only. No data or access rights are provided.
Use an isolated, approved workspace outside the source tree with umask 077. Keep every raw or derived file,
state, trace, console stream and identifier private. Do not include them with these scripts.

S9 launcher for the CPU fits: the tree probe (ours/kt12b_generic.py -> kt14_pairs2.py; also -trans and, through
p5/kt14p5_var.py, the KC-restricted probe) and Best-LR+ (ours/kt25_bestlrplus.py). Paper 5 append 3, sections 7 and 12;
plan 修28. The scripts are not changed. It does three things:
  1. umask 077 (outputs only in the owner-only data_private/dbe_kt22/work);
  2. raw-scoring capture through s9_ledger.py: when a script writes a test prediction file, the fitted model (XGBoost
     booster as JSON, or the logistic regression's coefficients) and the design matrix of the test rows are saved, the
     model predicts that matrix again and the ledger (keys, scores, labels) is written; the record binds the export, the
     ledger, the model, the design matrix and the code by SHA-256;
  3. refuses to start on a prohibited host, for an --out outside the private root, or for data outside the private root; ends
     with exit 1 when a test export has no capture or its identity status is not "exact";
  4. the strict file (append 3, 6.11; plan round 13): the scripts score test_strict_sequences_quelevel.csv as the extra
     kind test_strict (KT_KINDS=test,test_strict for the probe, --kinds test,test_strict for Best-LR+) and write
     ..._test_strict_fold<k>.npy, captured like the test file; the run ends with exit 1 unless every test export has a
     strict export of the same fold with an exact capture.
The script runs in this process through runpy.run_path with its own argv, exactly as `python -I -X utf8 <script> <args>`.

usage (from ours/, inside p5/s9/s9_cpu.sbatch):
  python -I -X utf8 ../p5/s9/s9_cpu_launch.py --name <run name> --private_root DIR <script.py> <script arguments ...>
"""
import os

os.umask(0o077)

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import runpy  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
PRIVATE = None


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def opt(argv, name):
    for i, x in enumerate(argv):
        if x == name and i + 1 < len(argv):
            return argv[i + 1]
    return None


def inside(p, root):
    p, root = Path(p).resolve(), Path(root).resolve()
    return p == root or root in p.parents


def refuse(msg):
    print(f"s9_cpu_launch: refused: {msg}", flush=True)
    raise SystemExit(2)


def main():
    argv = sys.argv[1:]
    name, priv = None, PRIVATE
    while argv and argv[0].startswith("--"):
        k = argv.pop(0)
        if k == "--name" and argv:
            name = argv.pop(0)
        elif k == "--private_root" and argv:
            priv = Path(argv.pop(0))
        else:
            refuse("unknown launcher option")
    if not argv or not name or len(argv) < 3:
        refuse("usage: s9_cpu_launch.py --name N --private_root D <script.py> <data dir> <dataset> ...")
    if priv is None or not priv.is_absolute() or name in (".", "..") or Path(name).name != name:
        refuse("supply an absolute --private_root and a plain run name")
    script, sargs = argv[0], argv[1:]
    # S9_EXCLUDED_HOSTS: name prefixes, separated by spaces, of computers on which the restricted data must not be used
    if socket.gethostname().lower().startswith(tuple(os.environ.get("S9_EXCLUDED_HOSTS", "").lower().split())):
        refuse("this host is excluded for the restricted study")
    out = opt(sargs, "--out")
    if out is None or not inside(out, priv):
        refuse("--out must be given and lie inside the private root")
    if not inside(Path(sargs[0]) / sargs[1], priv):
        refuse("the dataset lies outside the private root")
    Path(out).mkdir(parents=True, exist_ok=True)        # kt25_bestlrplus.py does not create its --out directory
    sdir = Path(priv).resolve() / "results" / "state"
    sdir.mkdir(parents=True, exist_ok=True)
    rec_path = sdir / f"{name}.capture.json"
    if rec_path.exists():
        refuse("a capture record of this run exists already")
    spec = importlib.util.spec_from_file_location("s9_ledger", HERE / "s9_ledger.py")
    L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
    code = [Path(script).resolve(), Path(__file__).resolve(), HERE / "s9_ledger.py"]
    captured = L.install("cpu", name, sdir, code)
    t0 = time.time()
    print(f"s9_cpu_launch {name}: {Path(script).name} sha256 {sha256(script)}; launcher {sha256(__file__)}; "
          f"s9_ledger {sha256(HERE / 's9_ledger.py')}; host {socket.gethostname()}", flush=True)
    sys.argv = [script] + list(sargs)
    runpy.run_path(script, run_name="__main__")
    rec = {"name": name, "script": str(Path(script).resolve()), "argv": list(sargs), "host": socket.gethostname(),
           "env": {k: os.environ.get(k) for k in ("TS_SHIFT", "NO_IDORDER", "NO_TS", "KT_KINDS", "FOLDS", "DROP",
                                                   "QM_TRAIN_ONLY", "OMP_NUM_THREADS", "SLURM_JOB_ID")},
           "time": {"start": t0, "end": time.time()}, "captures": captured}
    h = L.write_record([rec], rec_path)
    st = [c.get("status") for c in captured]
    print(f"s9_cpu_launch {name}: captures {st}; record sha256 {h}", flush=True)
    if not st or any(s != "exact" for s in st):
        raise SystemExit(f"s9_cpu_launch: raw capture missing or not exact: {st}")
    main_f = {c["file"].replace("_test_fold", "_test_strict_fold") for c in captured if "_test_fold" in c["file"]}
    strict_f = {c["file"] for c in captured if "_test_strict_fold" in c["file"]}
    if not main_f or main_f != strict_f:
        raise SystemExit("s9_cpu_launch: a test export without its strict export (KT_KINDS / --kinds test,test_strict; "
                         "append 3, 6.11)")


if __name__ == "__main__":
    main()
