"""Node names use consistent pseudonyms. Supply consistently relabelled reference metadata in an isolated kit.
Without it the historical node comparison cannot be certified. No machine map is shipped.

Paper 5 append 4, section 2.1: check C0 extended to all 40 (benchmark, fold) cells (generalises p5/c0_check.py).

For every cell the v1 full-probe prediction files ours_results/gt/<ds>_gt70_question_s_full_{valid,test}_fold<k>.npy are
compared with the reference rerun of the registered code: ours_results/p5/ref_rerun/<ds>_gt70_question_p5_ref_<kind>_
fold<k>.npy (Slurm job name p5c_a4ref_<ds>_f<k>, submit_cpu_a4.sh); AS2017 fold 0 reuses C0
(ours_results/p5/probe_check/assist2017_gt70_question_p5_c0_<kind>_fold0.npy, job p5c_c0_assist2017_f0).
Only keys, labels and predictions are compared: equality and the largest absolute difference. No AUC and no other label
statistic is computed. The node a job ran on is read from the NAME of its Slurm log, logs/<job name>_<job id>_<node>.out
(ours_cpu.sbatch); no log is opened.
A cell passes when both kinds have the same shape, keys (rows 0, 1) and labels (row 3), bitwise-identical predictions
(row 2), and every log of the job names the reference node of the cell (append 4, section 2.1). The C0 rule of
c0_check.py (|dp| <= 1e-6 off the reference node) is reported alongside as c0_rule, for information.
Append 4: a cell that does not pass uses this rerun's full probe for all its paired differences (deviation).
Writes <out> (JSON: one entry per cell, the failed cells, and size / mtime / SHA-256 of every file opened).
python -I c0_all.py <kit> --out <json>          exit code 0 = all 40 cells pass
"""
import argparse
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

DS = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m"]
REF = {"assist2017": ("delta", "delta", "delta", "rho", "rho"), "algebra2005": ("rho", "rho", "rho", "sigma", "sigma"), "assist2009": ("sigma", "tau", "tau", "tau", "tau"),
       "nips_task34": ("tau", "kappa", "kappa", "kappa", "kappa"), "ednet": ("kappa", "delta", "delta", "phi", "omega"), "assist2012": ("phi", "omega", "omega", "omega", "omega"),
       "bridge2algebra2006": ("phi", "sigma", "omega", "kappa", "kappa"), "xes3g5m": ("omega", "omega", "kappa", "phi", "omega")}
KINDS = ("valid", "test")


def meta(p):
    st = p.stat()
    return {"file": str(p), "size": st.st_size, "mtime": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def nodes_of(logs, job):
    pat = re.compile(rf"^{re.escape(job)}_(\d+)_(.+)\.out$")
    return sorted({(int(m[1]), m[2]) for p in logs.glob(f"{job}_*.out") if (m := pat.match(p.name))})


def compare(a, b):
    same = a.shape == b.shape and a.shape[0] == 4 and bool((a[0] == b[0]).all() and (a[1] == b[1]).all() and (a[3] == b[3]).all())
    bit = same and a.dtype == b.dtype and bool(np.array_equal(a[2], b[2])) and a[2].tobytes() == b[2].tobytes()
    dmax = float(np.abs(a[2] - b[2]).max()) if same and a.shape[1] else (0.0 if same else float("inf"))
    return {"shape_v1": list(a.shape), "shape_rerun": list(b.shape), "keys_labels_equal": same, "bitwise_equal": bit, "max_abs_dp": dmax}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("kit"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    K = Path(a.kit); R = K / "ours_results"; logs = K / "logs"
    cells, opened, failed = [], [], []
    for ds in DS:
        for k in range(5):
            c0 = ds == "assist2017" and k == 0
            job = "p5c_c0_assist2017_f0" if c0 else f"p5c_a4ref_{ds}_f{k}"
            ref_node = f"node-{REF[ds][k]}"
            runs = nodes_of(logs, job)
            on_ref = bool(runs) and all(n == ref_node for _, n in runs)
            cell = {"benchmark": ds, "fold": k, "job_name": job, "reference_node": ref_node,
                    "job_logs": [{"job_id": j, "node": n} for j, n in runs], "on_reference_node": on_ref, "kinds": {}}
            ok_all = True
            for kind in KINDS:
                v1 = R / "gt" / f"{ds}_gt70_question_s_full_{kind}_fold{k}.npy"
                rr = (R / "p5" / "probe_check" / f"assist2017_gt70_question_p5_c0_{kind}_fold0.npy" if c0
                      else R / "p5" / "ref_rerun" / f"{ds}_gt70_question_p5_ref_{kind}_fold{k}.npy")
                if not (v1.exists() and rr.exists()):
                    cell["kinds"][kind] = {"missing": [str(p) for p in (v1, rr) if not p.exists()]}; ok_all = False
                    continue
                A, B = np.load(v1), np.load(rr); opened += [meta(v1), meta(rr)]
                r = compare(A, B); cell["kinds"][kind] = r
                ok_all &= r["bitwise_equal"]
            cell["pass"] = bool(ok_all and on_ref)
            ks = cell["kinds"].values()
            cell["c0_rule"] = bool(all("missing" not in r and r["keys_labels_equal"] for r in ks) and
                                   all(r["bitwise_equal"] if on_ref else r["max_abs_dp"] <= 1e-6 for r in ks))
            cells.append(cell)
            if not cell["pass"]:
                failed.append(f"{ds} f{k}")
            print(f"{ds} fold {k}: node {[n for _, n in runs] or 'unknown'} (reference {ref_node}) | "
                  + " | ".join(f"{kind}: " + ("missing" if "missing" in r else f"keys/labels equal {r['keys_labels_equal']}, bitwise {r['bitwise_equal']}, max |dp| {r['max_abs_dp']:.3g}")
                               for kind, r in cell["kinds"].items()) + f" | {'PASS' if cell['pass'] else 'FAIL'}", flush=True)
    out = {"script": "p5/c0_all.py", "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "written": datetime.datetime.now().isoformat(), "n_cells": len(cells), "n_pass": sum(c["pass"] for c in cells),
           "failed": failed, "cells": cells, "files_opened": opened}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"C0 extended: {out['n_pass']}/{len(cells)} cells pass" + (f"; failed: {', '.join(failed)}" if failed else ""), flush=True)
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
