"""Node names use consistent pseudonyms. Supply consistently relabelled reference metadata in an isolated kit.
Without it the historical node comparison cannot be certified. No machine map is shipped.

Paper 5 check C0 (registration 3.1, rule as amended by append 1): the current probe code reproduces the v1 probe
predictions on the ASSISTments 2017 G arm, fold 0, seed 0. The reference host is
node-delta. Compares keys, labels and predictions only; prints no AUC.
Pass: same keys and labels, and bitwise-identical predictions if the C0 job ran on node-delta, otherwise a
largest absolute difference <= 1e-6.
python -I c0_check.py <kit> <node the C0 job ran on (from its log name logs/p5c_c0_assist2017_f0_<job>_<node>.out)>"""
import sys
from pathlib import Path
import numpy as np
k = Path(sys.argv[1]); node = sys.argv[2]; same_node = node == "node-delta"; ok = True
for kind in ("valid", "test"):
    a = np.load(k / f"ours_results/gt/assist2017_gt70_question_s_full_{kind}_fold0.npy")
    b = np.load(k / f"ours_results/p5/probe_check/assist2017_gt70_question_p5_c0_{kind}_fold0.npy")
    same_keys = a.shape == b.shape and bool((a[0] == b[0]).all() and (a[1] == b[1]).all() and (a[3] == b[3]).all())
    d = np.abs(a[2] - b[2]) if same_keys else np.array([np.inf])
    bit = same_keys and bool((a[2] == b[2]).all())
    passed = same_keys and (bit if same_node else float(d.max()) <= 1e-6)
    ok &= passed
    print(f"{kind}: keys/labels equal {same_keys}, bitwise equal {bit}, max |dp| {d.max():.3g}, rule {'bitwise' if same_node else '<= 1e-6'}, pass {passed}")
print(f"C0 job node {node} | C0", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
