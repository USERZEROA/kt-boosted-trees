"""Use an isolated kit as the first argument. Write selections outside this source tree.

Paper 5, S3 stage-2 selection. For each benchmark x model, the configuration with the highest fold-0 VALIDATION AUC,
computed here from the saved validation predictions (no JSON, log or test file is read). Writes the choice and the
fold 1-4 commands. Ties: the smaller learning rate / depth, then the default dropout / colsample.
python -I select_tune.py <kit> <out json>"""
import json, re, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
k = Path(sys.argv[1]); best = {}
for f in sorted((k / "ours_results/p5/tune/plugin_pred").glob("*_none_p5tune_lr*_valid_fold0.npy")):
    m = re.match(r"(.+_gt70)_(akt|simplekt)_none_p5tune_lr([0-9.e-]+)_do(def|[0-9.]+)_valid_fold0\.npy", f.name)
    v = np.load(f); auc = roc_auc_score(v[3], v[2])
    key = (m[1], m[2]); cand = (auc, -float(m[3]), m[4] == "def", m[3], m[4])
    if key not in best or cand[:3] > best[key][:3]:
        best[key] = cand
for f in sorted((k / "ours_results/p5/probe_tune").glob("*_question_p5tune_d*_c*_valid_fold0.npy")):
    m = re.match(r"(.+_gt70)_question_p5tune_d(\d+)_c([0-9.]+)_valid_fold0\.npy", f.name)
    v = np.load(f); auc = roc_auc_score(v[3], v[2])
    key = (m[1], "probe"); cand = (auc, -int(m[2]), m[3] == "0.7", m[2], m[3])
    if key not in best or cand[:3] > best[key][:3]:
        best[key] = cand
out = {f"{d}|{mo}": {"valid_auc_fold0": c[0], "setting": [c[3], c[4]]} for (d, mo), c in best.items()}
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(f"{len(out)} selections written to {sys.argv[2]} (validation AUCs are in the file; nothing else is read)")
