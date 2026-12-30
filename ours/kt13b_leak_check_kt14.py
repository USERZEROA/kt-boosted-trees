"""For the study's KC audit pass kc_q kc_q kc_c after the dataset name. Use a private working directory.

Future-invariance test for every feature of the kt11 / kt12 models (leakage check).

For sampled test rows: pick a cut u, flip all responses at positions >= u (r -> 1 - r), recompute the features, and
check that the features of every evaluated position t <= u are bit-identical. Any difference means a feature at t
depends on the response at t or later. Training-side tables (difficulty, transition statistics) are fixed from the
training folds, as at test time.

python -I kt13b_leak_check_kt14.py <pyKT data dir> <dataset> <q emb|kc_q> <q emb2|kc_q> <kc emb|kc_c> [n_rows]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kt1_gbdt as K  # noqa: E402
import kt8_rich as K8  # noqa: E402
import kt9_rich2 as K9  # noqa: E402
import kt14_pairs2 as K11  # noqa: E402  (kt14 keys)

data_dir, ds, e1, e2, ec = sys.argv[1:6]
n_rows = int(sys.argv[6]) if len(sys.argv) > 6 else 300
d = Path(data_dir) / ds
if e1 == "kc_q":                                       # same similarity construction as kt12_generic
    sys.argv = [sys.argv[0], data_dir, ds]
    import kt12_generic  # noqa: F401  (patches K8.sim_from / parse_ts; its main only runs as a script)
tv = pd.read_csv(d / "train_valid_sequences_quelevel.csv"); te = pd.read_csv(d / "test_sequences_quelevel.csv")
tv_rows = K.parse(tv, "question"); te_rows = K.parse(te, "question")
tv_ts = K8.parse_ts(tv); te_ts = K8.parse_ts(te)
allr = tv_rows + te_rows
ncon = int(max((r[2][r[2] >= 0].max() if (r[2] >= 0).any() else 0) for r in allr)) + 1
nq = max(int(max(r[1].max() for r in allr)) + 1, 1)
E, S = K8.sim_from(e1, nq)
Ec = E - E.mean(0)
P = (Ec @ np.linalg.svd(Ec, full_matrices=False)[2][:8].T).astype(np.float32)
S2 = K8.sim_from(e2, nq)[1]; CS = K8.sim_from(ec, ncon)[1]
tr = [r for r in tv_rows if r[6] != 0]
tabs = K.te_tables(tr, ncon, nq)
Ktr, ytr, _ = K11.keys(tr, S, nq)
ptabs = K11.tables(Ktr, ytr)


def feats(rows, tss):
    X, y, ro, po = K9.build4(rows, tss, tabs, ncon, nq, S, P, S2, CS)
    Kk, _, qt = K11.keys(rows, S, nq)
    return np.hstack([X, K11.lookup(ptabs, Kk, tabs[1][qt])]), po


rng = np.random.default_rng(0)
pick = rng.choice(len(te_rows), size=min(n_rows, len(te_rows)), replace=False)
bad = 0; checked = 0
for i in pick:
    c, q, kc, nkc, r, sm, f = te_rows[i]
    L = int((c >= 0).sum())
    if L < 4:
        continue
    u = int(rng.integers(2, L))
    X0, p0 = feats([te_rows[i]], [te_ts[i]])
    r2 = r.copy(); m = np.arange(len(r)) >= u; r2[m & (r >= 0)] = 1 - r[m & (r >= 0)]
    X1, p1 = feats([(c, q, kc, nkc, r2, sm, f)], [te_ts[i]])
    keep = p0 <= u
    same = np.array_equal(np.nan_to_num(X0[keep], nan=-999.0), np.nan_to_num(X1[keep], nan=-999.0))
    checked += int(keep.sum())
    if not same:
        bad += 1
        diff = np.flatnonzero((np.nan_to_num(X0[keep], nan=-999) != np.nan_to_num(X1[keep], nan=-999)).any(0))
        print(f"row {i}: cut {u}: features differ at columns {diff.tolist()}", flush=True)
print(f"{ds}: {len(pick)} test rows, {checked} positions at or before the cut checked, rows with any difference: {bad}")
# positive control: flipping PAST responses (positions < u) must change the features at u (the test can see a change)
moved = 0; tried = 0
for i in pick:
    c, q, kc, nkc, r, sm, f = te_rows[i]
    L = int((c >= 0).sum())
    if L < 4:
        continue
    u = int(rng.integers(2, L))
    X0, p0 = feats([te_rows[i]], [te_ts[i]])
    r2 = r.copy(); m = np.arange(len(r)) < u; r2[m & (r >= 0)] = 1 - r[m & (r >= 0)]
    X1, p1 = feats([(c, q, kc, nkc, r2, sm, f)], [te_ts[i]])
    at = p0 == u
    if at.any():
        tried += 1
        moved += int(not np.array_equal(np.nan_to_num(X0[at], nan=-999.0), np.nan_to_num(X1[at], nan=-999.0)))
print(f"positive control: flipping past responses changed the features at the cut in {moved} of {tried} rows")
