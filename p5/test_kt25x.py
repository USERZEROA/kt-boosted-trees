"""Offline CPU test. From the source root run python -I -B p5/test_kt25x.py.
No positional arguments. Synthetic inputs and derived files live only in a new temporary directory.

Synthetic fixture tests of p5/kt25x_factorial.py (registration section 7.2). No real data is read.

On a synthetic pyKT question-level dataset (timestamps, questions with one or two KCs, 5 folds, a test file):
 1  the logistic x Best-LR+ cell is bitwise identical to ours/kt25_bestlrplus.py (validation and test predictions, fold 0)
 2  the 16 population columns equal an independent recomputation along kt14_pairs2.main (K9.build4 positions, inner-fold
    tables for training rows, all training rows for validation / test rows), for training, validation and test rows
 3  the dense Best-LR+ form: n-gram code recomputed from the responses; KC window columns = mean over the question's KCs of
    the sparse per-KC columns; item / total / accuracy columns copied exactly
 4  all four cells write predictions on exactly kt25's scored keys, with probabilities in (0, 1); --lr_grid full writes
    the logistic x Best-LR+ cell with 12 fits
 5  no line of the run's output reports a test AUC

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
import pandas as pd

HERE = Path(__file__).resolve().parent; OURS = HERE.parent / "ours"
OK = []


def check(name, cond, info=""):
    OK.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)


# ---------------------------------------------------------------- synthetic dataset
rng = np.random.default_rng(11)
NQ, NC = 60, 12
q2k = {q: sorted(set(rng.choice(NC, size=1 + int(rng.random() < 0.35), replace=False).tolist())) for q in range(NQ)}
diff = rng.normal(0, 1, NQ)
data = W / "data" / "syn"; data.mkdir(parents=True)


def row(uid, fold, t0):
    n = int(rng.integers(15, 120)); ab = rng.normal()
    qs = rng.integers(0, NQ, n); rs = (rng.random(n) < 1 / (1 + np.exp(-(ab - diff[qs])))).astype(int)
    gaps = rng.choice([0, 20_000, 600_000, 90_000_000, 3 * 86_400_000], size=n, p=[0.1, 0.4, 0.3, 0.15, 0.05])
    ts = t0 + np.cumsum(gaps); pad = 200 - n
    f = lambda v: ",".join(map(str, list(v) + [-1] * pad))
    cs = ",".join(["_".join(map(str, q2k[int(q)])) for q in qs] + ["-1"] * pad)
    return f"{fold},{uid},\"{f(qs)}\",\"{cs}\",\"{f(rs)}\",\"{f(ts)}\",\"{f([1] * n)}\""


hdr = "fold,uid,questions,concepts,responses,timestamps,selectmasks"
tv = [row(u, u % 5, 1_600_000_000_000 + int(rng.integers(0, 10 ** 9))) for u in range(150)]
te = [row(1000 + u, -1, 1_600_000_000_000 + int(rng.integers(0, 10 ** 9))) for u in range(40)]
(data / "train_valid_sequences_quelevel.csv").write_text("\n".join([hdr] + tv) + "\n")
(data / "test_sequences_quelevel.csv").write_text("\n".join([hdr] + te) + "\n")
env = dict(os.environ, TS_SHIFT="3", XGB_DEVICE="cpu", OMP_NUM_THREADS="2")

# ---------------------------------------------------------------- runs
(W / "kt25").mkdir()                                  # kt25 does not create its output folder
r1 = subprocess.run([sys.executable, "-I", "-B", str(OURS / "kt25_bestlrplus.py"), str(data.parent), "syn", "--folds", "0", "--kinds", "test",
                     "--out", str(W / "kt25")], capture_output=True, text=True, env=env, cwd=str(OURS))   # its synthetic AUC lines are not shown
check("kt25 reference run", r1.returncode == 0, r1.stderr[-400:])
r2 = subprocess.run([sys.executable, "-I", "-B", str(HERE / "kt25x_factorial.py"), str(data.parent), "syn", "--folds", "0", "--kinds", "test",
                     "--out", str(W / "x"), "--dump", str(W / "dump")], capture_output=True, text=True, env=env, cwd=str(OURS))
check("kt25x run, all four cells", r2.returncode == 0, r2.stderr[-800:])
r3 = subprocess.run([sys.executable, "-I", "-B", str(HERE / "kt25x_factorial.py"), str(data.parent), "syn", "--folds", "0", "--kinds", "test",
                     "--out", str(W / "xf"), "--cells", "lr_blr", "--lr_grid", "full"], capture_output=True, text=True, env=env, cwd=str(OURS))
check("kt25x run, --lr_grid full", r3.returncode == 0, r3.stderr[-800:])

# ---------------------------------------------------------------- 1 bitwise identity with kt25
same = True
for kind in ("valid", "test"):
    A = np.load(W / "kt25" / f"syn_question_bestlrplus_{kind}_fold0.npy"); B = np.load(W / "x" / f"syn_question_p5x_lr_blr_{kind}_fold0.npy")
    same &= A.shape == B.shape and bool((A == B).all())
check("1 logistic x Best-LR+ cell bitwise identical to kt25 (valid, test)", same)

# ---------------------------------------------------------------- 2 population columns, independent recomputation (kt14 main)
sys.path.insert(0, str(OURS))
import kt1_gbdt as K  # noqa: E402
import kt8_rich as K8  # noqa: E402
import kt9_rich2 as K9  # noqa: E402
import kt14_pairs2 as K14  # noqa: E402
os.environ["TS_SHIFT"] = "3"
_argv = sys.argv; sys.argv = [_argv[0], str(data.parent), "syn"]
import kt12b_generic as G  # noqa: E402
sys.argv = _argv
tvdf = pd.read_csv(data / "train_valid_sequences_quelevel.csv"); tedf = pd.read_csv(data / "test_sequences_quelevel.csv")
tv_rows = K.parse(tvdf, "question"); tv_ts = K8.parse_ts(tvdf); te_rows = K.parse(tedf, "question"); te_ts = K8.parse_ts(tedf)
allr = tv_rows + te_rows
ncon = int(max((r[2][r[2] >= 0].max() if (r[2] >= 0).any() else 0) for r in allr)) + 1
nq = max(int(max(r[1].max() for r in allr)) + 1, 1)
G.set_gq(nq)
E, S = K8.sim_from("kc_q", nq); Ec = E - E.mean(0)
P8 = (Ec @ np.linalg.svd(Ec, full_matrices=False)[2][:8].T).astype(np.float32)
S2 = K8.sim_from("kc_q", nq)[1]; CS = K8.sim_from("kc_c", ncon)[1]
fold = 0
idx_tr = [i for i, r in enumerate(tv_rows) if r[6] != fold]; idx_va = [i for i, r in enumerate(tv_rows) if r[6] == fold]
tr = [tv_rows[i] for i in idx_tr]
tabs = K.te_tables(tr, ncon, nq); Ktr, ytr_k, _ = K14.keys(tr, S, nq); ptabs = K14.tables(Ktr, ytr_k)


def ref_block(rows, tss, tabs_kt, pt):
    X, y, ro, po = K9.build4(rows, tss, tabs_kt, ncon, nq, S, P8, S2, CS)
    Kk, yk, qt = K14.keys(rows, S, nq)
    assert len(Kk) == len(X) and (yk == y).all()
    return ro, po, K14.lookup(pt, Kk, tabs_kt[1][qt])


ref_tr = {}
for inner in range(5):
    if inner == fold:
        continue
    ip = [i for i in idx_tr if tv_rows[i][6] == inner]; rest = [r for r in tr if r[6] != inner]
    Kr, yr, _ = K14.keys(rest, S, nq)
    ro, po, F = ref_block([tv_rows[i] for i in ip], [tv_ts[i] for i in ip], K.te_tables(rest, ncon, nq), K14.tables(Kr, yr))
    for j, (a_, b_) in enumerate(zip(ro, po)):
        ref_tr[(ip[a_], int(b_))] = F[j]
ro_v, po_v, F_v = ref_block([tv_rows[i] for i in idx_va], [tv_ts[i] for i in idx_va], tabs, ptabs)
ro_t, po_t, F_t = ref_block(te_rows, te_ts, tabs, ptabs)


def eq(a, b):
    return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))


dk = {k: (np.load(W / "dump" / f"keys_{k}_fold0.npy"), np.load(W / "dump" / f"pop_{k}_fold0.npy")) for k in ("train", "valid", "test")}
kt_tr = np.array([ref_tr[(idx_tr[int(a)], int(b))] for a, b in zip(*dk["train"][0])])
kv = {(int(a), int(b)): F_v[j] for j, (a, b) in enumerate(zip(ro_v, po_v))}; kt_v = np.array([kv[(int(a), int(b))] for a, b in zip(*dk["valid"][0])])
kt = {(int(a), int(b)): F_t[j] for j, (a, b) in enumerate(zip(ro_t, po_t))}; kt_t = np.array([kt[(int(a), int(b))] for a, b in zip(*dk["test"][0])])
check("2 population columns = kt14 recomputation (train, valid, test)",
      eq(kt_tr, dk["train"][1]) and eq(kt_v, dk["valid"][1]) and eq(kt_t, dk["test"][1])
      and len(ref_tr) == dk["train"][1].shape[0] and len(kv) == dk["valid"][1].shape[0],
      f"rows {dk['train'][1].shape[0]}/{dk['valid'][1].shape[0]}/{dk['test'][1].shape[0]}, NaN share {np.isnan(dk['valid'][1]).mean():.2f}")

# ---------------------------------------------------------------- 3 dense Best-LR+ form
import kt25_bestlrplus as B25  # noqa: E402
ch = json.load(open(W / "x" / "syn_question_p5x_choices_fold0.json"))
st = B25.SETTINGS[ch["lr_blr"]["setting"]]; rbar = ch["r_bar"]
va = [tv_rows[i] for i in idx_va]; va_ts = [tv_ts[i] for i in idx_va]
Xv, yv, rv, pv = B25.design(va, va_ts, nq, ncon, rbar, st)
Dd = np.load(W / "dump" / "dense_xgb_blr_valid_fold0.npy")
o = B25.layout(nq, ncon); Xc = Xv.tocsr()
code = []
for i, t in zip(rv, pv):
    r = va[i][4]; c_ = 0
    for s in range(t):
        c_ = ((2 * c_) % (B25.NGC - 1)) + r[s]
    code.append(B25.NGC - 1 if t < B25.NG else c_)
okc = bool((Dd[:, 2] == np.array(code)).all())
kca = np.zeros((len(rv), 5)); kcw = np.zeros((len(rv), 5)); rf = np.zeros(len(rv)); rr_ = np.zeros(len(rv)); pp = np.zeros(len(rv))
for k in range(len(rv)):
    for j in range(Xc.indptr[k], Xc.indptr[k + 1]):
        cidx, v = Xc.indices[j], Xc.data[j]
        if o["kca"] <= cidx < o["kcw"]:
            kca[k, (cidx - o["kca"]) % 5] += v
        elif o["kcw"] <= cidx < o["ita"]:
            kcw[k, (cidx - o["kcw"]) % 5] += v
        elif o["rf"] <= cidx < o["rr"]:
            rf[k] += v
        elif o["rr"] <= cidx < o["pp"]:
            rr_[k] += v
        elif o["pp"] <= cidx < o["n"]:
            pp[k] += v
nk = np.array([va[i][3][t] for i, t in zip(rv, pv)], float)
exp = np.column_stack([kca / nk[:, None], kcw / nk[:, None], rf / nk, rr_ / nk, pp / nk])
okk = bool(np.allclose(Dd[:, 24:37], exp, rtol=0, atol=1e-12))
okq = bool((Dd[:, 0] == np.array([va[i][1][t] for i, t in zip(rv, pv)])).all() and (Dd[:, 1] == np.array([va[i][2][t, 0] for i, t in zip(rv, pv)])).all())
oks = bool((Dd[:, 3:24] == Xc[:, o["ita"]:o["avg"] + 1].toarray()).all()) and bool((Dd[:, 37] == nk).all())
check("3 dense form: n-gram code, KC means, item/total/accuracy, ids", okc and okk and okq and oks, f"code {okc} kc {okk} ids {okq} shared {oks}")
check("3 multi-KC positions present in the check", bool((nk > 1).sum() > 0), f"{int((nk > 1).sum())} of {len(nk)}")

# ---------------------------------------------------------------- 4 all cells, keys, probabilities; full grid
ref_keys = {k: np.load(W / "kt25" / f"syn_question_bestlrplus_{k}_fold0.npy")[:2] for k in ("valid", "test")}
good = True
for cell in ("lr_blr", "lr_blrpop", "xgb_blr", "xgb_blrpop"):
    for k in ("valid", "test"):
        A = np.load(W / "x" / f"syn_question_p5x_{cell}_{k}_fold0.npy")
        good &= bool((A[:2] == ref_keys[k]).all() and ((A[2] > 0) & (A[2] < 1)).all() and (A[3] == np.load(W / "kt25" / f"syn_question_bestlrplus_{k}_fold0.npy")[3]).all())
check("4 four cells on kt25's keys and labels, p in (0, 1)", good)
chf = json.load(open(W / "xf" / "syn_question_p5x_full_choices_fold0.json"))
check("4 --lr_grid full: 12 fits, prediction files with suffix _full",
      len(chf["lr_blr"]["fits"]) == 12 and (W / "xf" / "syn_question_p5x_lr_blr_full_test_fold0.npy").exists(), str(len(chf["lr_blr"]["fits"])))
check("4 kt25 procedure: 6 fits (4 settings at C = 1, then C in {0.1, 10})", len(ch["lr_blr"]["fits"]) == 6 and len(ch["lr_blrpop"]["fits"]) == 6)

# ---------------------------------------------------------------- 5 no test AUC printed
txt = r2.stdout + r2.stderr + r3.stdout + r3.stderr
bad = [l for l in txt.splitlines() if "test" in l.lower() and "auc" in l.lower()]
check("5 no test AUC in the output", not bad, "; ".join(bad[:3]))

print(f"{sum(OK)}/{len(OK)} checks passed")
sys.exit(0 if all(OK) else 1)
