"""kt8 + a further set of relation / pace features and a slightly larger booster; same pyKT protocol and folds.

Extra features at position t (history = positions < t of the same row):
  concept relations: accuracy weighted by the similarity of past questions' main concepts to the current one
    (dataset's KC-content embeddings), and its residual against training-fold concept difficulty;
  sharper / broader question similarity weights (sim^8, sim^1), the same over the last 20 interactions only;
  session pace: log time since the session started, mean log gap inside the session, and in-session accuracy on the
    current main concept; decayed similarity-weighted residual against training-fold question difficulty.
Booster: depth 8, eta 0.03, min_child_weight 20, colsample 0.7 (chosen a priori, early stopping on the validation fold).

python -I kt9_rich2.py <pyKT data dir> <dataset> <q content emb> <q analysis emb> <kc content emb> [--out kt_results]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kt1_gbdt as K  # noqa: E402
import kt7_semantic as K7  # noqa: E402
import kt8_rich as K8  # noqa: E402

EXTRA2 = ["csem_wacc", "csem_wres", "sem8_wacc", "sem1_wacc", "sem_wacc_last20", "sem_wres_decay", "log_t_sess", "sess_mean_gap",
          "sess_c_acc", "sess_c_n"]


@nb.njit(cache=True)
def _extra2_row(c, q, r, sm, ts, S, CS, q_te, c_te, out, k0, gq):
    L = c.shape[0]
    k = k0
    for t in range(L):
        if c[t] < 0:
            break
        if t >= 1 and sm[t] == 1 and r[t] >= 0:
            qt = q[t]; ct = c[t]
            x = out[k]
            sess_start = 0
            for j in range(1, t + 1):
                if ts[j] >= 0 and ts[j - 1] >= 0 and ts[j] - ts[j - 1] > 3600.0:
                    sess_start = j
            cw = 0.0; cwr = 0.0; cwres = 0.0; w8 = 0.0; w8r = 0.0; w1 = 0.0; w1r = 0.0; wl = 0.0; wlr = 0.0
            wdres = 0.0; wd = 0.0; scn = 0.0; scc = 0.0; gsum = 0.0; gn = 0.0
            for j in range(t):
                if r[j] < 0 or q[j] < 0 or c[j] < 0:
                    continue
                cs = CS[ct, c[j]]
                if cs > 0:
                    w = cs * cs * cs * cs
                    cw += w; cwr += w * r[j]; cwres += w * (r[j] - c_te[c[j]])
                s = S[gq[qt], gq[q[j]]]
                if s > 0:
                    s2 = s * s; s4 = s2 * s2
                    w8 += s4 * s4; w8r += s4 * s4 * r[j]; w1 += s; w1r += s * r[j]
                    if t - j <= 20:
                        wl += s4; wlr += s4 * r[j]
                    dec = 0.95 ** (t - j)
                    wd += s4 * dec; wdres += s4 * dec * (r[j] - q_te[q[j]])
                if j >= sess_start:
                    if c[j] == ct:
                        scn += 1; scc += r[j]
                    if j > sess_start and ts[j] >= 0 and ts[j - 1] >= 0:
                        gsum += np.log1p(max(ts[j] - ts[j - 1], 0.0)); gn += 1
            x[0] = (cwr + 0.7 * 0.5) / (cw + 0.5); x[1] = cwres / (cw + 0.5)
            x[2] = (w8r + 0.7 * 0.5) / (w8 + 0.5); x[3] = (w1r + 0.7 * 0.5) / (w1 + 0.5); x[4] = (wlr + 0.7 * 0.5) / (wl + 0.5)
            x[5] = wdres / (wd + 0.5)
            x[6] = np.log1p(max(ts[t] - ts[sess_start], 0.0)) if (ts[t] >= 0 and ts[sess_start] >= 0) else np.nan
            x[7] = gsum / gn if gn > 0 else np.nan
            x[8] = (scc + 0.7) / (scn + 1); x[9] = scn
            k += 1
    return k


def build4(rows, tss, tabs, ncon, nq, S, P, S2, CS):
    X, y, ro, po = K8.build3(rows, tss, tabs, ncon, nq, S, P, S2)
    gq = (K7.GQ if K7.GQ is not None else np.arange(S.shape[0], dtype=np.int64))
    total = sum(len(r[4]) for r in rows)
    Z = np.full((total, len(EXTRA2)), np.nan, np.float32)
    k = 0
    for (c, q, kc, nkc, r, sm, f), ts in zip(rows, tss):
        k = _extra2_row(c, q, r, sm, ts, S, CS, tabs[1], tabs[0], Z, k, gq)
    assert k == len(X)
    return np.hstack([X, Z[:k]]), y, ro, po


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir"); ap.add_argument("dataset"); ap.add_argument("emb"); ap.add_argument("emb2"); ap.add_argument("cemb")
    ap.add_argument("--out", default="kt_results"); ap.add_argument("--tag", default="rich2")
    a = ap.parse_args()
    d = Path(a.data_dir) / a.dataset
    t0 = time.time()
    tv = pd.read_csv(d / "train_valid_sequences_quelevel.csv")
    tests = {k: pd.read_csv(d / f"{k}_sequences_quelevel.csv") for k in ("test", "test_window")}
    tv_rows = K.parse(tv, "question"); tv_ts = K8.parse_ts(tv)
    test_rows = {k: K.parse(v, "question") for k, v in tests.items()}; test_ts = {k: K8.parse_ts(v) for k, v in tests.items()}
    allr = tv_rows + test_rows["test"] + test_rows["test_window"]
    ncon = int(max((r[2][r[2] >= 0].max() if (r[2] >= 0).any() else 0) for r in allr)) + 1
    nq = max(int(max(r[1].max() for r in allr)) + 1, 1)
    E, S = K8.sim_from(a.emb, nq)
    Ec = E - E.mean(0)
    P = (Ec @ np.linalg.svd(Ec, full_matrices=False)[2][:8].T).astype(np.float32)
    S2 = K8.sim_from(a.emb2, nq)[1]
    CS = K8.sim_from(a.cemb, ncon)[1]
    print(f"{a.dataset}: {len(tv_rows)} rows, {nq} questions, {ncon} concepts, prepared in {time.time() - t0:.0f}s", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.dataset}_question_{a.tag}"
    res = {k: [] for k in tests}
    for fold in range(5):
        idx_tr = [i for i, r in enumerate(tv_rows) if r[6] != fold]; idx_va = [i for i, r in enumerate(tv_rows) if r[6] == fold]
        tr = [tv_rows[i] for i in idx_tr]
        tabs = K.te_tables(tr, ncon, nq)
        Xs, ys = [], []
        for inner in range(5):
            if inner == fold:
                continue
            ip = [i for i in idx_tr if tv_rows[i][6] == inner]
            rest = [r for r in tr if r[6] != inner]
            Xp, yp, _, _ = build4([tv_rows[i] for i in ip], [tv_ts[i] for i in ip], K.te_tables(rest, ncon, nq), ncon, nq, S, P, S2, CS)
            Xs.append(Xp); ys.append(yp)
        Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
        Xva, yva, vro, vpo = build4([tv_rows[i] for i in idx_va], [tv_ts[i] for i in idx_va], tabs, ncon, nq, S, P, S2, CS)
        params = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": __import__("os").environ.get("XGB_DEVICE", "cuda"), "max_depth": 8,
                  "eta": 0.03, "subsample": 0.8, "colsample_bytree": 0.7, "min_child_weight": 20, "lambda": 2.0}
        dva = xgb.DMatrix(Xva, yva)
        bst = xgb.train(params, xgb.DMatrix(Xtr, ytr), 8000, evals=[(dva, "valid")], early_stopping_rounds=150, verbose_eval=False)
        it = (0, bst.best_iteration + 1)
        np.save(out / f"{tag}_valid_fold{fold}.npy", np.stack([vro, vpo, bst.predict(dva, iteration_range=it), yva]))
        line = f"fold {fold}: best round {bst.best_iteration + 1} valid AUC {bst.best_score:.4f}"
        for kind, rows in test_rows.items():
            Xte, yte, ro, po = build4(rows, test_ts[kind], tabs, ncon, nq, S, P, S2, CS)
            p = bst.predict(xgb.DMatrix(Xte), iteration_range=it)
            res[kind].append((roc_auc_score(yte, p), accuracy_score(yte, p >= 0.5)))
            np.save(out / f"{tag}_{kind}_fold{fold}.npy", np.stack([ro, po, p, yte]))
            line += f" | {kind} AUC {res[kind][-1][0]:.4f} ACC {res[kind][-1][1]:.4f}"
        print(line + f" ({time.time() - t0:.0f}s)", flush=True)
    summ = {k: {"auc": float(np.mean([x[0] for x in v])), "acc": float(np.mean([x[1] for x in v]))} for k, v in res.items()}
    print(json.dumps(summ, indent=1))
    json.dump(summ, open(out / f"{tag}_summary.json", "w"))
    names = K.FEATS + K7.SEM + K8.EXTRA + EXTRA2
    imp = bst.get_score(importance_type="total_gain")
    print("top features:", ", ".join(names[int(k[1:])] for k, _ in sorted(imp.items(), key=lambda kv: -kv[1])[:20]))


if __name__ == "__main__":
    main()
