"""kt7 (kt1 + question relations) + timing and more relation features; same pyKT protocol and folds.

Extra features at position t (history = positions < t of the same row; all inputs are in pyKT's sequence files or
the dataset's own metadata):
  timing (timestamps column): log gap to the previous interaction, position and accuracy inside the current session
  (gap > 1 h starts a new session), number of sessions so far, log time since the last attempt of the same question,
  log time since the row started, log time since the most similar past question;
  relations: second and third most similar past questions (similarity, result), decayed similarity-weighted accuracy
  (w = sim^4 * 0.95^(t-j)), similarity-weighted accuracy inside the current session, and the same max / result /
  weighted accuracy using the solution-analysis embeddings (a second, independent view of question similarity).

python -I kt8_rich.py <pyKT data dir> <dataset> <content emb json> [--emb2 analysis emb json] [--out kt_results] [--tag rich]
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

EXTRA = ["log_dt_prev", "sess_pos", "sess_acc", "n_sess", "log_t_since_q", "log_t_since_start", "log_t_since_sim",
         "sim2", "r2_sim", "sim3", "r3_sim", "sem_wacc_decay", "sem_wacc_sess", "sem2_max", "sem2_r_at_max", "sem2_wacc"]


@nb.njit(cache=True)
def _extra_row(c, q, r, sm, ts, S, S2, out, k0, gq):
    L = c.shape[0]
    k = k0
    for t in range(L):
        if c[t] < 0:
            break
        if t >= 1 and sm[t] == 1 and r[t] >= 0:
            qt = q[t]
            x = out[k]
            # sessions up to t
            sess_start = 0; n_sess = 1.0
            for j in range(1, t + 1):
                if ts[j] >= 0 and ts[j - 1] >= 0 and ts[j] - ts[j - 1] > 3600.0:
                    sess_start = j; n_sess += 1
            s1 = -2.0; s2 = -2.0; s3 = -2.0; r1 = -1.0; r2 = -1.0; r3 = -1.0; j1 = -1
            wd = 0.0; wdr = 0.0; wsn = 0.0; wsr = 0.0; sc = 0.0; sn = 0.0; last_q = -1.0
            b2 = -2.0; rb2 = -1.0; w2 = 0.0; w2r = 0.0
            for j in range(t):
                if r[j] < 0 or q[j] < 0:
                    continue
                s = S[gq[qt], gq[q[j]]]
                if s > s1:
                    s3 = s2; r3 = r2; s2 = s1; r2 = r1; s1 = s; r1 = r[j]; j1 = j
                elif s > s2:
                    s3 = s2; r3 = r2; s2 = s; r2 = r[j]
                elif s > s3:
                    s3 = s; r3 = r[j]
                if s > 0:
                    w = s * s * s * s
                    dec = 0.95 ** (t - j)
                    wd += w * dec; wdr += w * dec * r[j]
                    if j >= sess_start:
                        wsn += w; wsr += w * r[j]
                if j >= sess_start:
                    sn += 1; sc += r[j]
                if q[j] == qt:
                    last_q = j
                s_b = S2[gq[qt], gq[q[j]]]
                if s_b > b2:
                    b2 = s_b; rb2 = r[j]
                if s_b > 0:
                    w = s_b * s_b * s_b * s_b
                    w2 += w; w2r += w * r[j]
            has_t = ts[t] >= 0 and ts[t - 1] >= 0
            x[0] = np.log1p(max(ts[t] - ts[t - 1], 0.0)) if has_t else np.nan
            x[1] = t - sess_start; x[2] = (sc + 0.7) / (sn + 1); x[3] = n_sess
            x[4] = np.log1p(max(ts[t] - ts[int(last_q)], 0.0)) if (last_q >= 0 and has_t) else -1.0
            x[5] = np.log1p(max(ts[t] - ts[0], 0.0)) if has_t else np.nan
            x[6] = np.log1p(max(ts[t] - ts[j1], 0.0)) if (j1 >= 0 and has_t) else -1.0
            x[7] = s2; x[8] = r2; x[9] = s3; x[10] = r3
            x[11] = (wdr + 0.7 * 0.5) / (wd + 0.5); x[12] = (wsr + 0.7 * 0.5) / (wsn + 0.5)
            x[13] = b2; x[14] = rb2; x[15] = (w2r + 0.7 * 0.5) / (w2 + 0.5)
            k += 1
    return k


def parse_ts(df):
    """Timestamps in seconds (-1 = missing).
    NO_TS=1: all missing (no timing information at all; session features then span the whole row).
    TS_SHIFT=2 (strict): position t sees, as "now", only the last timestamp STRICTLY EARLIER than its own, i.e. the time
      of the previous answer batch. Needed where the recorded time is the answer/submission time (NIPS34 DateAnswered,
      KDD Cup First Transaction Time, XES3G5M, Junyi time_done, Slepemapy inserted): ts[t] - ts[t-1] contains the time
      spent on question t, and when items are submitted in batches (53% of adjacent XES3G5M gaps are 0) even ts[t-1] can
      be the submission time of the batch that contains t. Earlier positions are transformed the same way, so no feature
      ever reads a time that is not known before question t is attempted.
    TS_SHIFT=3 (headline, fully causal): the TS_SHIFT=2 value of position t-1, so features at t depend only on
      ts[0..t-1] and never on the time of the batch containing t-1; any change of ts[t], ts[t+1], ... leaves them
      unchanged (TS_SHIFT=2 still reads ts[t] to see whether t shares a batch with t-1).
    TS_SHIFT=1 (superseded): ts'[t] = ts[t-1]; not strict for batch timestamps."""
    import os
    mode, nots = os.environ.get("TS_SHIFT", "0"), os.environ.get("NO_TS") == "1"
    out = []
    for s in df["timestamps"].astype(str):
        a = np.array([float(v) for v in s.split(",")])
        a = np.where(a >= 0, a / 1000.0, -1.0)
        if nots:
            a = np.full(len(a), -1.0)
        elif mode in ("2", "3"):
            b = np.full(len(a), -1.0); prev_run = -1.0
            for t in range(len(a)):
                if a[t] < 0:
                    continue
                if t > 0 and a[t - 1] >= 0 and a[t] != a[t - 1]:
                    prev_run = a[t - 1]
                b[t] = prev_run
            if mode == "3":          # position t: the value computed for t-1, so only ts[0..t-1] are ever read
                b = np.r_[-1.0, b[:-1]]
                b[a < 0] = -1.0
            a = b
        elif mode == "1" and len(a) > 1:
            a = np.r_[a[0], a[:-1]]
        out.append(a)
    return out


def sim_from(path, nq):
    emb = json.load(open(path))
    E = np.zeros((nq, len(next(iter(emb.values())))), np.float32)
    for kq, v in emb.items():
        if int(kq) < nq:
            E[int(kq)] = v
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    return E, (E @ E.T).astype(np.float32)


def build3(rows, tss, tabs, ncon, nq, S, P, S2):
    X, y, ro, po = K7.build2(rows, tabs, ncon, nq, S, P)
    gq = (K7.GQ if K7.GQ is not None else np.arange(S.shape[0], dtype=np.int64))
    total = sum(len(r[4]) for r in rows)
    Z = np.full((total, len(EXTRA)), np.nan, np.float32)
    k = 0
    for (c, q, kc, nkc, r, sm, f), ts in zip(rows, tss):
        k = _extra_row(c, q, r, sm, ts, S, S2, Z, k, gq)
    assert k == len(X)
    return np.hstack([X, Z[:k]]), y, ro, po


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir"); ap.add_argument("dataset"); ap.add_argument("emb"); ap.add_argument("--emb2", default=None)
    ap.add_argument("--out", default="kt_results"); ap.add_argument("--tag", default="rich")
    a = ap.parse_args()
    d = Path(a.data_dir) / a.dataset
    t0 = time.time()
    tv = pd.read_csv(d / "train_valid_sequences_quelevel.csv")
    tests = {k: pd.read_csv(d / f"{k}_sequences_quelevel.csv") for k in ("test", "test_window")}
    tv_rows = K.parse(tv, "question"); tv_ts = parse_ts(tv)
    test_rows = {k: K.parse(v, "question") for k, v in tests.items()}; test_ts = {k: parse_ts(v) for k, v in tests.items()}
    allr = tv_rows + test_rows["test"] + test_rows["test_window"]
    ncon = int(max((r[2][r[2] >= 0].max() if (r[2] >= 0).any() else 0) for r in allr)) + 1
    nq = max(int(max(r[1].max() for r in allr)) + 1, 1)
    E, S = sim_from(a.emb, nq)
    Ec = E - E.mean(0)
    P = (Ec @ np.linalg.svd(Ec, full_matrices=False)[2][:8].T).astype(np.float32)
    S2 = sim_from(a.emb2, nq)[1] if a.emb2 else S
    print(f"{a.dataset}: {len(tv_rows)} rows, {nq} questions, prepared in {time.time() - t0:.0f}s", flush=True)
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
            Xp, yp, _, _ = build3([tv_rows[i] for i in ip], [tv_ts[i] for i in ip], K.te_tables(rest, ncon, nq), ncon, nq, S, P, S2)
            Xs.append(Xp); ys.append(yp)
        Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
        Xva, yva, vro, vpo = build3([tv_rows[i] for i in idx_va], [tv_ts[i] for i in idx_va], tabs, ncon, nq, S, P, S2)
        params = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": __import__("os").environ.get("XGB_DEVICE", "cuda"), "max_depth": 7,
                  "eta": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 10, "lambda": 2.0}
        dva = xgb.DMatrix(Xva, yva)
        bst = xgb.train(params, xgb.DMatrix(Xtr, ytr), 5000, evals=[(dva, "valid")], early_stopping_rounds=100, verbose_eval=False)
        it = (0, bst.best_iteration + 1)
        np.save(out / f"{tag}_valid_fold{fold}.npy", np.stack([vro, vpo, bst.predict(dva, iteration_range=it), yva]))
        line = f"fold {fold}: best round {bst.best_iteration + 1} valid AUC {bst.best_score:.4f}"
        for kind, rows in test_rows.items():
            Xte, yte, ro, po = build3(rows, test_ts[kind], tabs, ncon, nq, S, P, S2)
            p = bst.predict(xgb.DMatrix(Xte), iteration_range=it)
            res[kind].append((roc_auc_score(yte, p), accuracy_score(yte, p >= 0.5)))
            np.save(out / f"{tag}_{kind}_fold{fold}.npy", np.stack([ro, po, p, yte]))
            line += f" | {kind} AUC {res[kind][-1][0]:.4f} ACC {res[kind][-1][1]:.4f}"
        print(line + f" ({time.time() - t0:.0f}s)", flush=True)
    summ = {k: {"auc": float(np.mean([x[0] for x in v])), "acc": float(np.mean([x[1] for x in v]))} for k, v in res.items()}
    print(json.dumps(summ, indent=1))
    json.dump(summ, open(out / f"{tag}_summary.json", "w"))
    names = K.FEATS + K7.SEM + EXTRA
    imp = bst.get_score(importance_type="total_gain")
    print("top features:", ", ".join(names[int(k[1:])] for k, _ in sorted(imp.items(), key=lambda kv: -kv[1])[:20]))


if __name__ == "__main__":
    main()
