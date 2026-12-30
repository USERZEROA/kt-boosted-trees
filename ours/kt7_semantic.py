"""kt1 features + question-relation features, same pyKT protocol and folds as kt1_gbdt.py.

Question relations come from information shipped with the dataset, never from test labels:
  - semantic: cosine similarity of the dataset's question-content embeddings (XES3G5M metadata, 768-d);
  - curriculum: question ids are numbered in course order in XES3G5M (consecutive ids = same lesson), so the
    student's results on questions with nearby ids are informative.
For position t (history = positions < t of the same row): max similarity to a past question and the result there,
similarity-weighted accuracy (w = max(sim, 0)^4), similarity-weighted residual against training-fold question
difficulty, count / accuracy of past questions with sim >= 0.8, accuracy on past questions within +-10 ids,
the id gap to the previous question, the raw question id, and 8 PCA coordinates of the question embedding.

python -I kt7_semantic.py <pyKT data dir> <dataset> <question embedding json> [--out kt_results]
Writes kt_results/{ds}_question_sem_{valid|test|test_window}_fold{k}.npy = [row, pos, p, y].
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

SEM = ["sem_max", "sem_r_at_max", "sem_wacc", "sem_wres", "sem_n80", "sem_acc80", "near_n", "near_acc", "qid_gap", "qid",
       "sem_recent_max", "sem_recent_r"] + [f"pca{i}" for i in range(8)]


@nb.njit(cache=True)
def _sem_row(c, q, r, sm, S, q_te, P, out, k0, gq):
    L = c.shape[0]
    k = k0
    for t in range(L):
        if c[t] < 0:
            break
        if t >= 1 and sm[t] == 1 and r[t] >= 0:
            qt = q[t]
            x = out[k]
            best = -2.0; rbest = -1.0; ws = 0.0; wr = 0.0; wres = 0.0; n80 = 0.0; c80 = 0.0; nn = 0.0; nc = 0.0
            rb = -2.0; rr = -1.0
            for j in range(t):
                if r[j] < 0 or q[j] < 0:
                    continue
                s = S[gq[qt], gq[q[j]]]
                if s > best:
                    best = s; rbest = r[j]
                if t - j <= 10 and s > rb:
                    rb = s; rr = r[j]
                if s > 0:
                    w = s * s * s * s
                    ws += w; wr += w * r[j]; wres += w * (r[j] - q_te[q[j]])
                if s >= 0.8:
                    n80 += 1; c80 += r[j]
                d = q[j] - qt
                if d <= 10 and d >= -10 and d != 0:
                    nn += 1; nc += r[j]
            x[0] = best; x[1] = rbest
            x[2] = (wr + 0.7 * 0.5) / (ws + 0.5); x[3] = wres / (ws + 0.5)
            x[4] = n80; x[5] = (c80 + 0.7) / (n80 + 1); x[6] = nn; x[7] = (nc + 0.7) / (nn + 1)
            x[8] = qt - q[t - 1] if q[t - 1] >= 0 else np.nan
            x[9] = qt; x[10] = rb; x[11] = rr
            for i in range(8):
                x[12 + i] = P[gq[qt], i]
            k += 1
    return k


# question -> row of the similarity matrix; None = identity. Lets datasets with very many questions use a small
# matrix over KC sets (generic mode) without changing any value of the features.
GQ = None


def sem_build(rows, S, q_te, P):
    gq = GQ if GQ is not None else np.arange(S.shape[0], dtype=np.int64)
    total = sum(len(r[4]) for r in rows)
    Z = np.full((total, len(SEM)), np.nan, np.float32)
    k = 0
    for c, q, kc, nkc, r, sm, f in rows:
        k = _sem_row(c, q, r, sm, S, q_te, P, Z, k, gq)
    return Z[:k]


IDORDER = ["near_n", "near_acc", "qid_gap", "qid"]   # use the numeric order of question ids


def build2(rows, tabs, ncon, nq, S, P):
    X, y, ro, po = K.build(rows, tabs, ncon, nq)
    Z = sem_build(rows, S, tabs[1], P)
    assert len(Z) == len(X)
    import os
    if os.environ.get("NO_IDORDER") == "1":
        # pyKT numbers questions by first appearance over ALL learners (test learners included) and, on KDD Cup data,
        # adjacent ids are steps of one problem: features that read the numeric id order are blanked (constant, missing),
        # so the model sees ids only as identities, like the embedding-based baselines
        Z = Z.copy()
        Z[:, [SEM.index(n) for n in IDORDER]] = np.nan
    return np.hstack([X, Z]), y, ro, po


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir"); ap.add_argument("dataset"); ap.add_argument("emb"); ap.add_argument("--out", default="kt_results")
    a = ap.parse_args()
    d = Path(a.data_dir) / a.dataset
    t0 = time.time()
    tv_rows = K.parse(pd.read_csv(d / "train_valid_sequences_quelevel.csv"), "question")
    test_rows = {k: K.parse(pd.read_csv(d / f"{k}_sequences_quelevel.csv"), "question") for k in ("test", "test_window")}
    allr = tv_rows + test_rows["test"] + test_rows["test_window"]
    ncon = int(max((r[2][r[2] >= 0].max() if (r[2] >= 0).any() else 0) for r in allr)) + 1
    nq = max(int(max(r[1].max() for r in allr)) + 1, 1)
    emb = json.load(open(a.emb))
    E = np.zeros((nq, len(emb["0"])), np.float32)
    for kq, v in emb.items():
        if int(kq) < nq:
            E[int(kq)] = v
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    S = (E @ E.T).astype(np.float32)
    Ec = E - E.mean(0)
    _, _, Vt = np.linalg.svd(Ec, full_matrices=False)
    P = (Ec @ Vt[:8].T).astype(np.float32)
    print(f"{a.dataset}: {len(tv_rows)} rows, {nq} questions, similarity matrix {S.shape}, prepared in {time.time() - t0:.0f}s", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.dataset}_question_sem"
    res = {k: [] for k in test_rows}
    for fold in range(5):
        tr = [r for r in tv_rows if r[6] != fold]; va = [r for r in tv_rows if r[6] == fold]
        tabs = K.te_tables(tr, ncon, nq)
        Xs, ys = [], []
        for inner in range(5):
            if inner == fold:
                continue
            part = [r for r in tr if r[6] == inner]
            Xp, yp, _, _ = build2(part, K.te_tables([r for r in tr if r[6] != inner], ncon, nq), ncon, nq, S, P)
            Xs.append(Xp); ys.append(yp)
        Xtr, ytr = np.concatenate(Xs), np.concatenate(ys)
        Xva, yva, vro, vpo = build2(va, tabs, ncon, nq, S, P)
        params = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": __import__("os").environ.get("XGB_DEVICE", "cuda"), "max_depth": 7,
                  "eta": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 10, "lambda": 2.0}
        dva = xgb.DMatrix(Xva, yva)
        bst = xgb.train(params, xgb.DMatrix(Xtr, ytr), 4000, evals=[(dva, "valid")], early_stopping_rounds=100, verbose_eval=False)
        it = (0, bst.best_iteration + 1)
        np.save(out / f"{tag}_valid_fold{fold}.npy", np.stack([vro, vpo, bst.predict(dva, iteration_range=it), yva]))
        line = f"fold {fold}: best round {bst.best_iteration + 1} valid AUC {bst.best_score:.4f}"
        for kind, rows in test_rows.items():
            Xte, yte, ro, po = build2(rows, tabs, ncon, nq, S, P)
            p = bst.predict(xgb.DMatrix(Xte), iteration_range=it)
            res[kind].append((roc_auc_score(yte, p), accuracy_score(yte, p >= 0.5)))
            np.save(out / f"{tag}_{kind}_fold{fold}.npy", np.stack([ro, po, p, yte]))
            line += f" | {kind} AUC {res[kind][-1][0]:.4f} ACC {res[kind][-1][1]:.4f}"
        print(line + f" ({time.time() - t0:.0f}s)", flush=True)
    summ = {k: {"auc": float(np.mean([x[0] for x in v])), "acc": float(np.mean([x[1] for x in v]))} for k, v in res.items()}
    print(json.dumps(summ, indent=1))
    json.dump(summ, open(out / f"{tag}_summary.json", "w"))
    names = K.FEATS + SEM
    imp = bst.get_score(importance_type="total_gain")
    print("top features:", ", ".join(names[int(k[1:])] for k, _ in sorted(imp.items(), key=lambda kv: -kv[1])[:15]))


if __name__ == "__main__":
    main()
