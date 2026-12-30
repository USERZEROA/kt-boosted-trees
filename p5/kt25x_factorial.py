"""Paper 5, S2 (registration section 7.2): 2x2 {logistic regression, boosted trees} x {Best-LR+ features, Best-LR+
features + the probe's 16 population-transition columns}, one arm and fold per run.

Cells (all on the scored positions of kt25_bestlrplus.py: t >= 1, selectmask 1, rows cut at the first padding):
  lr_blr      Best-LR+ exactly as kt25_bestlrplus.py: the authors' 4 decay settings at C = 1, then C in {0.1, 10} on the
              best setting, chosen by validation AUC. --lr_grid full: all 4 settings x C in {1, 0.1, 10} (12 fits).
  lr_blrpop   the same procedure on [Best-LR+ design | standardized population columns | missing flags]; standardization
              with training means / SDs, missing -> 0 plus a flag per column with missing training values, clipped to
              +-10 (as the LEARNER=lr path of kt14_pairs2.py).
  xgb_blr     XGBoost with the probe's booster (depth 8, eta 0.03, subsample 0.8, colsample 0.7, min_child_weight 20,
              lambda 2, seed 1, up to 8000 rounds, early stopping 150 on the validation fold) on a dense form of the
              Best-LR+ features of the decay setting chosen by lr_blr: question id, first KC and the last-10-responses
              pattern as categorical columns; item and total attempt / correct log-counts in the 5 windows, smoothed user
              accuracy, KC attempt / correct log-counts in the 5 windows, R-PFA F and R and PPE (means over the question's
              KCs) and the number of KCs as numeric columns.
  xgb_blrpop  the same plus the 16 population columns (missing values left to XGBoost).
Population columns: PAIRS of kt14_pairs2.py (pt1, pn1, ..., pt7, pn7, pt1_d, pt3_d) from kt14's keys / tables / lookup
with the KC-set similarity of kt12b_generic.py; for validation and test rows the tables and difficulties come from all
training rows of the fold; for training rows from the other inner folds (out-of-fold), as in kt14_pairs2.build5.
No test AUC is printed or written: the log shows validation AUCs and choices; predictions are saved as
<out>/<dataset>_question_p5x_<cell>[_full]_<kind>_fold<k>.npy in the (row, position, p, y) layout, choices in
<out>/<dataset>_question_p5x[_full]_choices_fold<k>.json.
python -I kt25x_factorial.py <pyKT data dir> <dataset> [--folds 0 1 2 3 4] [--kinds test] [--out DIR]
       [--cells lr_blr,lr_blrpop,xgb_blr,xgb_blrpop] [--lr_grid kt25|full] [--dump DIR (tests only)]
Environment as for kt25_bestlrplus.py (TS_SHIFT=3); XGB_DEVICE (default cpu).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ours")); sys.path.insert(0, str(HERE))
import kt1_gbdt as K  # noqa: E402
import kt25_bestlrplus as B25  # noqa: E402
import kt14_pairs2 as K14  # noqa: E402

t0 = time.time()
CELLS = ["lr_blr", "lr_blrpop", "xgb_blr", "xgb_blrpop"]


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


def elig(rows):
    """(row, position) of kt14_pairs2.keys() in its order: stop at the first position without a concept, keep t >= 1 with
    selectmask 1 and a response."""
    ro, po = [], []
    for i, (c, q, kc, nkc, r, sm, f) in enumerate(rows):
        for t in range(len(c)):
            if c[t] < 0:
                break
            if t >= 1 and sm[t] == 1 and r[t] >= 0:
                ro.append(i); po.append(t)
    return np.array(ro, np.int64), np.array(po, np.int64)


def elig25(rows):
    """(row, position) of kt25_bestlrplus.design in its order: stop at the first missing response, keep t >= 1 with
    selectmask 1."""
    ro, po = [], []
    for i, (c, q, kc, nkc, r, sm, f) in enumerate(rows):
        for t in range(len(r)):
            if r[t] < 0:
                break
            if t >= 1 and sm[t] == 1:
                ro.append(i); po.append(t)
    return np.array(ro, np.int64), np.array(po, np.int64)


def pop_cols(rows, src, S, nq, ncon):
    """the 16 population columns of kt14 for `rows`, tables and difficulties from `src` (as kt14_pairs2.build5)."""
    Kk, yk, qt = K14.keys(rows, S, nq)
    tabs_kt = K.te_tables(src, ncon, nq)
    Ks, ys, _ = K14.keys(src, S, nq)
    F = K14.lookup(K14.tables(Ks, ys), Kk, tabs_kt[1][qt])
    ro, po = elig(rows)
    assert len(ro) == len(F), ("population keys and positions differ", len(ro), len(F))
    return ro, po, F


def align(ro_d, po_d, ro_p, po_p, F):
    """population rows in the order of the Best-LR+ design (same (row, position) keys required)."""
    ix = {(int(a), int(b)): j for j, (a, b) in enumerate(zip(ro_p, po_p))}
    try:
        sel = np.array([ix[(int(a), int(b))] for a, b in zip(ro_d, po_d)], np.int64)
    except KeyError as e:
        raise SystemExit(f"a Best-LR+ position has no population row: {e}")
    if len(sel) != len(ro_p):
        raise SystemExit(f"population rows without a Best-LR+ position: {len(ro_p) - len(sel)}")
    return F[sel]


def lr_prep(Ptr):
    mu = np.nan_to_num(np.nanmean(Ptr, 0)); sd = np.nanstd(Ptr, 0) + 1e-6; sd = np.where(np.isnan(sd), 1.0, sd)
    miss = np.flatnonzero(np.isnan(Ptr).any(0))

    def f(Z):
        return np.hstack([np.nan_to_num((Z - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).clip(-10, 10), np.isnan(Z[:, miss]).astype(np.float64)])
    return f


def dense_blr(X, rows, ro, po, nq, nc):
    """dense form of a Best-LR+ design for trees (see the module docstring)."""
    o = B25.layout(nq, nc); n = X.shape[0]; X = X.tocsr()
    ng = X[:, o["ng"]:o["ng"] + B25.NGC]
    assert (np.diff(ng.indptr) == 1).all(), "every position has exactly one n-gram column"
    code = ng.indices[ng.indptr[:-1]].astype(np.float64)
    q = np.maximum(np.array([rows[i][1][t] for i, t in zip(ro, po)], np.float64), 0)     # as kt25 (np.maximum(q, 0))
    k1 = np.array([rows[i][2][t, 0] for i, t in zip(ro, po)], np.float64); k1[k1 < 0] = np.nan
    nk = np.array([rows[i][3][t] for i, t in zip(ro, po)], np.float64)
    shared = X[:, o["ita"]:o["avg"] + 1].toarray()                    # item and total windows (20) + smoothed accuracy (1)
    rr = np.arange(5 * nc); M5 = sp.csr_matrix((np.ones(5 * nc), (rr, rr % 5)), shape=(5 * nc, 5))
    with np.errstate(invalid="ignore", divide="ignore"):
        kca = np.asarray((X[:, o["kca"]:o["kca"] + 5 * nc] @ M5).todense()) / nk[:, None]
        kcw = np.asarray((X[:, o["kcw"]:o["kcw"] + 5 * nc] @ M5).todense()) / nk[:, None]
        per = [np.asarray(X[:, o[b]:o[b] + nc].sum(1)).ravel() / nk for b in ("rf", "rr", "pp")]
    D = np.column_stack([q, k1, code, shared, kca, kcw] + per + [nk])
    D[np.isinf(D)] = np.nan
    return D


def fit_xgb(Dtr, ytr, Dva, yva, ncat):
    import xgboost as xgb
    ft = ["c"] * ncat + ["q"] * (Dtr.shape[1] - ncat)
    mk = lambda Z, y=None: xgb.DMatrix(Z, y, feature_types=ft, enable_categorical=True)
    params = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": os.environ.get("XGB_DEVICE", "cpu"),
              "max_depth": 8, "eta": 0.03, "subsample": 0.8, "colsample_bytree": 0.7, "min_child_weight": 20, "lambda": 2.0, "seed": 1}
    dva = mk(Dva, yva)
    bst = xgb.train(params, mk(Dtr, ytr), 8000, evals=[(dva, "valid")], early_stopping_rounds=150, verbose_eval=False)
    it = (0, bst.best_iteration + 1)
    return (lambda Z: bst.predict(mk(Z), iteration_range=it)), float(bst.best_score), bst.best_iteration + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir"); ap.add_argument("dataset")
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4]); ap.add_argument("--kinds", default="test")
    ap.add_argument("--out", required=True); ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--lr_grid", default="kt25", choices=["kt25", "full"]); ap.add_argument("--dump", default="")
    a = ap.parse_args()
    cells = a.cells.split(","); assert all(c in CELLS for c in cells), cells
    d = Path(a.data_dir) / a.dataset; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    kinds = a.kinds.replace(":", ",").split(",")
    tv_rows, tv_ts = B25.read(d, "train_valid_sequences_quelevel.csv")
    te = {k_: B25.read(d, f"{k_}_sequences_quelevel.csv") for k_ in kinds}
    allr = tv_rows + [r for v in te.values() for r in v[0]]
    nc = int(max((r[2][r[2] >= 0].max() if (r[2] >= 0).any() else 0) for r in allr)) + 1
    nq = max(int(max(r[1].max() for r in allr)) + 1, 1)
    _argv = sys.argv; sys.argv = [_argv[0], str(d.parent), d.name]
    import kt12b_generic as G  # noqa: E402  (KC-set similarity of the probe; reads the question -> KC table)
    sys.argv = _argv
    G.set_gq(nq); S = G.sim_from("kc_q", nq)[1]
    gs = "_full" if a.lr_grid == "full" else ""
    tag = f"{a.dataset}_question_p5x"
    log(f"{a.dataset}: {nq} questions, {nc} KCs, cells {cells}, lr grid {a.lr_grid}, kinds {kinds}")
    settings = list(B25.SETTINGS.items())
    for fold in a.folds:
        tr = [r for r in tv_rows if r[6] != fold]; tr_ts = [t for r, t in zip(tv_rows, tv_ts) if r[6] != fold]
        va = [r for r in tv_rows if r[6] == fold]; va_ts = [t for r, t in zip(tv_rows, tv_ts) if r[6] == fold]
        rbar = float(np.mean(np.concatenate([r[4][r[4] >= 0] for r in tr])))
        pos = {"train": elig25(tr), "valid": elig25(va), **{k_: elig25(v[0]) for k_, v in te.items()}}
        Z = {}; P = {}
        if any(c.endswith("pop") for c in cells):          # population columns in Best-LR+ position order
            parts = {}
            for inner in sorted(set(r[6] for r in tr)):     # training rows: tables of the other inner folds
                idx = [j for j, r in enumerate(tr) if r[6] == inner]
                ro_i, po_i, F_i = pop_cols([tr[j] for j in idx], [r for r in tr if r[6] != inner], S, nq, nc)
                for j_, (a_, b_) in enumerate(zip(ro_i, po_i)):
                    parts[(idx[a_], int(b_))] = F_i[j_]
            P["train"] = align(*pos["train"], np.array([k_[0] for k_ in parts], np.int64), np.array([k_[1] for k_ in parts], np.int64),
                               np.stack(list(parts.values())))
            P["valid"] = align(*pos["valid"], *pop_cols(va, tr, S, nq, nc))
            for k_, v in te.items():
                P[k_] = align(*pos[k_], *pop_cols(v[0], tr, S, nq, nc))
            f_ = lr_prep(P["train"]); Z = {k_: f_(v) for k_, v in P.items()}
            if a.dump:
                Path(a.dump).mkdir(parents=True, exist_ok=True)
                for k_, v in P.items():
                    np.save(Path(a.dump) / f"pop_{k_}_fold{fold}.npy", v); np.save(Path(a.dump) / f"keys_{k_}_fold{fold}.npy", np.stack(pos[k_]))

        def design(rows_, ts_, st, which):
            X, y, ro, po = B25.design(rows_, ts_, nq, nc, rbar, st)
            assert (ro == pos[which][0]).all() and (po == pos[which][1]).all(), f"{which}: design positions differ from elig25"
            return X, y

        def choose(add_pop):
            """kt25's procedure (or the full grid) on the Best-LR+ design, optionally with the population columns."""
            best = None; fits = []
            grid = [(n_, 1.0) for n_, _ in settings] if a.lr_grid == "kt25" else [(n_, C) for n_, _ in settings for C in (1.0, 0.1, 10.0)]
            cur = (None, None)
            for name, C in grid:
                if cur[0] != name:
                    Xtr, ytr = design(tr, tr_ts, B25.SETTINGS[name], "train"); Xva, yva = design(va, va_ts, B25.SETTINGS[name], "valid")
                    if add_pop:
                        Xtr = sp.hstack([Xtr, sp.csr_matrix(Z["train"])]).tocsr(); Xva = sp.hstack([Xva, sp.csr_matrix(Z["valid"])]).tocsr()
                    cur = (name, (Xtr, ytr, Xva, yva))
                Xtr, ytr, Xva, yva = cur[1]
                m = LogisticRegression(C=C, max_iter=2000, solver="lbfgs").fit(Xtr, ytr)
                auc = roc_auc_score(yva, m.decision_function(Xva)); fits.append([name, C, float(auc)])
                if best is None or auc > best[0]:
                    best = (auc, name, C, m, Xtr, ytr, Xva, yva)
            if a.lr_grid == "kt25":                        # then C in {0.1, 10} on the best setting, as kt25
                _, name, _, _, Xtr, ytr, Xva, yva = best
                for C in (0.1, 10.0):
                    m = LogisticRegression(C=C, max_iter=2000, solver="lbfgs").fit(Xtr, ytr)
                    auc = roc_auc_score(yva, m.decision_function(Xva)); fits.append([name, C, float(auc)])
                    if auc > best[0]:
                        best = (auc, name, C, m, Xtr, ytr, Xva, yva)
            return best, fits

        choices = {"fold": fold, "lr_grid": a.lr_grid, "r_bar": rbar}
        chosen = None
        run = [c for c in CELLS if c in cells or (c == "lr_blr" and any(x.startswith("xgb") for x in cells))]
        for cell in run:
            if cell.startswith("lr"):
                (auc, name, C, m, Xtr, ytr, Xva, yva), fits = choose(cell == "lr_blrpop")
                if cell == "lr_blr":
                    chosen = name
                choices[cell] = {"setting": name, "C": C, "valid_auc": float(auc), "fits": fits}
                log(f"fold {fold}: {cell} setting {name} C {C} valid AUC {auc:.4f} ({len(fits)} fits)")
                if cell not in cells:
                    continue
                np.save(out / f"{tag}_{cell}{gs}_valid_fold{fold}.npy", np.stack([*pos["valid"], m.predict_proba(Xva)[:, 1], yva]))
                for k_, (rows_, ts_) in te.items():
                    X, y = design(rows_, ts_, B25.SETTINGS[name], k_)
                    if cell == "lr_blrpop":
                        X = sp.hstack([X, sp.csr_matrix(Z[k_])]).tocsr()
                    np.save(out / f"{tag}_{cell}{gs}_{k_}_fold{fold}.npy", np.stack([*pos[k_], m.predict_proba(X)[:, 1], y]))
                del Xtr, Xva
            else:
                st = B25.SETTINGS[chosen]
                Xtr, ytr = design(tr, tr_ts, st, "train"); Xva, yva = design(va, va_ts, st, "valid")
                D = {"train": dense_blr(Xtr, tr, *pos["train"], nq, nc), "valid": dense_blr(Xva, va, *pos["valid"], nq, nc)}
                Y = {"train": ytr, "valid": yva}
                for k_, (rows_, ts_) in te.items():
                    X, y = design(rows_, ts_, st, k_); D[k_] = dense_blr(X, rows_, *pos[k_], nq, nc); Y[k_] = y
                del Xtr, Xva
                if cell == "xgb_blrpop":
                    D = {k_: np.hstack([v, P[k_]]) for k_, v in D.items()}
                if a.dump:
                    Path(a.dump).mkdir(parents=True, exist_ok=True); np.save(Path(a.dump) / f"dense_{cell}_valid_fold{fold}.npy", D["valid"])
                pred, vauc, rounds = fit_xgb(D["train"], Y["train"], D["valid"], Y["valid"], 3)
                choices[cell] = {"setting": chosen, "valid_auc": vauc, "rounds": rounds, "columns": int(D["train"].shape[1])}
                log(f"fold {fold}: {cell} (setting {chosen}) best round {rounds} valid AUC {vauc:.4f}, {D['train'].shape[1]} columns")
                for k_ in ["valid"] + list(te):
                    np.save(out / f"{tag}_{cell}{gs}_{k_}_fold{fold}.npy", np.stack([*pos[k_], pred(D[k_]), Y[k_]]))
        json.dump(choices, open(out / f"{tag}{gs}_choices_fold{fold}.json", "w"), indent=1)
        log(f"fold {fold}: predictions saved")

if __name__ == "__main__":
    main()
