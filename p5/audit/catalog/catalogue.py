"""Post hoc catalogue sensitivity for the eight development benchmarks.

Call fit_pair(ours, data, dataset, fold, destination, save) once in each
fresh worker. The source modules and split must be supplied independently.
The save callback receives the local predictions and run metadata per arm.
Run this file with --self-test for a synthetic check without source files.
"""
import os
import runpy
import sys
from pathlib import Path

BENCHMARKS = ("assist2017", "algebra2005", "assist2009", "nips_task34",
              "ednet", "assist2012", "bridge2algebra2006", "xes3g5m")
SWITCHES = dict(QM_TRAIN_ONLY="1", P5_KC_FIRST="0", P5_KC_UNKNOWN="0",
                TS_SHIFT="3", NO_IDORDER="1", NO_TS="0", KT_KINDS="test",
                QTE_KC_BACKOFF="0", XGB_DEVICE="cpu")
PARAMS = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist",
              device="cpu", max_depth=8, eta=0.03, subsample=0.8,
              colsample_bytree=0.7, min_child_weight=20,
              seed=1, nthread=1, **{"lambda": 2.0})
TRANS = {"trans_te", "pt1_d", "pt3_d"} | {
    f"{prefix}{i}" for prefix in ("pt", "pn") for i in range(1, 8)}


def keep(names, arm):
    assert arm in ("C", "D")
    target = {s for s in names if s.startswith(("pt", "pn")) or s == "trans_te"}
    assert target == TRANS and sum(s in TRANS for s in names) == 17
    return [arm == "C" or s not in TRANS for s in names]


def check_catalogue(np, ctx, tv, nq, ncon, projection, sim, co):
    # Independently recover the map from the training-period file, without
    # opening a test catalogue or taking any correctness values as input.
    mapping = {}
    for qs, cs in zip(tv["questions"], tv["concepts"], strict=True):
        for q, c in zip(str(qs).split(","), str(cs).split(","), strict=True):
            if q != "-1" and c != "-1" and int(q) not in mapping:
                mapping[int(q)] = tuple(sorted(set(map(int, c.split("_")))))
    assert ctx["qk"] == mapping
    empty = ctx["sets"][()]
    assert not sim[empty].any() and not sim[:, empty].any()
    assert ctx["Gn"][empty].sum() == 0 and projection.shape == (len(sim), 8)
    observed = np.zeros(nq, bool)
    observed[list(mapping)] = True
    assert np.array_equal(ctx["K7"].GQ == empty, ~observed)
    active = set().union(*map(set, mapping.values()))
    assert all(not co[i].any() for i in range(ncon) if i not in active)
    return dict(items=len(mapping), sets=len(sim), active_kc=len(active),
                empty_nonzero=int(np.count_nonzero(projection[empty])))


def fit_pair(ours, data, dataset, fold, destination, save):
    """Retain the original item codes and parsed row fields in both arms."""
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    assert dataset in BENCHMARKS and fold in range(5)
    for flag in ("DROP", "KEEP_ONLY", "INSAMPLE", "ASOF_BLOCKS", "ASOF_MODE",
                 "ASOF_SEED", "LEARNER", "TCUT", "P5_NEUTRAL7", "P5_CONST",
                 "P5_MERGE_R", "FREEZE_BEFORE"):
        os.environ.pop(flag, None)
    os.environ.update(SWITCHES)
    ds = dataset + "_gt70"
    p = Path(ours) / "kt12b_generic.py"
    old = sys.argv
    try:
        sys.argv = [str(p), str(data), ds]
        # Only the original map construction and function definitions run.
        ct = runpy.run_path(str(p), run_name="catalogue_only")
    finally:
        sys.argv = old
    tvname = "train_valid_sequences_quelevel.csv"
    assert tuple(ct["_qm_files"]) == (tvname,)
    k14, k8 = ct["K14"], ct["K8"]
    k, k7, k9 = k14.K, k14.K7, k14.K9
    assert not k.QTE_KC_BACKOFF and k.MAXC == 8
    names = k.FEATS + k7.SEM + k8.EXTRA + k9.EXTRA2 + k14.PAIRS
    assert len(names) == 113 and sum(keep(names, "D")) == 96
    # Freeze the actual set vectors, pairwise similarities, centring and
    # SVD before reading any test sequence, including its item identifiers.
    E, S = k8.sim_from("kc_q", ct["nq_seen"])
    ec = E - E.mean(0)
    basis = np.linalg.svd(ec, full_matrices=False)[2][:8].T
    proj = (ec @ basis).astype(np.float32)
    base_co = k8.sim_from("kc_c", ct["ncon"])[1]
    assert np.allclose(proj[ct["sets"][()]], -E.mean(0) @ basis, atol=1e-6)
    tv = pd.read_csv(Path(data) / ds / tvname)
    tr_rows, tr_ts = k.parse(tv, "question"), k8.parse_ts(tv)
    test = pd.read_csv(Path(data) / ds / "test_sequences_quelevel.csv")
    te_rows, te_ts = k.parse(test, "question"), k8.parse_ts(test)
    # As in the original code, allocate buffers and collision-free key
    # strides for the raw identifier range. No test row adds a catalogue entry.
    allrows = tr_rows + te_rows
    nq = max(1, 1 + max(int(r[1].max()) for r in allrows))
    ncon = 1 + max(0, max(int(r[2].max()) for r in allrows))
    ct["set_gq"](nq)
    co = np.zeros((ncon, ncon), dtype=np.float32)
    n = min(len(base_co), ncon)
    co[:n, :n] = base_co[:n, :n]
    meta = check_catalogue(np, ct, tv, nq, ncon, proj, S, co)
    meta["nq"], meta["ncon"] = nq, ncon
    meta["columns"] = names
    meta["params"] = PARAMS
    meta["switches"] = SWITCHES

    def tables(rows):
        keys, labels, _ = k14.keys(rows, S, nq)
        return k.te_tables(rows, ncon, nq), k14.tables(keys, labels)

    def design(rows, times, tab):
        base, transitions = tab
        a, y, rid, pos = k9.build4(rows, times, base, ncon, nq, S, proj, S, co)
        keys, y2, qt = k14.keys(rows, S, nq)
        assert np.array_equal(y2, y)
        x = np.hstack([a, k14.lookup(transitions, keys, base[1][qt])])
        assert x.shape == (len(y), len(names))
        return x, y, rid, pos

    def rows_at(i):
        return [tr_rows[j] for j in i], [tr_ts[j] for j in i]

    train = [r for r in tr_rows if r[6] != fold]
    groups = [[j for j, r in enumerate(tr_rows) if r[6] == i] for i in range(5)]
    assert all(groups) and sum(map(len, groups)) == len(tr_rows)
    chunks = []
    for inner in range(5):
        if inner != fold:
            rest = [r for r in train if r[6] != inner]
            chunks.append(design(*rows_at(groups[inner]), tables(rest))[:2])
    xtr, ytr = (np.concatenate(v) for v in zip(*chunks))
    del chunks
    outer = tables(train)
    xva, yva, _, _ = design(*rows_at(groups[fold]), outer)
    xt, yt, row, pos = design(te_rows, te_ts, outer)
    del outer, train, rest, tr_rows, te_rows, tv, test, allrows
    assert len(xtr) and len(xt) and len(xva)
    meta["rows"] = [len(xtr), len(xva), len(xt)]
    for arm in ("C", "D"):
        mask = np.array(keep(names, arm))
        va = xgb.DMatrix(xva[:, mask], yva, nthread=1)
        tr = xgb.DMatrix(xtr[:, mask], ytr, nthread=1)
        bst = xgb.train(PARAMS, tr, 8000, evals=[(va, "valid")],
                        early_stopping_rounds=150, verbose_eval=False)
        last = bst.best_iteration + 1
        pred = bst.predict(xgb.DMatrix(xt[:, mask], nthread=1), iteration_range=(0, last))
        assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
        save(destination, arm, np.stack([row, pos, pred, yt]),
             dict(meta, rounds=last, retained=[s for s, ok in zip(names, mask) if ok]))
        del bst, va, tr, pred


def self_test():
    assert len(TRANS) == 17 and len(BENCHMARKS) == 8
    names = ["q_te", "kc_n", *sorted(TRANS), "pca0"]
    assert all(keep(names, "C"))
    assert [s for s, use in zip(names, keep(names, "D")) if use] == ["q_te", "kc_n", "pca0"]
    assert [SWITCHES[k] for k in ("QM_TRAIN_ONLY", "P5_KC_FIRST", "P5_KC_UNKNOWN")] == ["1", "0", "0"]
    assert PARAMS["device"] == "cpu" and PARAMS["seed"] == 1
    print("PASS catalogue switches and paired feature masks")


if __name__ == "__main__":
    if sys.argv[1:] != ["--self-test"]:
        raise SystemExit("Use --self-test, or import fit_pair in a fresh process.")
    self_test()
