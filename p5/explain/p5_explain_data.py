#!/usr/bin/env python3
"""Post hoc, public eight-benchmark panel only. Write the aggregate file outside the source tree.

Paper 5, exploratory post hoc explanation (written 2026-12-15, after the registered results were read).

Data properties of the eight main benchmarks under the G arm (q = 0.7), computed from the pyKT question-level files only:
item, knowledge-component (KC) and occurrence counts, the scored set (test interactions at or after T, position >= 1,
selection mask 1), the effective number of scored learners, the window after T, and how often the adjacent item pair
(q_{t-1}, q_t) of a scored event occurs in the training rows of the fold (rows with fold != k). No response value is
used for any statistic except that the file is parsed; no model output, prediction or AUC is read.

Usage: python -I p5/explain/p5_explain_data.py <private kit root> <out.json>
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

K = Path(sys.argv[1]); OUT = Path(sys.argv[2])
DS = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m"]
BANDS = [(0, 0), (1, 9), (10, None)]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def parse(df, col):
    return [np.array(s.split(","), dtype=np.int64) if col != "concepts" else s.split(",") for s in df[col].astype(str)]


def band_share(counts):
    out = {}
    for lo, hi in BANDS:
        m = (counts >= lo) if hi is None else ((counts >= lo) & (counts <= hi))
        out[f"{lo}" if lo == hi else (f"{lo}+" if hi is None else f"{lo}-{hi}")] = float(m.mean()) if counts.size else None
    return out


res = {"script": "p5/explain/p5_explain_data.py", "script_sha256": sha(__file__), "status": "exploratory, post hoc",
       "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "benchmarks": {}}
for ds in DS:
    d = K / "pykt-toolkit" / "data" / f"{ds}_gt70"
    gi = json.load(open(d / "gt_info.json")); T = gi["T"]; tcol = gi["time_column"]
    tv = pd.read_csv(d / "train_valid_sequences_quelevel.csv"); te = pd.read_csv(d / "test_sequences_quelevel.csv")
    files = {f: sha(d / f) for f in ("gt_info.json", "train_valid_sequences_quelevel.csv", "test_sequences_quelevel.csv")}
    # ---- training rows (G arm: already cut at T)
    tq, tc, tm = parse(tv, "questions"), parse(tv, "concepts"), parse(tv, "selectmasks")
    tfold = tv["fold"].to_numpy()
    kc_of = {}
    n_train_pos, n_train_multi = 0, 0
    for q, c, m in zip(tq, tc, tm):
        ok = q >= 0
        for qi, ci in zip(q[ok], np.array(c, dtype=object)[ok]):
            if qi not in kc_of:
                kc_of[int(qi)] = ci
        n_train_pos += int(ok.sum()); n_train_multi += sum("_" in ci for ci in np.array(c, dtype=object)[ok])
    # ---- test rows: scored set
    eq, ec, et, em = parse(te, "questions"), parse(te, "concepts"), parse(te, tcol), parse(te, "selectmasks")
    euid = te["uid"].to_numpy()
    sc_q, sc_prev, sc_multi, sc_uid, sc_t = [], [], [], [], []
    for r, (q, c, t, m) in enumerate(zip(eq, ec, et, em)):
        for qi, ci in zip(q[q >= 0], np.array(c, dtype=object)[q >= 0]):
            kc_of.setdefault(int(qi), ci)
        pos = np.arange(len(q))
        s = (pos >= 1) & (m == 1) & (q >= 0) & (t >= T)
        idx = np.flatnonzero(s)
        sc_q.append(q[idx]); sc_prev.append(q[idx - 1]); sc_t.append(t[idx]); sc_uid.append(np.full(idx.size, euid[r]))
        sc_multi.append(np.array(["_" in c[i] for i in idx], dtype=bool))
    sc_q, sc_prev, sc_t, sc_uid, sc_multi = map(np.concatenate, (sc_q, sc_prev, sc_t, sc_uid, sc_multi))
    _, per_learner = np.unique(sc_uid, return_counts=True)
    n_eff = float(per_learner.sum() ** 2 / (per_learner.astype(float) ** 2).sum())
    nkc_item = np.array([len(str(v).split("_")) for v in kc_of.values()])
    kcs = set(x for v in kc_of.values() for x in str(v).split("_"))
    # ---- per fold: item occurrences and adjacent-pair occurrences in the training rows (fold != k)
    nq = max(kc_of) + 2
    fold_stats = []
    for k in range(5):
        rows = [i for i in range(len(tq)) if tfold[i] != k]
        items = np.concatenate([tq[i][tq[i] >= 0] for i in rows])
        pairs = []
        for i in rows:
            q = tq[i][tq[i] >= 0]
            if q.size > 1:
                pairs.append(q[:-1] * nq + q[1:])
        pairs = np.concatenate(pairs)
        iu, ic = np.unique(items, return_counts=True)
        pu, pc = np.unique(pairs, return_counts=True)
        def lookup(keys, u, c):
            j = np.searchsorted(u, keys); j = np.clip(j, 0, len(u) - 1)
            return np.where(u[j] == keys, c[j], 0)
        item_cnt = lookup(sc_q, iu, ic)
        pair_cnt = lookup(sc_prev * nq + sc_q, pu, pc)
        fold_stats.append({"train_positions": int(items.size), "items_in_train": int(iu.size),
                           "mean_train_responses_per_item": float(items.size / iu.size),
                           "scored_item_occurrences": band_share(item_cnt),
                           "scored_pair_occurrences": band_share(pair_cnt),
                           "scored_pair_occurrences_median": float(np.median(pair_cnt)),
                           "scored_item_occurrences_median": float(np.median(item_cnt))})
    def avg(key, sub=None):
        vals = [f[key] if sub is None else f[key][sub] for f in fold_stats]
        return float(np.mean(vals))
    clock = tcol != "asof_time"
    res["benchmarks"][ds] = {
        "files_sha256": files, "time_column": tcol, "T": T,
        "scored_events": int(sc_q.size), "scored_learners": int(per_learner.size), "n_eff_learners": n_eff,
        "test_learners": int(len(np.unique(euid))),
        "window_after_T_days": float((sc_t.max() - T) / 86400000.0) if clock else None,
        "median_days_after_T": float(np.median(sc_t - T) / 86400000.0) if clock else None,
        "items": len(kc_of), "kcs": len(kcs), "mean_kcs_per_item": float(nkc_item.mean()),
        "share_items_multi_kc": float((nkc_item > 1).mean()),
        "share_train_positions_multi_kc": n_train_multi / n_train_pos,
        "share_scored_events_multi_kc": float(sc_multi.mean()),
        "share_scored_repeat_same_item": float((sc_q == sc_prev).mean()),
        "g_train_valid_positions": n_train_pos, "g_train_valid_positions_per_item": n_train_pos / len(kc_of),
        "fold_mean": {"mean_train_responses_per_item": avg("mean_train_responses_per_item"),
                      "scored_item_occurrences": {b: avg("scored_item_occurrences", b) for b in fold_stats[0]["scored_item_occurrences"]},
                      "scored_pair_occurrences": {b: avg("scored_pair_occurrences", b) for b in fold_stats[0]["scored_pair_occurrences"]},
                      "scored_pair_occurrences_median": avg("scored_pair_occurrences_median")},
        "folds": fold_stats}
    print(ds, res["benchmarks"][ds]["scored_events"], flush=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print("written", OUT, sha(OUT))
