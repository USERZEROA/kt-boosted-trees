"""Use a separate private kit. Inputs are fold-specific training rows and the unmodified backbone predictions.

Paper 5 append 4, section 2.6 (SH68): KC response-suffix table, an item-level adaptation of Response Tabling, alone and
mixed half-half with the frozen bare AKT and simpleKT. CPU only, no neural fit; this script computes no AUC and no label
statistic.

Per fold k (G arm, q = 0.7):
  table  only the training learners of fold k: rows of pykt-toolkit/data/<ds>_gt70/train_valid_sequences_quelevel.csv with
         fold != k (in the G arm all before T). Every real attempt (question >= 0, response >= 0, a KC) is counted under
         the first KC c of its question and, for L = 0..4, the suffix of length L of the same learner's earlier
         responses on KC c in the same 200-step row (the common history window of the neural backbones). L = 0 is the
         KC's overall rate; a length is skipped when the row holds fewer than L earlier responses on c. "On KC c" means
         attempts whose question has first KC c.
  query  test position t: KC c = first KC of q_t; suffixes of the learner's earlier responses on c in the same row before
         t (their feedback is visible). A (c, suffix) has support when it occurs at least once in the table (threshold 1,
         append 4 section 6). p_table = equal-weight mean of the table's correct rates over the supported lengths; no
         support at any length (or no KC) -> the fold's training mean correct rate.
  mix    p_mix = 0.5 p_backbone + 0.5 p_table (weights fixed, append 4 section 6) for the frozen bare backbones of the
         Shared G arm, seed 0: <kit>/ours_results/gt/plugin_pred/<ds>_gt70_<bb>_none_test_fold<k>.npy (the files
         p5_compare reads for akt / simplekt).
Outputs (--out, default <kit>/ours_results/p5/rt) score exactly the keys and labels of the backbone files (checked: the
backbones agree with each other; every key is a scored position of the test file, t >= 1, selectmask 1; the labels are
the test file's responses):
  <ds>_gt70_rt_table_test_fold<k>.npy, <ds>_gt70_rt_mix_<bb>_test_fold<k>.npy      [row, position, p, y]
  <ds>_gt70_rt_flags_test_fold<k>.npy  [row, position, unseen_q_known_kc, n_supported_lengths, fallback]
      unseen_q_known_kc = 1 when q_t never occurs in the fold's training rows but its first KC does (append 4, 2.6 item 3)
  <ds>_gt70_rt_meta.json   inputs (size, mtime, SHA-256), per fold: rows, table cells, events, flag counts
python -I rt_table.py <kit> <ds> [--folds 0:1:2:3:4] [--out DIR] [--backbones akt,simplekt] [--q 70]
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

L = 200; MAXL = 4; NCODE = 32                    # suffix code = (1 << len) | last len responses (most recent = bit 0)


def parse(df):
    """[rows, 200] arrays: question, first KC, response, selectmask (-1 = padding / none)."""
    n = len(df)
    Q = np.full((n, L), -1, np.int64); C = np.full((n, L), -1, np.int64); R = np.full((n, L), -1, np.int64); S = np.full((n, L), -1, np.int64)
    cols = zip(df["questions"].astype(str), df["concepts"].astype(str), df["responses"].astype(str), df["selectmasks"].astype(str))
    for i, (qs, cs, rs, sm) in enumerate(cols):
        q = np.array(qs.split(","), np.int64); m = len(q)
        assert m <= L, (i, m)
        Q[i, :m] = q; C[i, :m] = [int(x.split("_")[0]) for x in cs.split(",")]
        R[i, :m] = np.array(rs.split(","), np.int64); S[i, :m] = np.array(sm.split(","), np.int64)
    return Q, C, R, S


@nb.njit(cache=True)
def build_table(Q, C, R, ncon):
    cnt = np.zeros(ncon * NCODE); cor = np.zeros(ncon * NCODE)
    hb = np.zeros(ncon, np.int64); hn = np.zeros(ncon, np.int64); touched = np.empty(L, np.int64)
    for i in range(Q.shape[0]):
        nt = 0
        for t in range(Q.shape[1]):
            q = Q[i, t]; c = C[i, t]; r = R[i, t]
            if q < 0 or r < 0 or c < 0:
                continue
            h = hn[c]; bits = hb[c]
            for ln in range(min(h, MAXL) + 1):
                key = c * NCODE + ((1 << ln) | (bits & ((1 << ln) - 1)))
                cnt[key] += 1.0; cor[key] += r
            if h == 0:
                touched[nt] = c; nt += 1
            hb[c] = ((bits << 1) | r) & 15; hn[c] = h + 1
        for j in range(nt):
            hb[touched[j]] = 0; hn[touched[j]] = 0
    return cnt, cor


@nb.njit(cache=True)
def query(Q, C, R, cnt, cor, gmean, ncon, P, NS):
    hb = np.zeros(ncon, np.int64); hn = np.zeros(ncon, np.int64); touched = np.empty(L, np.int64)
    for i in range(Q.shape[0]):
        nt = 0
        for t in range(Q.shape[1]):
            q = Q[i, t]; c = C[i, t]; r = R[i, t]
            if q < 0:
                continue
            acc = 0.0; ns = 0
            if c >= 0:
                h = hn[c]; bits = hb[c]
                for ln in range(min(h, MAXL) + 1):
                    key = c * NCODE + ((1 << ln) | (bits & ((1 << ln) - 1)))
                    if cnt[key] >= 1.0:
                        acc += cor[key] / cnt[key]; ns += 1
            P[i, t] = acc / ns if ns > 0 else gmean
            NS[i, t] = ns
            if r >= 0 and c >= 0:                      # the response at t becomes history for later positions
                if hn[c] == 0:
                    touched[nt] = c; nt += 1
                hb[c] = ((hb[c] << 1) | r) & 15; hn[c] += 1
        for j in range(nt):
            hb[touched[j]] = 0; hn[touched[j]] = 0


def meta(p):
    st = p.stat()
    return {"file": str(p), "size": st.st_size, "mtime": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kit"); ap.add_argument("ds"); ap.add_argument("--folds", default="0:1:2:3:4"); ap.add_argument("--out", default="")
    ap.add_argument("--backbones", default="akt,simplekt"); ap.add_argument("--q", default="70")
    a = ap.parse_args()
    K = Path(a.kit); d = K / "pykt-toolkit" / "data" / f"{a.ds}_gt{a.q}"; tag = f"{a.ds}_gt{a.q}"
    out = Path(a.out) if a.out else K / "ours_results" / "p5" / "rt"; out.mkdir(parents=True, exist_ok=True)
    bbs = [b for b in a.backbones.split(",") if b]
    tv = pd.read_csv(d / "train_valid_sequences_quelevel.csv"); te = pd.read_csv(d / "test_sequences_quelevel.csv")
    inputs = [meta(d / "train_valid_sequences_quelevel.csv"), meta(d / "test_sequences_quelevel.csv")]
    Qv, Cv, Rv, _ = parse(tv); Qt, Ct, Rt, St = parse(te); fold = tv["fold"].to_numpy()
    ncon = int(max(Cv.max(), Ct.max())) + 1; nq = int(max(Qv.max(), Qt.max())) + 1
    info = {"script": "p5/rt_table.py", "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "dataset": tag,
            "settings": {"max_suffix": MAXL, "support_min": 1, "mix": [0.5, 0.5], "kc": "first KC of the question"},
            "folds": {}, "inputs": inputs}
    for k in [int(x) for x in a.folds.replace(",", ":").split(":")]:
        tr = fold != k
        cnt, cor = build_table(Qv[tr], Cv[tr], Rv[tr], ncon)
        real = (Qv[tr] >= 0) & (Rv[tr] >= 0)
        gmean = float(Rv[tr][real].mean())           # fallback value only; not written anywhere
        qseen = np.zeros(nq, bool); qseen[Qv[tr][real]] = True
        P = np.full(Qt.shape, np.nan); NS = np.zeros(Qt.shape, np.int64)
        query(Qt, Ct, Rt, cnt, cor, gmean, ncon, P, NS)
        bb = {}
        for b in bbs:
            f = K / "ours_results" / "gt" / "plugin_pred" / f"{tag}_{b}_none_test_fold{k}.npy"
            bb[b] = np.load(f); inputs.append(meta(f))
        A0 = bb[bbs[0]]
        for b in bbs[1:]:
            B = bb[b]
            if B.shape != A0.shape or not ((B[0] == A0[0]).all() and (B[1] == A0[1]).all() and (B[3] == A0[3]).all()):
                raise SystemExit(f"{tag} fold {k}: {b} scores other keys or labels than {bbs[0]}")
        ro, po = A0[0].astype(np.int64), A0[1].astype(np.int64)
        if not ((po >= 1).all() and (St[ro, po] == 1).all() and (Qt[ro, po] >= 0).all() and (Rt[ro, po] == A0[3]).all()):
            raise SystemExit(f"{tag} fold {k}: backbone keys are not scored test positions or labels differ from the test file")
        pt = P[ro, po]; ns = NS[ro, po]; cq, qq = Ct[ro, po], Qt[ro, po]
        assert np.isfinite(pt).all()
        known = (cq >= 0) & (cnt[np.maximum(cq, 0) * NCODE + 1] >= 1)
        unseen_known = known & ~qseen[qq]
        np.save(out / f"{tag}_rt_table_test_fold{k}.npy", np.stack([A0[0], A0[1], pt, A0[3]]))
        for b in bbs:
            np.save(out / f"{tag}_rt_mix_{b}_test_fold{k}.npy", np.stack([A0[0], A0[1], 0.5 * bb[b][2] + 0.5 * pt, A0[3]]))
        np.save(out / f"{tag}_rt_flags_test_fold{k}.npy", np.stack([A0[0], A0[1], unseen_known.astype(float), ns.astype(float), (ns == 0).astype(float)]))
        info["folds"][k] = {"train_rows": int(tr.sum()), "table_cells": int((cnt > 0).sum()), "events": int(len(ro)),
                            "events_unseen_q_known_kc": int(unseen_known.sum()), "events_fallback": int((ns == 0).sum())}
        print(f"{tag} fold {k}: {info['folds'][k]}", flush=True)
    json.dump(info, open(out / f"{tag}_rt_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
