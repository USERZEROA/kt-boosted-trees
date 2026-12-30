"""Restricted workflow for authorised researchers only. No data or access rights are provided.
Use an isolated, approved workspace outside the source tree with umask 077. Keep every raw or derived file,
state, trace, console stream and identifier private. Do not include them with these scripts.

Raw-scoring capture, score identity and eligibility for S9 (Paper 5 append 3, section 12; plan 修27, 修28).

Capture (installed by s9_launch.py for the neural models and by s9_cpu_launch.py for the tree probe and Best-LR+; the
framework files are not changed): numpy.save is wrapped in the job's process. When the framework writes a TEST prediction
file (name ..._test_fold<k>.npy), the wrapper acts before the file is written, at the original scoring point, in the same
process, on the same device, with the same weights, data and code:
  neural  the framework's own evaluate("test", keep=True) is run once more with its `forward` wrapped; for every scored
          key the ledger records row, position t, the question id and first-KC id fed for the target step t, the plug-in
          side-vector index (row, t) when the model has a plug-in head, the score as stored (float32 from sigmoid) and the
          label. evaluate is seeded for IEKT (seed + 7), so the same stream and positions are reproduced. A second run
          tells whether evaluation is deterministic on this device.
  cpu     the fitted model is saved (XGBoost booster as JSON, logistic regression coefficients), with the design matrix
          of the test rows; the model predicts the matrix again and the ledger holds keys, scores and labels.
  The ledger and the model are written owner-only next to the run's state, with SHA-256 of the export bytes, the ledger,
  the model and the scoring code (framework or script), so the scores are bound to inputs, checkpoint and code.
  strict  (append 3, 6.11; plan round 13, 修31 / 修32) every fit also scores test_strict_sequences_quelevel.csv (one
          pure-prefix row per scored key, one strictly-available row per affected key; selectmask 1 only at the key)
          with the same weights in the same process: the tree probe and Best-LR+ read it as the extra kind "test_strict"
          and write ..._test_strict_fold<k>.npy themselves (captured like the test file); the pyKT frameworks read it
          through the G-arm entry's test_window slot and the launcher writes evaluate("test_window", keep=True) as
          ..._test_strict_fold<k>.npy with its own ledger; CoKT, which scores no window split, gets a temporary test
          split: the strict rows, with the peers CoKT retrieved for the same main positions (they depend only on the
          learner's history before that position and on training rows). A missing or failed strict capture fails the
          task, like the test capture.
Identity (identity()): the written export is compared key by key with the ledger. "exact": same keys in the same order
  and bit-identical scores. "order_equivalent": only when the capture runs disagreed among themselves (non-deterministic
  kernels): same keys, every |difference| <= 1e-5 and the same ranking of all scores with ties. Anything else is "fail".
  Two exported scores exchanged change the ranking, so
  they fail even though every difference is below 1e-5.
Eligibility (eligibility()): decided per cell and per claim before any contrast is computed, from the evidence only.
  Perturbation probes that should change a score (another target question, flipped earlier answers) are diagnostics:
  a tie under a legitimate change (two questions with the same first KC, a near-constant model) does not make a cell
  ineligible when its scoring trace and the forbidden-input audits pass (plan SH102).
Reading (pre_response_reading()): the S9 wording from the registered main version and the pure-prefix and strict
  versions (append 3, 9.2 item 6; plan 修31 / 修32), fixed before any S9 fit.

The module is imported by the launchers through importlib (no sys.path change in the framework's process).
"""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

TOL = 1e-5
TEST_FILE = re.compile(r"_test(_strict)?_fold(\d+)\.npy$")
STRICT = "test_strict_sequences_quelevel.csv"
STRICT_KEYS = "test_strict_keys.csv"
THETA_UNKNOWN_TRAIN = 0.001        # append 3, 9.2 item 6: largest share of training labels with an unknown time


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------- identity
def ranking(p):
    """dense ranks of the scores (ties share a rank)."""
    _, inv = np.unique(np.asarray(p, dtype=np.float64), return_inverse=True)
    return inv


def identity(export, ledger_keys, ledger_p, deterministic=True, tol=TOL):
    """export: the written (4, n) array (row, position, score, label); ledger: keys (2, n) and scores as recorded."""
    ro, po, p = np.asarray(export[0]).astype(np.int64), np.asarray(export[1]).astype(np.int64), np.asarray(export[2])
    lk = np.asarray(ledger_keys).astype(np.int64); lp = np.asarray(ledger_p)
    out = {"n_export": int(len(p)), "n_ledger": int(len(lp))}
    if len(p) != len(lp) or not (np.array_equal(ro, lk[0]) and np.array_equal(po, lk[1])):
        out["status"] = "fail"; out["why"] = "keys differ"
        return out
    d = np.abs(p.astype(np.float64) - lp.astype(np.float64))
    out["max_abs_diff"] = float(d.max()) if len(d) else 0.0
    out["keys_differing"] = int((d > 0).sum())
    if np.array_equal(p.astype(np.float32), lp.astype(np.float32)):
        out["status"] = "exact"
    elif not deterministic and out["max_abs_diff"] <= tol and np.array_equal(ranking(p), ranking(lp)):
        out["status"] = "order_equivalent"
    else:
        out["status"] = "fail"
        out["why"] = "scores differ" + ("" if deterministic else " beyond tolerance or in ranking")
    return out


# ---------------------------------------------------------------------------------------------------- eligibility
MAIN = ["probe"] + ["akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt", "dtransformer", "qdktb", "cokt", "iekt",
                    "bestlrplus"]
CLAIMS = {"main_iut": MAIN, "sh24_mtrans": ["probe", "mtrans"], "kc_symmetry": ["kc_sym"] + MAIN[1:],
          "akt_plugin": ["plug", "plugneu", "akt"]}


def cell_eligible(ev):
    """ev: evidence of one (model, fold) cell, all fields decided before any contrast:
      mapping_ok     scoring trace: keys, time steps and item / KC channels agree with list B and the data files (bool)
      ledger         identity() status of the export against the raw capture ("exact", "order_equivalent", "fail")
                     or None when no raw capture exists
      replay         status of the later replay: "exact", "within_tol", "exceeds" or None (not run / not possible)
      audits_ok      the forbidden-input audits passed: a flipped current or later answer, or a changed later question,
                     leaves the earlier prediction unchanged; another learner's data does not move it (bool or None = not
                     applicable)
      probes         optional diagnostics {name: "changed" | "tie"} of changes that should move the score (another target
                     question or first KC at t, flipped earlier answers); reported only, never a reason (plan SH102)
      strict_ledger  identity() status of the strict export (pure-prefix and strict rows) against its raw capture, or
                     None when missing; needed only for the pure-prefix and strict versions (append 3, 6.11)
      both_classes   the fold's scored test events hold both labels (bool)
    Returns (eligible, reasons, report)."""
    why, report = [], {}
    ties = sorted(k for k, v in (ev.get("probes") or {}).items() if v == "tie")
    if ties:
        report["probe_ties_not_counted"] = ties
    if not ev.get("mapping_ok"):
        why.append("key / time step / channel mapping not verified")
    led, rep = ev.get("ledger"), ev.get("replay")
    if led == "fail":
        why.append("export differs from the raw capture")
    elif led is None and rep != "exact":
        why.append("no raw capture and no exact replay")
    if ev.get("audits_ok") is False:
        why.append("an applicable audit failed")
    if ev.get("both_classes") is False:
        why.append("one label class only: AUC not estimable")
    if rep == "exceeds" and led in ("exact", "order_equivalent"):
        report["replay_exceeds_tolerance"] = {k: ev.get(k) for k in ("replay_max_abs_diff", "replay_keys_over_tol")}
    return (not why), why, report


def eligibility(cells):
    """cells: {(model, fold): evidence}. Per cell and per claim; a claim needs every listed model in all five folds.
    Main IUT ineligible -> p_IUT = 1 and no confirmation; an additional claim ineligible -> only that claim gets p = 1.
    versions_computable: every cell of the claim is eligible and has a strict export whose identity is exact or
    order_equivalent, so its pure-prefix and strict versions can be computed (append 3, 6.11)."""
    per_cell = {}
    for (m, f), ev in cells.items():
        ok, why, rep = cell_eligible(ev)
        sv = ok and ev.get("strict_ledger") in ("exact", "order_equivalent")
        per_cell[f"{m}|{f}"] = {"eligible": ok, "strict_export_ok": sv, "why": why, **({"report": rep} if rep else {})}
    claims = {}
    for c, models in CLAIMS.items():
        cl = [f"{m}|{f}" for m in models for f in range(5)]
        missing = [x for x in cl if not per_cell.get(x, {}).get("eligible")]
        no_strict = [x for x in cl if not per_cell.get(x, {}).get("strict_export_ok")]
        claims[c] = {"eligible": not missing, "ineligible_or_missing_cells": missing,
                     "versions_computable": not no_strict, "cells_without_strict_export": no_strict}
    return {"cells": per_cell, "claims": claims}


def pre_response_reading(main_confirms, prefix_confirms, strict_confirms, train_unknown_share, theta=THETA_UNKNOWN_TRAIN):
    """append 3, 9.2 item 6 (plan 修31 / 修32), fixed before any S9 fit.
      main_confirms     items 1-5 of 9.2 hold on the registered main version (bool)
      prefix_confirms   items 3-5 hold on the pure-prefix version (bool; None = not computable)
      strict_confirms   items 3-5 hold on the strict-availability version (bool; None = not computable)
      train_unknown_share  share of the G-arm training / validation positions whose label time is unknown (6.11)
    Returns (reading, reasons): "pre_response" (independent confirmation of pre-response prediction), "record_order"
    (independent confirmation for the next response in record order only) or "not_confirmed"."""
    why = []
    if not main_confirms:
        return "not_confirmed", ["main version: 9.2 items 1-5 do not all hold"]
    if prefix_confirms is not True:
        return "not_confirmed", ["pure-prefix version " + ("not computable" if prefix_confirms is None else
                                 "fails 9.2 items 3-5") + ": the main scores may use positions after the key (修32)"]
    if strict_confirms is not True:
        why.append("strict version " + ("not computable" if strict_confirms is None else "fails 9.2 items 3-5"))
    if not (train_unknown_share <= theta):
        why.append(f"training labels with an unknown time: share {train_unknown_share} > {theta}")
    return ("record_order", why) if why else ("pre_response", [])


# ---------------------------------------------------------------------------------------------------- capture
def _neural_ledger(G, split="test"):
    """re-run the framework's evaluate(split, keep=True) with `forward` wrapped; returns (array, records)."""
    import torch
    rec = []
    orig = G["forward"]

    def wrapped(d, idx, sp):
        out = orig(d, idx, sp)
        if sp == split:
            z, y, m = out[0], out[1], out[2]
            cq = torch.cat((d["qseqs"][:, 0:1], d["shft_qseqs"]), 1).long()
            cc = torch.cat((d["cseqs"][:, 0:1], d["shft_cseqs"]), 1).long()
            mm = m.detach().cpu().numpy()
            rec.append({"ro": np.repeat(idx.numpy()[:, None], mm.shape[1], 1)[mm],
                        "po": np.tile(np.arange(1, mm.shape[1] + 1), (mm.shape[0], 1))[mm],
                        "q": cq[:, 1:].cpu().numpy()[mm], "c": cc[:, 1:, 0].cpu().numpy()[mm],
                        "p": torch.sigmoid(z)[m].detach().cpu().numpy(), "y": y[m].detach().cpu().numpy()})
        return out
    G["forward"] = wrapped
    try:
        arr = G["evaluate"](split, keep=True)[3]
    finally:
        G["forward"] = orig
    return arr, rec


def _ledger_record(G, split, base, arr, det_runs=True):
    """ledger of split (two wrapped runs: records and determinism) and the identity of `arr` against it."""
    a1, r1 = _neural_ledger(G, split)
    a2, _ = _neural_ledger(G, split) if det_runs else (a1, None)
    det = bool(np.array_equal(a1, a2))
    cat = {k: np.concatenate([r[k] for r in r1]) for k in ("ro", "po", "q", "c", "p", "y")}
    side = bool(G.get("FE")) or bool(G.get("PR"))
    np.savez_compressed(f"{base}.ledger.npz", **cat, side_row=cat["ro"] if side else np.zeros(0),
                        side_pos=cat["po"] if side else np.zeros(0))
    return {"kind": "neural", "deterministic": det, "split_evaluated": split,
            "identity": identity(arr, np.stack([cat["ro"], cat["po"]]), cat["p"], deterministic=det),
            "n_keys": int(len(cat["p"])), "plug_in_side_vectors": side,
            "ledger_sha256": sha256_file(f"{base}.ledger.npz")}


def _strict_neural(G, path, ledger_dir, name, save):
    """append 3, 6.11: the strict export of a neural fit (see the module docstring)."""
    import torch
    dpath = Path(G["dpath"])
    if not (dpath / STRICT).exists():
        raise RuntimeError("strict file missing in the dataset directory")
    spath = path.with_name(TEST_FILE.sub(lambda m_: f"_test_strict_fold{m_.group(2)}.npy", path.name))
    base = Path(ledger_dir) / f"{name}__{spath.name[:-4]}"
    if G.get("PEERS") is not None and "retrieve" in G:          # CoKT: temporary test split of strict rows
        km = __import__("pandas").read_csv(dpath / STRICT_KEYS)
        ds_s = G["mk"](STRICT, {-1})
        if len(ds_s) != len(km):
            raise RuntimeError("strict file and key map differ in length")
        P0 = G["PEERS"]["test"]
        Ps = torch.zeros((len(ds_s),) + tuple(P0.shape[1:]), dtype=P0.dtype)
        for sr, mr, pos in zip(km["strict_row"], km["main_row"], km["positions"]):
            pl = [int(v) for v in str(pos).split()]
            Ps[int(sr), :len(pl)] = P0[int(mr), pl]
        keep = (G["DS"]["test"], G["PEERS"]["test"])
        G["DS"]["test"], G["PEERS"]["test"] = ds_s, Ps
        try:
            arr = G["evaluate"]("test", keep=True)[3]
            rec = _ledger_record(G, "test", base, arr)
        finally:
            G["DS"]["test"], G["PEERS"]["test"] = keep
        rec["route"] = "cokt_test_swap"
    else:
        if Path(G["files"].get("test_window", "")).name != STRICT or "test_window" not in G["DS"]:
            raise RuntimeError("the test_window slot does not name the strict file (s9_setup.sh config; IEKT --kinds "
                               "test,test_window)")
        arr = G["evaluate"]("test_window", keep=True)[3]
        rec = _ledger_record(G, "test_window", base, arr)
        rec["route"] = "test_window_slot"
    save(spath, arr)
    rec.update(file=spath.name, export_sha256=sha256_file(spath), status=rec["identity"]["status"],
               strict_file_sha256=sha256_file(dpath / STRICT),
               key_map_sha256=sha256_file(dpath / STRICT_KEYS) if (dpath / STRICT_KEYS).exists() else None)
    return rec


def install(kind, name, ledger_dir, code_files):
    """wrap numpy.save in this process. kind: 'neural' or 'cpu'. Returns the list that collects capture records.
    neural: the test file triggers the test capture and the strict export with its capture; cpu: the test file and the
    strict file (written by the script itself as kind test_strict) are captured alike."""
    import sys
    ledger_dir = Path(ledger_dir); ledger_dir.mkdir(parents=True, exist_ok=True)
    captured = []
    orig_save = np.save

    def save(file, arr, *a, **k):
        fname = str(file)
        mt = TEST_FILE.search(fname)
        if mt and not fname.endswith(".ledger.npy") and not (kind == "neural" and mt.group(1)):
            try:
                rec = _capture(kind, name, ledger_dir, code_files, Path(fname), np.asarray(arr), sys._getframe(1),
                               orig_save)
            except Exception as e:                                       # noqa: BLE001 (recorded, never silent)
                rec = {"file": Path(fname).name, "status": "capture_error", "error": f"{type(e).__name__}: {e}"}
            captured.append(rec)
        return orig_save(file, arr, *a, **k)
    np.save = save
    return captured


def _capture(kind, name, ledger_dir, code_files, path, arr, frame, save):
    stem = path.name[:-4]
    base = ledger_dir / f"{name}__{stem}"
    rec = {"file": path.name, "export_sha256": sha256_bytes(_npy_bytes(arr)),
           "code_sha256": {Path(c).name: sha256_file(c) for c in code_files}}
    if kind == "neural":
        G = frame.f_globals
        rec.update(_ledger_record(G, "test", base, arr))
        try:
            rec["strict"] = _strict_neural(G, path, ledger_dir, name, save)
        except Exception as e:                                           # noqa: BLE001
            rec["strict"] = {"status": "capture_error", "error": f"{type(e).__name__}: {e}"}
        st, sst = rec["identity"]["status"], rec["strict"]["status"]
        rec["status"] = st if sst in ("exact", "order_equivalent") else f"strict_{sst}"
        return rec
    L = frame.f_locals
    if L.get("bst") is not None and "Xte" in L:                        # kt14_pairs2 (probe, -trans, KC-restricted)
        import xgboost as xgb
        X, ro, po, p, y, it = L["Xte"], L["ro"], L["po"], L["p"], L["yte"], L["it"]
        L["bst"].save_model(f"{base}.model.json")
        p2 = L["bst"].predict(xgb.DMatrix(X), iteration_range=it)
        rec["model_sha256"] = sha256_file(f"{base}.model.json"); rec["iteration_range"] = list(map(int, it))
    elif L.get("bm") is not None and "X" in L:                         # kt25_bestlrplus (Best-LR+)
        bm, X, ro, po, p, y = L["bm"], L["X"], L["ro"], L["po"], L["p"], L["y"]
        np.savez(f"{base}.model.npz", coef=bm.coef_, intercept=bm.intercept_, classes=bm.classes_, C=bm.C)
        p2 = bm.predict_proba(X)[:, 1]
        rec["model_sha256"] = sha256_file(f"{base}.model.npz")
    else:
        raise RuntimeError("no fitted model in the scoring frame")
    import scipy.sparse as sp
    if sp.issparse(X):
        sp.save_npz(f"{base}.design.npz", sp.csr_matrix(X))
    else:
        np.savez_compressed(f"{base}.design.npz", X=np.asarray(X))
    np.savez_compressed(f"{base}.ledger.npz", ro=np.asarray(ro), po=np.asarray(po), p=np.asarray(p2), y=np.asarray(y))
    rec.update(kind="cpu", deterministic=True, design_sha256=sha256_file(f"{base}.design.npz"),
               identity=identity(arr, np.stack([np.asarray(ro), np.asarray(po)]), np.asarray(p2)),
               n_keys=int(len(p2)))
    rec["ledger_sha256"] = sha256_file(f"{base}.ledger.npz")
    rec["status"] = rec["identity"]["status"]
    return rec


def _npy_bytes(arr):
    import io
    b = io.BytesIO(); np.lib.format.write_array(b, np.asanyarray(arr)); return b.getvalue()


def write_record(captured, path):
    Path(path).write_text(json.dumps(captured, indent=1, default=str))
    return sha256_file(path)
