"""Public copy with identifiers removed. Run offline checks with python -I -B p5/test_p5_compare.py from the source root.
Real analyses need authorised external inputs in a separate kit. Keep all generated files private.
The tuned panel implements the historical fallback. The strict retuning analysis is separate in p5_ext.py.

Paper 5 registered analysis (registration p5/prereg/prereg_paper5_features_20261211.md, sections 4, 5 and 7).

Every statistic compares models on the same post-T test events of one benchmark (q = 0.7 unless --q is given):
- events: test-learner interactions with time >= T (T from pykt-toolkit/data/<ds>_gt<q>/gt_info.json, times from the test
  file in ours_data/<ds> (assist2009: ours_data/assist2009_asof, column asof_time)), keys = (test-file row, position);
- every prediction file must score exactly the same keys with the same labels as the test file and as every other file of
  the same benchmark and fold (else the run stops: the ASSERT_KEYS rule);
- AUC x 100; per model and fold the AUC of its replicate(s); point estimate = mean over the 5 folds (and seeds);
- two-level paired bootstrap, B = 2000: test learners (multinomial counts over all test learners of the test file,
  event weight = count of its learner, weighted AUC) and folds (5 drawn with replacement), the same learner
  weights and the same folds for every model of the benchmark; seeds, where a model has several, are drawn within the
  drawn fold (S4). Random streams: numpy SeedSequence([2026, 5]).spawn(11)[i] for benchmark i of ORDER (learner weights,
  then fold draws), SeedSequence([2026, 5, i, crc32(model)]) for the seed draws of one model;
- one-sided p = (1 + #{D* <= 0}) / (B + 1); two-sided p = min(1, 2 min(one-sided p for each direction));
- "beats every opponent" (intersection-union): p_b = max over the complete opponents of the one-sided p of probe - opponent;
- Holm over the benchmarks of one family, alpha = 0.05; a benchmark with a missing opponent cell is "incomplete": it is
  never counted as a win and its lead enters the median as 0.

python -I p5_compare.py <kit> --analysis {main,tuned,s1,s2,s4,s5,s6,s7,s8,s9,decide} --out <dir> [options]
  main    section 4: probe vs the 11 opponents (seed 0), all cells and unread cells only; deep-only version for (B)
  tuned   section 5 A3 / S3: the same with the tuned probe and the tuned two strongest opponents (--main, --selection)
  s1      plug-in gains under S and G, their difference, plug-in minus probe (G), seeds 0-2 under G
  s2      2x2 {logistic, tree} x {Best-LR+ features, + population transition features} (p5/kt25x_factorial.py outputs)
  s4      main recomputed with seeds 0-2 for the probe and the two strongest opponents (--main)
  s5      feature-group ablation: full probe minus each variant; each variant's lead over the opponents
  s6      main at q = 60 and 80 with the models that have those cut-offs (run with --q 60 and --q 80)
  s7      main on the standard split (S) on the same post-T events
  s8      Junyi 2015 and Slepemapy (G; Holm over the two)
  s9      DBE-KT22 (G; one benchmark, alpha = 0.05, no Holm), only if its data exist
  decide  section 5: categories from the main, tuned and s5 outputs (--main, --tuned, --s5)
FREEZE_BEFORE="YYYY-mm-dd HH:MM" (local time): prediction files written later are treated as missing. Every input file is
listed with size, modification time and SHA-256 in <out>/p5_inputs_<analysis>.json. No result is printed for files that
are not part of the requested analysis.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import zlib
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ours")); sys.path.insert(0, str(HERE))
from kt26_significance import wauc  # noqa: E402

ORDER = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m",
         "junyi2015", "slepemapy", "dbe_kt22"]
DS8 = ORDER[:8]
SEQ9 = ["akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt", "dtransformer", "qdktb", "cokt"]
OPP = SEQ9 + ["bestlrplus", "iekt"]
DEEP = SEQ9 + ["iekt"]
UNREAD_ALL = {"dkt", "sakt", "dtransformer", "qdktb", "cokt", "iekt"}
UNREAD_BLR = {"assist2012", "bridge2algebra2006", "xes3g5m"}
ABL = ["mest", "mcnt", "mtrans", "mdif", "mpoptab"]
ALPHA = 0.05
FREEZE = (datetime.datetime.strptime(os.environ["FREEZE_BEFORE"], "%Y-%m-%d %H:%M").timestamp()
          if os.environ.get("FREEZE_BEFORE") else None)


@nb.njit(parallel=True, cache=True)
def auc_b(order, s, y, lidx, W):
    out = np.empty(W.shape[0])
    for b in nb.prange(W.shape[0]):
        out[b] = wauc(order, s, y, W[b][lidx].astype(np.float64))
    return out


def holm(p):
    """Holm-adjusted p values for a dict name -> p (None entries are skipped)."""
    items = sorted(((v, k) for k, v in p.items() if v is not None), key=lambda x: (x[0], x[1]))
    m = len(items); out = {k: None for k in p}; run = 0.0
    for i, (v, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v)); out[k] = run
    return out


def ci(v):
    v = np.asarray(v, float); ok = ~np.isnan(v)
    return [float(np.percentile(v[ok], 2.5)), float(np.percentile(v[ok], 97.5))] if ok.any() else [None, None]


def pvals(d, B):
    """one-sided p for D > 0, one-sided p for D < 0, two-sided p (NaN draws are dropped and counted)."""
    d = np.asarray(d, float); ok = ~np.isnan(d); n = int(ok.sum()); d = d[ok]
    if n == 0:
        return None, None, None, B
    p_pos = (1 + int((d <= 0).sum())) / (n + 1); p_neg = (1 + int((d >= 0).sum())) / (n + 1)
    return p_pos, p_neg, min(1.0, 2 * min(p_pos, p_neg)), B - n


class Bench:
    """Post-T events, learner weights and fold draws of one benchmark; loads and checks prediction files."""

    def __init__(self, kit, ds, q, B, manifest):
        self.kit, self.ds, self.q, self.B, self.manifest = Path(kit), ds, q, B, manifest
        self.R = self.kit / "ours_results"
        info = self.kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json"
        self.T = float(json.load(open(info))["T"])
        src = self.kit / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds)
        te = pd.read_csv(src / "test_sequences_quelevel.csv")
        col = "asof_time" if "asof_time" in te.columns else "timestamps"
        self.Tt = [np.array([float(v) for v in s.split(",")]) for s in te[col].astype(str)]
        self.Yt = [np.array([int(v) for v in s.split(",")]) for s in te["responses"].astype(str)]
        uid = te["uid"].to_numpy(); ul = np.unique(uid); uix = {u: i for i, u in enumerate(ul)}
        self.lrow = np.array([uix[u] for u in uid], np.int64)
        i = ORDER.index(ds)
        rng = np.random.default_rng(np.random.SeedSequence([2026, 5]).spawn(len(ORDER))[i])
        self.W = rng.multinomial(len(ul), np.full(len(ul), 1.0 / len(ul)), size=B).astype(np.int32)
        self.F = rng.integers(0, 5, size=(B, 5))
        self.idx = i; self.cache = {}; self.ref = {}

    def load(self, path, fold):
        path = Path(path)
        if path in self.cache:
            return self.cache[path]
        A = np.load(path); ro, po = A[0].astype(np.int64), A[1].astype(np.int64)
        t = np.array([self.Tt[r][p_] for r, p_ in zip(ro, po)]); mk = t >= self.T
        ro, po, p, y = ro[mk], po[mk], A[2][mk].astype(np.float64), A[3][mk].astype(np.float64)
        k = ro * 1000 + po; o = np.argsort(k, kind="mergesort"); ro, po, p, y, k = ro[o], po[o], p[o], y[o], k[o]
        yy = np.array([self.Yt[r][p_] for r, p_ in zip(ro, po)], np.float64)
        if not (yy == y).all():
            raise SystemExit(f"{self.ds} fold {fold}: {path.name}: labels differ from the test file")
        r0 = self.ref.setdefault(fold, (k, y, path.name))
        if len(k) != len(r0[0]) or not (k == r0[0]).all() or not (y == r0[1]).all():
            raise SystemExit(f"{self.ds} fold {fold}: {path.name} scores other events or labels than {r0[2]}")
        li = self.lrow[ro]; o2 = np.argsort(p, kind="mergesort")
        st = path.stat()
        self.manifest.append({"file": str(path), "size": st.st_size, "mtime": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(),
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        x = {"pt": 100 * wauc(o2, p, y, np.ones(len(y))), "bv": 100 * auc_b(o2, p, y, li, self.W), "n": len(y)}
        self.cache[path] = x
        return x

    # ---------------------------------------------------------------- file names (registration sections 3 and 7)
    def files(self, spec, fold):
        """spec = (name, arm, variant); returns the existing replicate files of one fold (missing -> [])."""
        name, arm, var = spec
        suf = "" if arm == "std" else f"_gt{self.q}"
        d, R = self.ds + suf, self.R
        if name == "probe":
            if arm == "std":
                c = [R / "strict" / f"{self.ds}_question_s_full_test_fold{fold}.npy"]
            elif var in (None, "s0"):
                c = [R / "gt" / f"{d}_question_s_full_test_fold{fold}.npy"]
            elif var == "seeds":
                c = [R / "gt" / f"{d}_question_s_full_test_fold{fold}.npy"] + \
                    [R / "p5" / "probe" / f"{d}_question_p5_s{s}_test_fold{fold}.npy" for s in (1, 2)]
            elif var.startswith("abl:"):
                c = [R / "p5" / "ablation" / f"{d}_question_p5_{var[4:]}_test_fold{fold}.npy"]
            elif var.startswith("tune:"):
                dd, cc = var[5:].split("/")
                c = [R / "p5" / "probe_tune" / f"{d}_question_p5tune_d{dd}_c{cc}_test_fold{fold}.npy"]
            else:
                raise ValueError(var)
        elif name == "bestlrplus":
            if var in (None, "s0", "seeds"):
                c = [R / "gt_bestlr" / f"{d}_question_bestlrplus_test_fold{fold}.npy"]
            elif var == "tune:full":
                c = [R / "p5" / "factorial" / f"{d}_question_p5x_lr_blr_full_test_fold{fold}.npy"]
            else:
                raise ValueError(var)
        elif name.startswith("x:"):                        # 2x2 cells of p5/kt25x_factorial.py
            c = [R / "p5" / "factorial" / f"{d}_question_p5x_{name[2:]}_test_fold{fold}.npy"]
        elif name == "iekt":
            if var in (None, "s0"):
                c = [R / "p5" / "iekt" / "plugin_pred" / f"{d}_iekt_none_p5_test_fold{fold}.npy"]
            elif var == "seeds":
                c = [R / "p5" / "iekt" / "plugin_pred" / f"{d}_iekt_none_p5_test_fold{fold}.npy"] + \
                    [R / "p5" / "iekt_seeds" / "plugin_pred" / f"{d}_iekt_none_p5_s{s}_test_fold{fold}.npy" for s in (1, 2)]
            else:
                raise ValueError(var)
        elif name.startswith("plug:"):                     # population plug-in (kt17_plugin --prior pop_mlp)
            m = name[5:]
            if var in (None, "s0"):
                c = [R / "p5" / "plugin" / "plugin_pred" / f"{d}_{m}_pop_mlp_p5_test_fold{fold}.npy"]
            elif var == "seeds":
                c = [R / "p5" / "plugin" / "plugin_pred" / f"{d}_{m}_pop_mlp_p5_test_fold{fold}.npy"] + \
                    [R / "p5" / "plugin_seeds" / "plugin_pred" / f"{d}_{m}_pop_mlp_p5_s{s}_test_fold{fold}.npy" for s in (1, 2)]
            else:
                raise ValueError(var)
        elif name in SEQ9:
            if var in (None, "s0"):
                c = [R / "gt" / "plugin_pred" / f"{d}_{name}_none_test_fold{fold}.npy"]
            elif var == "seeds":
                c = [R / "gt" / "plugin_pred" / f"{d}_{name}_none{s}_test_fold{fold}.npy" for s in ("", "_s1", "_s2")]
            elif var.startswith("tune:"):
                lr, do = var[5:].split("/")
                c = [R / "p5" / "tune" / "plugin_pred" / f"{d}_{name}_none_p5tune_lr{lr}_do{do}_test_fold{fold}.npy"]
            else:
                raise ValueError(var)
        else:
            raise ValueError(name)
        ok = [p for p in c if p.exists() and (FREEZE is None or p.stat().st_mtime < FREEZE)]
        if var == "seeds" and len(ok) != len(c):            # seeds: a fold counts only with all three seeds
            return []
        return ok

    def model(self, spec):
        """per fold: list of replicate dicts; complete = all 5 folds present."""
        folds = {f: [self.load(p, f) for p in self.files(spec, f)] for f in range(5)}
        folds = {f: v for f, v in folds.items() if v}
        return {"folds": folds, "complete": len(folds) == 5,
                "pt": float(np.mean([np.mean([r["pt"] for r in v]) for v in folds.values()])) if folds else None}

    def boot(self, mdl, key, folds_used, seed_pick=None):
        """[B] two-level bootstrap AUC of one model on the given folds; seeds drawn within the drawn fold."""
        fl = sorted(folds_used)
        if fl == [0, 1, 2, 3, 4]:
            Fp = self.F
        else:
            rr = np.random.default_rng([2026, 5, self.idx, len(fl)] + fl)
            Fp = rr.integers(0, len(fl), size=(self.B, len(fl)))
        reps = [mdl["folds"][f] for f in fl]
        nrep = max(len(r) for r in reps)
        if seed_pick is None:
            if nrep > 1:
                rs = np.random.default_rng([2026, 5, self.idx, zlib.crc32(key.encode())])
                seed_pick = rs.integers(0, 1 << 30, size=Fp.shape)
            else:
                seed_pick = np.zeros(Fp.shape, np.int64)
        out = np.zeros(self.B)
        for j in range(Fp.shape[1]):
            for fi in range(len(fl)):
                sel = Fp[:, j] == fi
                if not sel.any():
                    continue
                R_ = reps[fi]; sp_ = seed_pick[sel, j] % len(R_)
                bv = np.stack([r["bv"] for r in R_])
                out[sel] += bv[sp_, np.flatnonzero(sel)]
        return out / Fp.shape[1]

    def contrast(self, a, b, key_a, key_b, share_seed=False):
        """D = a - b on the folds both have; point, CI, p values."""
        fl = sorted(set(a["folds"]) & set(b["folds"]))
        if not fl:
            return None
        pick = None
        if share_seed:
            rs = np.random.default_rng([2026, 5, self.idx, zlib.crc32((key_a + "|" + key_b).encode())])
            pick = rs.integers(0, 1 << 30, size=(self.B, len(fl)))
        da = self.boot(a, key_a, fl, pick); db = self.boot(b, key_b, fl, pick)
        pa = np.mean([np.mean([r["pt"] for r in a["folds"][f]]) for f in fl])
        pb = np.mean([np.mean([r["pt"] for r in b["folds"][f]]) for f in fl])
        p_pos, p_neg, p_two, nnan = pvals(da - db, self.B)
        return {"D": float(pa - pb), "ci": ci(da - db), "p_pos": p_pos, "p_neg": p_neg, "p_two": p_two, "nan_draws": nnan,
                "folds": fl, "n_events": int(np.mean([r["n"] for v in a["folds"].values() for r in v]))}


# ---------------------------------------------------------------- section 4: probe against a set of opponents
def iut(bench, probe_spec, opp_specs, label):
    """probe vs each opponent; c* = complete opponent with the highest point AUC; p_b = max p over complete opponents."""
    pr = bench.model(probe_spec)
    res = {"probe": {"spec": list(probe_spec), "auc": pr["pt"], "complete": pr["complete"]}, "opponents": {}}
    complete = pr["complete"]; ps = []
    for name, spec in opp_specs.items():
        m = bench.model(spec)
        c = bench.contrast(pr, m, f"{label}:probe", f"{label}:{name}") if m["folds"] and pr["folds"] else None
        res["opponents"][name] = {"spec": list(spec), "auc": m["pt"], "complete": m["complete"], "contrast": c}
        if not m["complete"]:
            complete = False
        elif c is not None:
            ps.append(c["p_pos"])
    full = {k: v for k, v in res["opponents"].items() if v["complete"] and v["auc"] is not None}
    star = max(full, key=lambda k: full[k]["auc"]) if full else None
    res["strongest"] = star
    res["second"] = sorted(full, key=lambda k: -full[k]["auc"])[1] if len(full) > 1 else None
    res["complete"] = complete and star is not None
    res["lead"] = res["opponents"][star]["contrast"]["D"] if star and res["opponents"][star]["contrast"] else None
    res["lead_ci"] = res["opponents"][star]["contrast"]["ci"] if star and res["opponents"][star]["contrast"] else None
    res["p_iut"] = max(ps) if ps and pr["complete"] else None
    # scope clause (registration 5.3): is the probe significantly BEHIND the strongest complete opponent?
    res["p_behind"] = res["opponents"][star]["contrast"]["p_neg"] if star and res["opponents"][star]["contrast"] else None
    return res


def family(results, alpha=ALPHA):
    """Holm over the benchmarks; wins, median lead (incomplete -> 0)."""
    adj = holm({b: r["p_iut"] for b, r in results.items()})
    wins = []
    for b, r in results.items():
        r["p_holm"] = adj[b]
        r["win"] = bool(r["complete"] and adj[b] is not None and adj[b] <= alpha)
        if r["win"]:
            wins.append(b)
    leads = [(r["lead"] if r["complete"] and r["lead"] is not None else 0.0) for r in results.values()]
    adj_b = holm({b: r["p_behind"] for b, r in results.items()})
    behind = [b for b, r in results.items() if adj_b[b] is not None and adj_b[b] <= alpha]
    for b, r in results.items():
        r["p_behind_holm"] = adj_b[b]
    return {"wins": wins, "n_wins": len(wins), "median_lead": float(np.median(leads)) if leads else None,
            "incomplete": [b for b, r in results.items() if not r["complete"]], "behind": behind}


def opp_specs(ds, names, arm="gt", var="s0"):
    return {n: (n, arm, var) for n in names}


def main_like(benches, probe_var, opp_var, names_of, arm="gt"):
    out = {}
    for ds, bench in benches.items():
        out[ds] = iut(bench, ("probe", arm, probe_var), {n: (n, arm, opp_var.get(n, "s0") if isinstance(opp_var, dict) else opp_var)
                                                          for n in names_of(ds)}, f"{arm}:{probe_var}")
    return out


def summarize(results):
    fam = family(results)
    return {"benchmarks": results, "family": fam}


# ---------------------------------------------------------------- analyses
def an_main(benches):
    allc = main_like(benches, "s0", "s0", lambda ds: OPP)
    unread = main_like(benches, "s0", "s0", lambda ds: sorted(UNREAD_ALL) + (["bestlrplus"] if ds in UNREAD_BLR else []))
    deep = main_like(benches, "s0", "s0", lambda ds: DEEP)
    deep_unread = main_like(benches, "s0", "s0", lambda ds: sorted(UNREAD_ALL))
    return {"all_cells": summarize(allc), "unread_cells": summarize(unread), "deep_only": summarize(deep),
            "deep_only_unread": summarize(deep_unread)}


def tuned_vars(ds, top2, sel):
    """variants of the tuned analysis: tuned probe; tuned versions of the two strongest opponents (others default)."""
    key = f"{ds}_gt70"
    d, c = sel[f"{key}|probe"]["setting"]
    pv = f"tune:{d}/{c}"; ov = {}; notes = {}
    for m in top2:
        if m in ("akt", "simplekt") and f"{key}|{m}" in sel:
            lr, do = sel[f"{key}|{m}"]["setting"]; ov[m] = f"tune:{lr}/{do}"
        elif m == "bestlrplus":                             # append 1: the 12-fit grid of kt25x_factorial.py --lr_grid full
            ov[m] = "tune:full"
        else:
            notes[m] = "no tuned version registered; default used"
    return pv, ov, notes


def an_tuned(benches, main_json, sel):
    out = {}
    for label, names in (("all_cells", OPP), ("deep_only", DEEP)):
        res = {}
        for ds, bench in benches.items():
            base = main_json[label]["benchmarks"][ds]
            top2 = [m for m in (base["strongest"], base["second"]) if m]
            pv, ov, notes = tuned_vars(ds, top2, sel)
            r = iut(bench, ("probe", "gt", pv), {n: (n, "gt", ov.get(n, "s0")) for n in names}, f"tuned:{label}")
            r["tuned"] = {"probe": pv, "opponents": ov, "notes": notes, "top2_default": top2}
            res[ds] = r
        out[label] = summarize(res)
    return out


def contrast_family(benches, pairs, direction="two"):
    """pairs: ds -> (spec_a, spec_b, share_seed); Holm over the benchmarks on the two-sided (or one-sided) p."""
    res = {}
    for ds, bench in benches.items():
        a_spec, b_spec, share = pairs(ds)
        a, b = bench.model(a_spec), bench.model(b_spec)
        c = bench.contrast(a, b, ":".join(map(str, a_spec)), ":".join(map(str, b_spec)), share) if a["folds"] and b["folds"] else None
        res[ds] = {"a": list(a_spec), "b": list(b_spec), "a_auc": a["pt"], "b_auc": b["pt"], "complete": a["complete"] and b["complete"],
                   "contrast": c}
    key = {"two": "p_two", "pos": "p_pos"}[direction]
    adj = holm({ds: (r["contrast"][key] if r["contrast"] and r["complete"] else None) for ds, r in res.items()})
    for ds, r in res.items():
        r["p_holm"] = adj[ds]; r["holm_direction"] = direction
        r["significant"] = bool(r["complete"] and adj[ds] is not None and adj[ds] <= ALPHA)
    return {"benchmarks": res, "n_significant": sum(r["significant"] for r in res.values())}


def an_s1(benches):
    out = {}
    for m in ("akt", "simplekt"):
        out[f"gain_G_{m}"] = contrast_family(benches, lambda ds: ((f"plug:{m}", "gt", "s0"), (m, "gt", "s0"), False))
        out[f"gain_S_{m}"] = contrast_family(benches, lambda ds: ((f"plug:{m}", "std", "s0"), (m, "std", "s0"), False))
        out[f"plug_minus_probe_G_{m}"] = contrast_family(benches, lambda ds: ((f"plug:{m}", "gt", "s0"), ("probe", "gt", "s0"), False),
                                                         direction="pos")
        out[f"gain_G_seeds_{m}"] = contrast_family(benches, lambda ds: ((f"plug:{m}", "gt", "seeds"), (m, "gt", "seeds"), True))
        dd = {}
        for ds, bench in benches.items():                  # (plug - none) under G minus the same under S, one draw for all four
            ms = {k: bench.model(s) for k, s in (("pg", (f"plug:{m}", "gt", "s0")), ("ng", (m, "gt", "s0")),
                                                  ("ps", (f"plug:{m}", "std", "s0")), ("ns", (m, "std", "s0")))}
            fl = sorted(set.intersection(*[set(v["folds"]) for v in ms.values()])) if all(v["folds"] for v in ms.values()) else []
            if not fl:
                dd[ds] = {"complete": False, "contrast": None}; continue
            bvs = {k: bench.boot(v, f"s1d:{k}", fl) for k, v in ms.items()}
            pts = {k: np.mean([np.mean([r["pt"] for r in v["folds"][f]]) for f in fl]) for k, v in ms.items()}
            d_ = (bvs["pg"] - bvs["ng"]) - (bvs["ps"] - bvs["ns"])
            p_pos, p_neg, p_two, nnan = pvals(d_, bench.B)
            dd[ds] = {"complete": all(v["complete"] for v in ms.values()),
                      "contrast": {"D": float((pts["pg"] - pts["ng"]) - (pts["ps"] - pts["ns"])), "ci": ci(d_), "p_pos": p_pos,
                                   "p_neg": p_neg, "p_two": p_two, "nan_draws": nnan, "folds": fl}}
        adj = holm({ds: (r["contrast"]["p_two"] if r["contrast"] and r["complete"] else None) for ds, r in dd.items()})
        for ds, r in dd.items():
            r["p_holm"] = adj[ds]; r["significant"] = bool(r["complete"] and adj[ds] is not None and adj[ds] <= ALPHA)
        out[f"gain_G_minus_S_{m}"] = {"benchmarks": dd, "n_significant": sum(r["significant"] for r in dd.values())}
    return out


def an_s2(benches):
    cell = lambda c: (f"x:{c}", "gt", "s0")
    pairs = {"pop_gain_lr": ("lr_blrpop", "lr_blr"), "pop_gain_tree": ("xgb_blrpop", "xgb_blr"),
             "learner_gain_blr": ("xgb_blr", "lr_blr"), "learner_gain_blrpop": ("xgb_blrpop", "lr_blrpop")}
    out = {k: contrast_family(benches, lambda ds, a=a, b=b: (cell(a), cell(b), False)) for k, (a, b) in pairs.items()}
    inter = {}
    for ds, bench in benches.items():
        ms = {c: bench.model(cell(c)) for c in ("xgb_blrpop", "xgb_blr", "lr_blrpop", "lr_blr")}
        fl = sorted(set.intersection(*[set(v["folds"]) for v in ms.values()])) if all(v["folds"] for v in ms.values()) else []
        if not fl:
            inter[ds] = {"complete": False, "contrast": None}; continue
        bv = {c: bench.boot(v, f"s2:{c}", fl) for c, v in ms.items()}
        pt = {c: np.mean([np.mean([r["pt"] for r in v["folds"][f]]) for f in fl]) for c, v in ms.items()}
        d_ = (bv["xgb_blrpop"] - bv["xgb_blr"]) - (bv["lr_blrpop"] - bv["lr_blr"])
        p_pos, p_neg, p_two, nnan = pvals(d_, bench.B)
        inter[ds] = {"complete": all(v["complete"] for v in ms.values()),
                     "contrast": {"D": float((pt["xgb_blrpop"] - pt["xgb_blr"]) - (pt["lr_blrpop"] - pt["lr_blr"])), "ci": ci(d_),
                                  "p_pos": p_pos, "p_neg": p_neg, "p_two": p_two, "nan_draws": nnan, "folds": fl}}
    adj = holm({ds: (r["contrast"]["p_two"] if r["contrast"] and r["complete"] else None) for ds, r in inter.items()})
    for ds, r in inter.items():
        r["p_holm"] = adj[ds]; r["significant"] = bool(r["complete"] and adj[ds] is not None and adj[ds] <= ALPHA)
    out["interaction"] = {"benchmarks": inter, "n_significant": sum(r["significant"] for r in inter.values())}
    same = {}                                              # the logistic x Best-LR+ cell must reproduce kt25 (max |dp|)
    for ds, bench in benches.items():
        dmax = []
        for f in range(5):
            a = bench.files(cell("lr_blr"), f); b = bench.files(("bestlrplus", "gt", "s0"), f)
            if a and b:
                A, Bm = np.load(a[0]), np.load(b[0])
                dmax.append(float(np.abs(A[2] - Bm[2]).max()) if A.shape == Bm.shape and (A[:2] == Bm[:2]).all() else float("inf"))
        same[ds] = dmax
    out["lr_blr_vs_kt25_max_abs_dp"] = same
    return out


def an_s4(benches, main_json):
    res = {}
    for ds, bench in benches.items():
        base = main_json["all_cells"]["benchmarks"][ds]
        top2 = [m for m in (base["strongest"], base["second"]) if m]
        specs = {n: (n, "gt", "seeds" if n in top2 and n != "bestlrplus" else "s0") for n in OPP}
        r = iut(bench, ("probe", "gt", "seeds"), specs, "s4")
        r["seeded"] = ["probe"] + [m for m in top2 if m != "bestlrplus"]
        res[ds] = r
    return {"all_cells": summarize(res)}


def an_s5(benches):
    out = {}
    for v in ABL:
        out[f"full_minus_{v}"] = contrast_family(benches, lambda ds, v=v: (("probe", "gt", "s0"), ("probe", "gt", f"abl:{v}"), False),
                                                  direction="pos" if v == "mtrans" else "two")
        out[f"lead_{v}"] = summarize({ds: iut(b, ("probe", "gt", f"abl:{v}"), opp_specs(ds, OPP), f"s5:{v}") for ds, b in benches.items()})
    return out


def an_s6(benches):
    return {"all_cells": summarize(main_like(benches, "s0", "s0", lambda ds: OPP))}


def an_s7(benches):
    return {"all_cells": summarize(main_like(benches, "s0", "s0", lambda ds: OPP, arm="std"))}


def an_decide(main_json, tuned_json, s5_json):
    """section 5: (A) A1 + A2 (+ A3 through the tuned category); (B) deep-only >= 4 wins; (C) otherwise; lower of the two."""
    a2 = s5_json["full_minus_mtrans"]["n_significant"] >= 4

    def cat(js):
        fam = js["all_cells"]["family"]; deep = js["deep_only"]["family"]
        a1 = fam["n_wins"] >= 5 and fam["median_lead"] is not None and fam["median_lead"] >= 1.0
        b = deep["n_wins"] >= 4
        return ("A" if (a1 and a2) else ("B" if b else "C")), {"A1": a1, "A2": a2, "B_deep_wins_ge4": b, "wins": fam["n_wins"],
                                                                "median_lead": fam["median_lead"], "deep_wins": deep["n_wins"]}
    c0, d0 = cat(main_json); c1, d1 = cat(tuned_json)
    final = max(c0, c1)                                     # "A" < "B" < "C": the lower category is the later letter
    return {"default": {"category": c0, **d0}, "tuned": {"category": c1, **d1}, "final": final,
            "A2_mtrans_significant": s5_json["full_minus_mtrans"]["n_significant"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kit"); ap.add_argument("--analysis", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--q", default="70"); ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--datasets", default=""); ap.add_argument("--main"); ap.add_argument("--tuned"); ap.add_argument("--s5")
    ap.add_argument("--selection")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = a.analysis + ("" if a.q == "70" else f"_q{a.q}")
    if a.analysis == "decide":
        res = an_decide(json.load(open(a.main)), json.load(open(a.tuned)), json.load(open(a.s5)))
        json.dump(res, open(out / "p5_decide.json", "w"), indent=1)
        print(json.dumps(res, indent=1)); return
    default_ds = {"s8": ["junyi2015", "slepemapy"], "s9": ["dbe_kt22"]}.get(a.analysis, DS8)
    dss = a.datasets.split(",") if a.datasets else default_ds
    if a.analysis == "s9" and not (Path(a.kit) / "pykt-toolkit" / "data" / f"dbe_kt22_gt{a.q}").exists():
        raise SystemExit("s9: no DBE-KT22 data; nothing computed")
    manifest = []
    benches = {ds: Bench(a.kit, ds, a.q, a.B, manifest) for ds in dss}
    if a.analysis in ("main", "s8", "s9"):
        res = an_main(benches)
        if a.analysis == "s9":                              # one benchmark, alpha = 0.05 without Holm (registration 7.9)
            r = res["all_cells"]["benchmarks"]["dbe_kt22"]
            res["confirmatory"] = {"p_iut": r["p_iut"], "holds": bool(r["complete"] and r["p_iut"] is not None and r["p_iut"] <= ALPHA)}
    elif a.analysis == "tuned":
        res = an_tuned(benches, json.load(open(a.main)), json.load(open(a.selection)))
    elif a.analysis == "s1":
        res = an_s1(benches)
    elif a.analysis == "s2":
        res = an_s2(benches)
    elif a.analysis == "s4":
        res = an_s4(benches, json.load(open(a.main)))
    elif a.analysis == "s5":
        res = an_s5(benches)
    elif a.analysis == "s6":
        res = an_s6(benches)
    elif a.analysis == "s7":
        res = an_s7(benches)
    else:
        raise SystemExit(f"unknown analysis {a.analysis}")
    res["_meta"] = {"analysis": a.analysis, "q": a.q, "B": a.B, "datasets": dss, "freeze_before": os.environ.get("FREEZE_BEFORE"),
                    "T": {ds: b.T for ds, b in benches.items()}, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    json.dump(res, open(out / f"p5_{tag}.json", "w"), indent=1)
    json.dump(manifest, open(out / f"p5_inputs_{tag}.json", "w"), indent=1)
    print(f"p5_{tag}.json written ({len(manifest)} input files listed in p5_inputs_{tag}.json)")


if __name__ == "__main__":
    main()
