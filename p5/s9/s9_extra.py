"""Restricted workflow for authorised researchers only. No data or access rights are provided.
Use an isolated, approved workspace outside the source tree with umask 077. Keep every raw or derived file,
state, trace, console stream and identifier private. Do not include them with these scripts.

Supply the genuine eligibility table, private root, timing evidence and authorised freeze cutoff independently.
Do not use assumptions about timing to complete the analysis.

Paper 5 S9 (DBE-KT22): the analyses reported with the confirmatory test (append 3 sections 9-11, 10b, 9.2 item 6),
with the rules of append 5c section 3 (修34, 修35, 修36, 修37, SH119, 修30 S9 part; flag file of 3.8).

Runs once, in the same CPU job as `run_analysis.sh s9` and after it (append 3, 15 step 5). It first reads the
eligibility table written by s9_trace.py (append 3, 12.3); a claim that is not eligible gets p = 1 and its contrasts
are not computed (no prediction file of it is opened). All statistics reuse p5/p5_compare.py (public copy):
its Bench class (test file, post-T keys, label check, learner weight matrix W and fold draws F from
SeedSequence([2026, 5]).spawn(11)[10], weighted AUC with ties counted 1/2, B = 2000), its boot() for the registered
two-level version and its holm(). Nothing else is drawn.

  versions (9.2 item 6; 6.11): main = the test exports (the links made by link_s9.sh for eligible cells, read exactly
      as p5_compare reads them); pure-prefix = every key's pure-prefix row of the strict export; strict = the rows of the
      strict-version keys (unaffected keys: pure-prefix row; affected keys: strict row). The strict exports are read
      from the private results directory only for cells whose strict export the table marks valid, after checking that
      their modification time is before FREEZE_BEFORE; they are mapped back to (test row, position) by the key map
      and written owner-only under <private root>/s9x/<version>/; path, size, mtime and SHA-256 of every input go to
      the private detail. The same W and F (same seed) serve all three versions; each version has its own key set.
  fixed version (9.1): D*_c = mean over the five folds of the learner-weighted AUC differences, no fold draw.
  undefined draws (9.3, SH81): V defined draws, k unfavourable; p = (1 + k) / (V + 1) (drop) and p' = (1 + k + B - V) /
      (B + 1) (count as unfavourable); V = 0 -> not estimable, never a win; 95% Clopper-Pearson interval of the tail
      share and whether the decision could flip within it; degenerate interval (AC10 L61): every fixed draw defined and
      max - min <= 1e-10 AUC points.
  confirmation (9.2): items 1 (timing evidence, given on the command line), 2 (all 60 cells eligible), 3 (11 point
      differences > 0), 4 (registered and fixed p_IUT <= 0.05), 5 (item 4 under both treatments of undefined draws);
      item 6 and the reading by s9_ledger.pre_response_reading with the training-side unknown-time share of avail.json;
      item 6, second sentence: per fold and model the AUC of the main and the pure-prefix version, their difference,
      the number of keys whose score differs, and the flagged cells where the two versions differ;
      append 5b 1.5: when the table's E5 count (ii) is above 0, or missing, "pre-response" becomes "record order".
      Append 5c: a comparison whose cells lack the 修34 isolation evidence or the 修35 binding gets p = 1 in the
      confirmation (all versions), each claim on its own cells (main: probe and opponent; 10b: the KC-restricted probe
      and opponent, and probe and kc_sym for full - restricted; 10: probe and -trans; 11: plug, akt and plugneu); CoKT
      gets p = 1 in the strict version when its 修36 evidence fails in any fold. reason = eligibility for any failed
      eligibility condition, including pure-prefix / strict versions that are not computable (5c 3.6).
  reverse test (9.4, 5c 3.3 丙): p- = (1 + #{D* >= 0}) / (V + 1) on the fixed version, Holm over the 11 opponents
      (alpha 0.05), under both treatments; not-estimable entries keep their place with p = 1; behind_robust when the
      same opponent with a negative difference passes both.
  c* and c_max (9.5); simultaneous band (9.6, AC9 L56): per opponent the fixed draws, undefined set to -100 (lower) or
      +100 (upper) points, lower end = order statistic floor(a (B + 1)) = 4, upper = B + 1 - 4 = 1,997 (a = 0.05 / 22);
      lead over the strongest listed opponent = [min of lower ends, min of upper ends]; not reported when fewer than
      11 opponents are estimable (5c 3.3 乙); label from the isolation evidence (5c 3.1).
  SH24 (10), KC-restricted probe (10b; KC note of 5c 3.5), AKT plug-in (11): as registered, each on its own cells;
      the wording of 10 and 11 by the same reading (s9_ledger.pre_response_reading with the 0.1% threshold, and 5b
      1.5); the KC note is "incomplete" when the restricted probe or an opponent lacks the 修34 / 修35 evidence.
  95% Clopper-Pearson interval of the tail share under both treatments of undefined draws.

Private interface only, after qualification and the registered S9 analysis:
  FREEZE_BEFORE="<independently established cutoff>" python -I p5/s9/s9_extra.py <kit> --elig <eligibility json>
      --timing {yes,no} --out <private analysis directory> --private_root DIR [--B 2000]
Writes <out>/p5_s9x.json (aggregate numbers only) and <out>/p5_s9x_flags.json (flags only, for claims_5c.py).
"""
import os

os.umask(0o077)

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
PRIVATE = None
D = "dbe_kt22_gt70"
ALPHA = 0.05
DEGENERATE = 1e-10
STEMS = {"probe": f"gt/{D}_question_s_full", "bestlrplus": f"gt_bestlr/{D}_question_bestlrplus",
         "iekt": f"p5/iekt/plugin_pred/{D}_iekt_none_p5", "mtrans": f"p5/ablation/{D}_question_p5_mtrans",
         "kc_sym": f"p5/kc_sym/{D}_question_p5_kcsym", "plug": f"p5/plugin/plugin_pred/{D}_akt_pop_mlp_p5",
         "plugneu": f"p5/plugin_neu/plugin_pred/{D}_akt_pop_mlp_p5neu"}
STEMS.update({m: f"gt/plugin_pred/{D}_{m}_none" for m in
              ("akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt", "dtransformer", "qdktb", "cokt")})


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------------------------------------------- p values
def cp_interval(k, n, conf=0.95):
    from scipy.stats import beta
    if n == 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(beta.ppf((1 - conf) / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - (1 - conf) / 2, k + 1, n - k))
    return lo, hi


def pv(d, B, sign=+1, alpha=ALPHA):
    """one-sided p for sign * D > 0 under both treatments of undefined draws (9.3)."""
    d = np.asarray(d, np.float64)
    ok = ~np.isnan(d); V = int(ok.sum())
    k = int((d[ok] <= 0).sum()) if sign > 0 else int((d[ok] >= 0).sum())
    out = {"V": V, "undefined": B - V, "k": k, "p_unfavourable": (1 + k + B - V) / (B + 1)}
    ku = k + B - V                                   # tail count when undefined draws count as unfavourable
    ulo, uhi = cp_interval(ku, B)
    out["p_unfavourable_mc95"] = [(1 + ulo * B) / (B + 1), (1 + uhi * B) / (B + 1)]
    out["decision_may_flip_unfavourable"] = bool((out["p_unfavourable_mc95"][0] <= alpha)
                                                 != (out["p_unfavourable_mc95"][1] <= alpha))
    if V == 0:
        out.update(p_drop=None, estimable=False)
        return out
    out.update(p_drop=(1 + k) / (V + 1), estimable=True)
    lo, hi = cp_interval(k, V)
    plo, phi = (1 + lo * V) / (V + 1), (1 + hi * V) / (V + 1)
    out["p_drop_mc95"] = [plo, phi]
    out["decision_may_flip"] = bool((plo <= alpha) != (phi <= alpha))
    return out


def p_of(x, treat):
    """p of one treatment; not estimable -> 1."""
    if x is None:
        return 1.0
    v = x["p_drop"] if treat == "drop" else x["p_unfavourable"]
    return 1.0 if v is None else float(v)


def pct_ci(v):
    v = np.asarray(v, np.float64); ok = ~np.isnan(v)
    return [float(np.percentile(v[ok], 2.5)), float(np.percentile(v[ok], 97.5))] if ok.any() else [None, None]


def band(draws_by_opp, B, alpha=ALPHA):
    """append 3, 9.6 (AC9 L56): Bonferroni two-sided band per opponent and the lead over the strongest listed one."""
    m = 2 * len(draws_by_opp) if draws_by_opp else 22
    a = alpha / m
    lo_i = int(np.floor(a * (B + 1)))                # 1-based order statistic (4 for B = 2000, 11 opponents)
    hi_i = B + 1 - lo_i                              # 1,997
    per = {}
    for c, d in draws_by_opp.items():
        d = np.asarray(d, np.float64)
        lo = np.sort(np.where(np.isnan(d), -100.0, d))[lo_i - 1]
        hi = np.sort(np.where(np.isnan(d), 100.0, d))[hi_i - 1]
        per[c] = [float(lo), float(hi)]
    lead = [min(v[0] for v in per.values()), min(v[1] for v in per.values())] if per else [None, None]
    return {"order_statistics": [lo_i, hi_i], "per_opponent": per, "lead_over_strongest": lead}


def precision(lead):
    """append 3, 9.6 last item: each statement that applies (an interval above 0 and below 1 point gets both)."""
    lo, hi = lead
    if lo is None:
        return None
    parts = []
    if lo <= 0 <= hi and lo <= 1.0 <= hi:
        parts.append("precision insufficient to distinguish no lead from a 1-point lead")
    if hi < 1.0:
        parts.append("excludes a 1-point lead")
    if lo > 0:
        parts.append("consistent with a lead")
    return "; ".join(parts) if parts else "neither"


def holm(p, PC):
    """Holm over a dict name -> p, not-estimable entries kept in place with p = 1 (5c 3.3 丙)."""
    return PC.holm({k: (1.0 if v is None else v) for k, v in p.items()})


# ---------------------------------------------------------------------------------------------------- models
class Version:
    """one scoring version: a Bench of p5_compare (same W and F) and the model dictionaries read from given files."""

    def __init__(self, PC, kit, B, name, manifest):
        self.name, self.PC = name, PC
        self.bench = PC.Bench(kit, "dbe_kt22", "70", B, manifest)
        self.models, self.paths = {}, {}

    def add(self, m, paths):
        self.paths[m] = dict(paths)
        folds = {f: [self.bench.load(p, f)] for f, p in paths.items()}
        self.models[m] = {"folds": folds, "complete": len(folds) == 5,
                          "pt": float(np.mean([v[0]["pt"] for v in folds.values()])) if folds else None}

    def has(self, m):
        return m in self.models and self.models[m]["complete"]

    def fixed(self, a, b):
        A, Bm = self.models[a], self.models[b]
        d = np.mean([A["folds"][f][0]["bv"] - Bm["folds"][f][0]["bv"] for f in range(5)], axis=0)
        return d

    def two_level(self, a, b):
        A, Bm = self.models[a], self.models[b]
        return self.bench.boot(A, a, list(range(5))) - self.bench.boot(Bm, b, list(range(5)))

    def point(self, a, b):
        A, Bm = self.models[a], self.models[b]
        pa = np.mean([np.mean([r["pt"] for r in A["folds"][f]]) for f in range(5)])     # as p5_compare.contrast
        pb = np.mean([np.mean([r["pt"] for r in Bm["folds"][f]]) for f in range(5)])
        return float(pa - pb)

    def contrast(self, a, b, B):
        if not (self.has(a) and self.has(b)):
            return None
        fx, tl = self.fixed(a, b), self.two_level(a, b)
        okf = ~np.isnan(fx)
        return {"D": self.point(a, b), "fixed": pv(fx, B), "registered": pv(tl, B), "fixed_reverse": pv(fx, B, -1),
                "registered_reverse": pv(tl, B, -1), "ci_fixed": pct_ci(fx), "ci_registered": pct_ci(tl),
                "degenerate_interval": bool(okf.all() and float(fx.max() - fx.min()) <= DEGENERATE),
                "_fx": fx, "_tl": tl}


def iut_items(V, lead, opps, B, adjust=None):
    """append 3, 9.2 items 3-5 for `lead` against `opps` in version V; adjust: opponent -> forced p = 1 (5c)."""
    adjust = adjust or {}
    res = {"contrasts": {}, "complete": V.has(lead) and all(V.has(c) for c in opps)}
    for c in opps:
        x = V.contrast(lead, c, B)
        res["contrasts"][c] = x
    if not res["complete"]:
        res.update(item3=False, item4=False, item5=False, holds=False, p_iut={})
        return res
    pt = {}
    for vers in ("registered", "fixed"):
        for tr in ("drop", "unfavourable"):
            pt[f"{vers}_{tr}"] = max((1.0 if c in adjust else p_of(res["contrasts"][c][vers], tr)) for c in opps)
    res["p_iut"] = pt
    res["item3"] = all(res["contrasts"][c]["D"] > 0 for c in opps)
    res["item4"] = pt["registered_drop"] <= ALPHA and pt["fixed_drop"] <= ALPHA
    res["item5"] = res["item4"] and pt["registered_unfavourable"] <= ALPHA and pt["fixed_unfavourable"] <= ALPHA
    res["holds"] = bool(res["item3"] and res["item4"] and res["item5"])
    res["adjusted_to_p1"] = sorted(adjust)
    return res


def item6(vm, vp):
    """append 3, 9.2 item 6 (second sentence): per fold and model the AUC (points) of the main and the pure-prefix
    version, their difference and the number of keys whose stored score differs; a cell where the two versions differ
    (any score, key set or AUC) is flagged."""
    T, Tt = vm.bench.T, vm.bench.Tt

    def keyed(p):
        A = np.load(p); ro, po = A[0].astype(np.int64), A[1].astype(np.int64)
        mk = np.array([Tt[r][q] >= T for r, q in zip(ro, po)], bool)
        return dict(zip((ro[mk] * 1000 + po[mk]).tolist(), A[2][mk].astype(np.float64).tolist()))
    out = {}
    for m in sorted(set(vm.models) & set(vp.models)):
        per = {}
        for f in range(5):
            if f not in vm.paths.get(m, {}) or f not in vp.paths.get(m, {}):
                continue
            a, b = keyed(vm.paths[m][f]), keyed(vp.paths[m][f])
            common = sorted(set(a) & set(b))
            nd = sum(1 for k in common if a[k] != b[k])
            am, ap = float(vm.models[m]["folds"][f][0]["pt"]), float(vp.models[m]["folds"][f][0]["pt"])
            per[f] = {"auc_main": am, "auc_prefix": ap, "main_minus_prefix": am - ap, "keys_compared": len(common),
                      "keys_only_main": len(set(a) - set(b)), "keys_only_prefix": len(set(b) - set(a)),
                      "keys_score_differs": nd,
                      "max_abs_score_diff": max((abs(a[k] - b[k]) for k in common), default=None),
                      "cell_differs": bool(nd or set(a) != set(b) or am != ap)}
        out[m] = {"folds": per, "auc_main_mean": vm.models[m]["pt"], "auc_prefix_mean": vp.models[m]["pt"],
                  "flagged_folds": [f for f, v in per.items() if v["cell_differs"]]}
    return out


def strip(x):
    """drop the draw arrays before writing."""
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, list):
        return [strip(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


# ---------------------------------------------------------------------------------------------------- main
def read_table(path):
    t = json.loads(Path(path).read_text())
    if not isinstance(t, dict) or "cells" not in t or "claims" not in t:
        raise SystemExit("STOP: the eligibility table lacks cells or claims; nothing computed")
    for c in ("main_iut", "sh24_mtrans", "kc_symmetry", "akt_plugin"):
        if c not in t["claims"]:
            raise SystemExit(f"STOP: the eligibility table has no entry for claim {c}; nothing computed")
    return t


def run(a):
    PC = load_mod("p5_compare", HERE.parent / "p5_compare.py")
    LG = load_mod("s9_ledger", HERE / "s9_ledger.py")
    if PC.FREEZE is None:
        raise SystemExit("STOP: FREEZE_BEFORE is not set")
    kit, priv, B = Path(a.kit), Path(a.private_root), a.B
    tab = read_table(a.elig)
    cells, claims = tab["cells"], tab["claims"]
    OPP = list(PC.OPP)                                              # SEQ9 + bestlrplus + iekt, as p5_compare
    assert len(OPP) == 11
    sok = lambda m: all(cells.get(f"{m}|{f}", {}).get("strict_export_ok") for f in range(5))   # noqa: E731
    ev5 = lambda m, k: all((cells.get(f"{m}|{f}", {}).get("evidence_5c") or {}).get(k) for f in range(5))   # noqa: E731
    need = {"main_iut": ["probe"] + OPP, "sh24_mtrans": ["probe", "mtrans"], "kc_symmetry": ["kc_sym"] + OPP,
            "akt_plugin": ["plug", "plugneu", "akt"]}
    used = sorted({m for c, ms in need.items() if claims[c]["eligible"] for m in ms})
    manifest, detail = [], []
    km = None
    import pandas as pd
    vers = {"main": Version(PC, kit, B, "main", manifest)}
    for m in used:                                                  # main: the linked exports, as p5_compare reads them
        paths = {}
        for f in range(5):
            p = kit / "ours_results" / f"{STEMS[m]}_test_fold{f}.npy"
            if cells.get(f"{m}|{f}", {}).get("eligible") and p.exists() and p.stat().st_mtime < PC.FREEZE:
                paths[f] = p
        vers["main"].add(m, paths)
    # pure-prefix and strict versions from the strict exports (private), mapped back through the key map
    km = pd.read_csv(priv / "data" / D / "test_strict_keys.csv")
    kmi = km.set_index("strict_row")
    for vname in ("prefix", "strict"):
        V = Version(PC, kit, B, vname, manifest); vers[vname] = V
        for m in used:
            if not sok(m):
                continue
            paths = {}
            for f in range(5):
                src = priv / "results" / f"{STEMS[m]}_test_strict_fold{f}.npy"
                if not (src.exists() and src.stat().st_mtime < PC.FREEZE):
                    continue
                st = src.stat()
                if vname == "prefix":
                    detail.append({"file": str(src), "size": st.st_size, "sha256": sha256(src),
                                   "mtime": datetime.datetime.fromtimestamp(st.st_mtime).isoformat()})
                A = np.load(src)
                info = kmi.loc[A[0].astype(np.int64)]
                sel = (info["kind"].to_numpy() == "P") if vname == "prefix" else (info["strict_version"].to_numpy() == 1)
                out = np.stack([info["main_row"].to_numpy()[sel], info["main_pos"].to_numpy()[sel],
                                A[2][sel], A[3][sel]]).astype(np.float64)
                dst = priv / "s9x" / vname / f"{STEMS[m]}_test_fold{f}.npy"
                dst.parent.mkdir(parents=True, exist_ok=True)
                np.save(dst, out); paths[f] = dst
            if len(paths) == 5:
                V.add(m, paths)

    # 5c adjustments (confirmation level only), each claim on its own cells (5c 3.1, 3.2: "各核其所用的格")
    def adj_for(lead, opps):
        return {c: "isolation or binding evidence missing (修34 / 修35)" for c in opps
                if not (ev5(lead, "isolation_proven") and ev5(c, "isolation_proven")
                        and ev5(lead, "binding_ok") and ev5(c, "binding_ok"))}
    m36 = tab.get("cokt_m36", {})
    cokt_m36_ok = all((m36.get(str(f)) or m36.get(f) or {}).get("ok") for f in range(5))

    def with_m36(adj):
        adj = dict(adj)
        if not cokt_m36_ok:
            adj["cokt"] = "修36 evidence missing in a fold"
        return adj
    adj_conf = adj_for("probe", OPP)                                  # main IUT: probe and the 11 opponents
    adj_strict = with_m36(adj_conf)
    adj_kc = adj_for("kc_sym", OPP)                                   # 10b: the restricted probe's own evidence
    adj_kc_strict = with_m36(adj_kc)
    adj_fk = adj_for("probe", ["kc_sym"])                             # 10b: full - restricted
    adj_sh24 = adj_for("probe", ["mtrans"])                           # 10: full - (-trans)
    adj_plug = adj_for("plug", ["akt", "plugneu"])                    # 11: whole head - bare, whole - neutral
    padj = lambda x, adj, c, t: 1.0 if c in adj else p_of(x, t)       # noqa: E731
    out = {"_meta": {"elig_sha256": sha256(a.elig), "script_sha256": sha256(__file__), "B": B,
                     "freeze_before": os.environ.get("FREEZE_BEFORE"), "timing_evidenced": a.timing == "yes",
                     "p5_compare_sha256": sha256(HERE.parent / "p5_compare.py")}}
    res = {}
    main_ok_claim = claims["main_iut"]["eligible"]
    computable = bool(claims["main_iut"]["versions_computable"])
    for vname, V in vers.items():
        r = {}
        if main_ok_claim and (vname == "main" or computable):
            r["iut"] = iut_items(V, "probe", OPP, B, adj_strict if vname == "strict" else adj_conf)
            r["iut_registered_raw"] = iut_items(V, "probe", OPP, B)            # without the 5c adjustments
        else:
            r["iut"] = None
        res[vname] = r
    # ---- main version: 9.3-9.6
    M = res["main"]
    mi = M.get("iut")
    if mi and mi["complete"]:
        C = mi["contrasts"]
        rev_drop = {c: (C[c]["fixed_reverse"]["p_drop"] if C[c] else None) for c in OPP}
        rev_unf = {c: (C[c]["fixed_reverse"]["p_unfavourable"] if C[c] else None) for c in OPP}
        hd, hu = holm(rev_drop, PC), holm(rev_unf, PC)
        M["reverse_holm"] = {"drop": hd, "unfavourable": hu}
        behind = [c for c in OPP if C[c] and C[c]["D"] < 0 and hd[c] <= ALPHA]
        robust = [c for c in behind if hu[c] <= ALPHA]
        M["behind"] = behind; M["behind_robust"] = robust
        M["registered_reverse_p"] = {c: (C[c]["registered_reverse"]["p_drop"] if C[c] else None) for c in OPP}
        aucs = {c: vers["main"].models[c]["pt"] for c in OPP if vers["main"].has(c)}
        cstar = max(aucs, key=aucs.get) if aucs else None
        cmax = max(OPP, key=lambda c: p_of(C[c]["fixed"], "drop") if C[c] else 1.0)
        M["c_star"] = {"name": cstar, "D": C[cstar]["D"] if cstar else None,
                       "ci_pairwise_uncorrected": C[cstar]["ci_registered"] if cstar else None}
        M["c_max"] = cmax
        M["degenerate_required_differences"] = [c for c in OPP if C[c] and C[c]["D"] > 0 and C[c]["degenerate_interval"]]
        est = [c for c in OPP if C[c] and C[c]["fixed"]["estimable"]]
        M["panel_estimable"] = len(est)
    for vname, V in vers.items():                                    # 9.6 per version (5c 3.3 乙)
        r = res[vname]; it = r.get("iut")
        if it and it["complete"]:
            C = it["contrasts"]
            est = {c: C[c]["_fx"] for c in OPP if C[c] and C[c]["fixed"]["estimable"]}
            r["band"] = band(est, B) if len(est) == 11 else {"not_reported": "fewer than eleven opponents estimable",
                                                             "panel": sorted(est)}
            if len(est) == 11:
                r["band"]["precision"] = precision(r["band"]["lead_over_strongest"])
            r["lead_over_strongest_point"] = min(C[c]["D"] for c in OPP)
            ref = V.bench.ref                    # 修37: digest of the version's scored key list (all folds)
            r["keys_sha256"] = hashlib.sha256(b"".join(np.asarray(ref[f][0], np.int64).tobytes()
                                                        for f in sorted(ref))).hexdigest()
            kall = np.concatenate([np.asarray(ref[f][0], np.int64) for f in sorted(ref)])
            r["events_and_learners"] = {"events": int(np.mean([x[0]["n"] for x in V.models["probe"]["folds"].values()])),
                                        "learners": int(len(np.unique(V.bench.lrow[kall // 1000])))}   # this version's keys
    # ---- confirmation and reading (9.2, 5c 3.1-3.3)
    timing = a.timing == "yes"
    isolation_proven = all(ev5(m, "isolation_proven") for m in ["probe"] + OPP)
    binding_all = all(ev5(m, "binding_ok") for m in ["probe"] + OPP)
    panel_complete = bool(mi and mi["complete"] and M.get("panel_estimable") == 11)
    stats = {v: bool(res[v].get("iut") and res[v]["iut"]["holds"]) for v in vers}
    main_confirms = bool(timing and main_ok_claim and stats["main"])
    prefix_c = stats["prefix"] if (computable and res["prefix"].get("iut") and res["prefix"]["iut"]["complete"]) else None
    strict_c = stats["strict"] if (computable and res["strict"].get("iut") and res["strict"]["iut"]["complete"]) else None
    avail = json.loads((priv / "checks" / "avail.json").read_text())["avail"]
    share = float(avail["training"]["unknown_share"])
    reading, why = LG.pre_response_reading(main_confirms, prefix_c, strict_c, share)
    e5 = tab.get("e5_5b")                       # append 5b 1.5: (ii) > 0, or counts missing -> no "pre-response"
    e5_block = e5 is None or e5.get("affected_scored_keys") is None or e5["affected_scored_keys"] > 0
    if reading == "pre_response" and e5_block:
        reading = "record_order"
        why = why + ["append 5b 1.5: E5-removed transactions not submitted when a scored key was opened "
                     + ("(counts missing)" if e5 is None else f"({e5.get('affected_scored_keys')} keys)")]
    behind = M.get("behind") or []
    if reading == "pre_response":
        outcome = "preresponse"
    elif reading == "record_order":
        outcome = "recordorder"
    elif behind:
        outcome = "behind"
    else:
        outcome = "not_confirmed"
    versions_ok = bool(computable and all(res[v].get("iut") and res[v]["iut"]["complete"] for v in ("prefix", "strict")))
    elig_fail = ((not timing) or (not main_ok_claim) or (not panel_complete) or (not isolation_proven)
                 or (not binding_all) or (not versions_ok))      # 5c 3.6: versions not computable is eligibility
    reason = ("eligibility" if elig_fail else "threshold") if outcome == "not_confirmed" else None
    # ---- KC note (5c 3.5) and the additional claims (10, 10b, 11), each version
    add = {}
    for vname, V in vers.items():
        r = {}
        if claims["kc_symmetry"]["eligible"] and (vname == "main" or claims["kc_symmetry"]["versions_computable"]):
            ki = iut_items(V, "kc_sym", OPP, B, adj_kc_strict if vname == "strict" else adj_kc)
            fk = V.contrast("probe", "kc_sym", B)
            r["kc_restricted"] = {"iut": ki, "full_minus_restricted": fk, "adjusted_to_p1": sorted(adj_fk)}
        else:
            r["kc_restricted"] = {"ineligible_p": 1.0, "not_computable": vname != "main"}
        if claims["sh24_mtrans"]["eligible"] and (vname == "main" or claims["sh24_mtrans"]["versions_computable"]):
            x = V.contrast("probe", "mtrans", B)
            it = res[vname].get("iut")
            ok = bool(x and it and it["complete"] and x["D"] > 0 and all(
                max(it["p_iut"][f"{v_}_{t_}"], padj(x[v_], adj_sh24, "mtrans", t_)) <= ALPHA
                for v_ in ("fixed", "registered") for t_ in ("drop", "unfavourable")))
            r["sh24"] = {"contrast": x, "gain_claim_stats": ok, "adjusted_to_p1": sorted(adj_sh24),
                         "not_computable": bool(vname != "main" and not (x and it and it["complete"]))}
        else:
            r["sh24"] = {"ineligible_p": 1.0, "gain_claim_stats": False, "not_computable": vname != "main"}
        if claims["akt_plugin"]["eligible"] and (vname == "main" or claims["akt_plugin"]["versions_computable"]):
            x1, x2 = V.contrast("plug", "akt", B), V.contrast("plug", "plugneu", B)
            if x1 and x2:
                pf = max(padj(x1["fixed"], adj_plug, "akt", "drop"), padj(x2["fixed"], adj_plug, "plugneu", "drop"))
                pfu = max(padj(x1["fixed"], adj_plug, "akt", "unfavourable"),
                          padj(x2["fixed"], adj_plug, "plugneu", "unfavourable"))
                pr = max(padj(x1["registered"], adj_plug, "akt", "drop"),
                         padj(x2["registered"], adj_plug, "plugneu", "drop"))
                holds = x1["D"] > 0 and x2["D"] > 0 and pf <= ALPHA
                r["akt_plugin"] = {"whole_minus_bare": x1, "whole_minus_neutral": x2, "p_fixed_max": pf,
                                   "p_fixed_max_unfavourable": pfu, "p_registered_max": pr, "holds": bool(holds),
                                   "holds_both_treatments": bool(holds and pfu <= ALPHA),
                                   "two_level_disagrees": bool(holds and pr > ALPHA),
                                   "adjusted_to_p1": sorted(adj_plug)}
            else:
                r["akt_plugin"] = {"incomplete": True, "holds": False, "not_computable": vname != "main"}
        else:
            r["akt_plugin"] = {"ineligible_p": 1.0, "holds": False, "not_computable": vname != "main"}
        add[vname] = r

    def three(claim_ok, key):
        """append 3, 9.2 (third-last paragraph): the additional claims are read like the main one, by
        s9_ledger.pre_response_reading (the 0.1% training-side unknown-time threshold included) and append 5b 1.5.
        A pure-prefix or strict version that was not computed counts as not computable (None)."""
        st_ = {v: (None if (v != "main" and add[v][key].get("not_computable")) else bool(claim_ok(v))) for v in vers}
        rd, _ = LG.pre_response_reading(bool(st_["main"]), st_["prefix"], st_["strict"], share)
        if rd == "pre_response" and e5_block:
            rd = "record_order"
        return {"pre_response": "preresponse", "record_order": "recordorder"}.get(rd, "none")
    confirmed = outcome in ("preresponse", "recordorder")
    sh24_reading = three(lambda v: confirmed and add[v]["sh24"]["gain_claim_stats"], "sh24")
    plug_reading = three(lambda v: add[v]["akt_plugin"].get("holds", False), "akt_plugin")
    for rd_ in (sh24_reading, plug_reading):                    # 9.2 item 2 of the reading: pre-response needs both
        assert rd_ != "preresponse" or (share <= LG.THETA_UNKNOWN_TRAIN and not e5_block)
    kr = add["main"]["kc_restricted"]
    if "iut" not in kr or not kr["iut"]["complete"] or adj_kc or not all(
            kr["iut"]["contrasts"][c] and kr["iut"]["contrasts"][c]["fixed"]["estimable"] for c in OPP):
        kc = "incomplete"                     # missing, ineligible, not estimable, or without 修34 / 修35 evidence
    elif kr["iut"]["holds"]:
        kc = "passes"
    else:
        fk = kr["full_minus_restricted"]
        dep = bool(fk and fk["D"] > 0 and all(padj(fk[v_], adj_fk, "kc_sym", t_) <= ALPHA
                                                  for v_ in ("fixed", "registered") for t_ in ("drop", "unfavourable")))
        kc = "not_shown_dependent" if dep else "not_shown"
    interval_label = ("interval not reported: fewer than eleven opponents were estimable" if not panel_complete else
                      "95% simultaneous interval" if isolation_proven else
                      "observed on the scored learners as one batch; descriptive resampling range")
    flags = {"outcome": outcome, "timing_evidenced": timing, "isolation_proven": bool(isolation_proven),
             "panel_complete": panel_complete, "behind_robust": bool(outcome == "behind" and M.get("behind_robust")),
             "kc": kc, "reason": reason}
    if not timing:
        assert outcome in ("not_confirmed", "behind", "untested")
    if (not timing or not isolation_proven) and outcome == "not_confirmed":
        assert reason == "eligibility"
    out.update({"versions": {v: strip(res[v]) for v in vers}, "additional": strip(add),
                "item6_main_vs_prefix": strip(item6(vers["main"], vers["prefix"])),
                "reading": {"registered_reading": reading, "why": why, "train_unknown_share": share,
                            "e5_5b": e5, "e5_blocks_preresponse": bool(e5_block),
                            "items": {"1_timing": timing, "2_eligible": main_ok_claim, "versions_computable": computable,
                                      "stats_by_version": stats, "isolation_proven": isolation_proven,
                                      "binding_all": binding_all, "cokt_m36_ok": cokt_m36_ok,
                                      "adjusted_to_p1_confirmation": adj_conf, "adjusted_to_p1_strict": adj_strict,
                                      "adjusted_to_p1_kc": adj_kc, "adjusted_to_p1_kc_strict": adj_kc_strict,
                                      "adjusted_to_p1_full_minus_restricted": adj_fk,
                                      "adjusted_to_p1_sh24": adj_sh24, "adjusted_to_p1_akt_plugin": adj_plug,
                                      "versions_ok": versions_ok},
                            "sh24": sh24_reading, "akt_plugin": plug_reading, "interval_label": interval_label,
                            "summary_numbers_from": "main (on the recorded log)",
                            "sh113_nonzero": (None if tab.get("sh113") is None else
                                              bool(tab["sh113"].get("dependent_targets") or
                                                   tab["sh113"].get("dropped_short_targets"))),
                            "sh113_wording": "comparison on the positions kept by the registered filters (5c 3.4 甲)"},
                "flags": flags})
    od = Path(a.out); od.mkdir(parents=True, exist_ok=True)
    (od / "p5_s9x.json").write_text(json.dumps(out, indent=1, default=str))
    (od / "p5_s9x_flags.json").write_text(json.dumps(flags, indent=1))
    pd_ = priv / "s9x"; pd_.mkdir(parents=True, exist_ok=True)
    (pd_ / "s9x_inputs.json").write_text(json.dumps({"main_inputs": manifest, "strict_exports": detail}, indent=1))
    print(f"p5_s9x.json sha256 {sha256(od / 'p5_s9x.json')}; p5_s9x_flags.json sha256 "
          f"{sha256(od / 'p5_s9x_flags.json')}; private input list {len(manifest)} + {len(detail)} files")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kit"); ap.add_argument("--elig", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--timing", choices=["yes", "no"], required=True)
    ap.add_argument("--private_root", required=True); ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    run(a)


if __name__ == "__main__":
    main()
