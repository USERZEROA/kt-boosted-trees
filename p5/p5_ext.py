"""Public copy. Offline test from the source root: python -I -B p5/tests_a5/ext/test_p5_ext.py
For private reconstruction, pass the independent kit before the subcommand. Formal gates require original
records and timestamps outside this distribution. The fixture mode is for the generated tests only.
For x_main pass --prov with the original provenance object (unread_version_valid, notes, exploratory_families).

Paper 5, append 5: extended analyses (append 4 section 1.5), the plug-in test of cross-check N1, and the reporting rules.

The original registration in p5/prereg/prereg_paper5_append5_*.md lists the original code and fixture hashes
(p5/tests_a5/ext/test_p5_ext.py). Every analysis runs once, after its inputs are complete and after appends 3 and 5 are
stamped (cross-check M-2; checked at run time: subcommand `run` stops when p5/prereg has no stamped append 3 or append 5).

Reuse of the registered p5/p5_compare.py (public copy, SHA-256 checked at import): the post-T
events of a benchmark and their learners (Bench.__init__), the steps of Bench.load (post-T mask, keys sorted, labels equal to
the test file, the same keys and labels as every other file of the fold, point AUC, B bootstrap AUCs with the learner weights
W), the weighted AUC (wauc, auc_b), W and the fold draws F of SeedSequence([2026, 5]).spawn(11)[i], the two-level
bootstrap Bench.boot, iut(), an_main(), an_s1(), an_s2(), an_s5(), an_tuned(), an_decide(), holm() and ci(). Model specs of
p5_compare (name, arm, variant) are translated to manifest ids, so the registered functions run unchanged on verified inputs.

Inputs come only from a manifest written beforehand by the hash-only subcommand `manifest` (path, size, mtime, SHA-256; no file
is parsed; listing and hashing are recorded but are not reads, append 4 section 1.1). At run time each file is read once and
its size and SHA-256 are compared with the manifest before it is parsed. Cut-off (cross-check M-2): a formal input of the
registered analyses on the 8 main benchmarks at q = 0.7 whose modification time is later than 2026-12-12 15:29:00 EST (stamp
of append 4) makes the manifest step stop (exit code 3); the cut-off is never moved. Paths under a reproduction directory
(repro_*) are never formal inputs (SH80); a formal plug-in, tuning or IEKT file must also be older than the start of its
reproduction batch (append 4 section 1.2, item 2).

Inference (append 4 sections 1.5 and 2.0; plan fixes 8-10, 22, 24, SH28, SH41, SH81):
- fixed version (in-text numbers, fix 22): the five seed-0 fits are fixed; per draw b the weighted AUC of each fold with the
  registered learner weights W[b] (the same W as p5_compare), the difference of two models per fold, then the equal-weight
  mean over the five folds; point estimate = mean over the folds of the AUC difference (as registered).
- two-level version (registered procedure: Bench.boot with the registered fold draws F), reported alongside.
- one-sided p = (1 + k)/(V + 1), k = #draws on the unfavourable side (D* <= 0; D* >= 0 for "behind"), V defined draws;
  two-sided p = min(1, 2 min(one-sided)). SH81: "drop" uses the V defined draws, "unfav" counts the B - V undefined draws as
  unfavourable, p = (1 + k + B - V)/(B + 1); V = 0 is not estimable and never passes; a robust pass needs both treatments.
- fix 10: a comparison that needs a missing fold, file or class has p = 1 and keeps its place in the Holm family; the median
  lead counts it as 0. Every p comes with the 95% Clopper-Pearson interval of its tail probability; decisions that differ
  between the lower and the upper ends (after max and Holm) are flagged.
- finite-sample endpoints (SH28, SH41): lower bound at one-sided level a = the floor(a (n + 1))-th smallest draw (rank 0: no
  finite bound), upper = the floor(a (n + 1))-th largest; "unfav" places undefined draws at -100 (lower) / +100 (upper).
- Holm at alpha = 0.05 within each named family only (claim map of append 5); nothing is said across families.

Subcommands (kit = independent input root; run from any directory; python -I):
  manifest --set <set> --out <json> [--q 70] [--extra extra.json] [--cutoff "2026-12-12 15:29:00"]
  run      --analysis <name> --manifest <json> --out <dir> [--B 2000] [--q 70] [--log p5/analysis_log.txt] [--fixture]
  audit    --analysis {m16,m14d,sh25,sh32,x17,x20} --out <dir> [--datasets ...]     (data files only; no model output)
  sh64     --manifest <json> --out <dir> [--selection <tune_selection.json>]       (validation predictions only)
  replay   --analysis {main,s1,s2,s5,tuned,s4,s6,s7,s8} --manifest <json> --registered <p5_x.json> --out <dir> [...]
  claims   --x-main <json> [--x-strict --x-m8 --x-kc --x-n1 <json>] --s9 {confirmed,not_confirmed,behind,untested} --out <dir>
           (fix 33: title and abstract fields, each bound to one panel; reads only p5_ext outputs, after the gate)
Analyses of `run`: see ANALYSES at the end of this file and section 5 of append 5.
"""
import argparse
import datetime
import hashlib
import io
import json
import math
import os
import re
import socket
import sys
import zlib
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ours")); sys.path.insert(0, str(HERE))
import p5_compare as P  # noqa: E402  companion public copy
from kt26_significance import wauc  # noqa: E402  the weighted AUC that p5_compare uses

# Registered original SHA-256 b3afb0bdad119d00e752031cdc2d2df19cd7cb5da284a46c8a7303d624220cf8
# Require the exact de-identified companion, never certify it as the original.
P5_COMPARE_SHA256 = "528ee686b2fae042aece22a200586e559c8372b290e148942ec75c8f748e46a6"
if hashlib.sha256(Path(P.__file__).read_bytes()).hexdigest() != P5_COMPARE_SHA256:
    raise SystemExit("p5_compare.py does not match the reviewed source copy; nothing is computed")

CUTOFF = "2026-12-12 15:29:00"          # cross-check M-2: formal inputs not later than the stamp of append 4 (EST)
TZNAME = "America/New_York"
ALPHA = 0.05
VERS = ("fixed_drop", "fixed_unfav", "two_drop", "two_unfav")
DS8, ORDER, SEQ9, OPP, DEEP, ABL = P.DS8, P.ORDER, P.SEQ9, P.OPP, P.DEEP, P.ABL
UNREAD_ALL, UNREAD_BLR = P.UNREAD_ALL, P.UNREAD_BLR
S8_DS = ["junyi2015", "slepemapy"]
S8_OPP = [m for m in SEQ9 if m != "cokt"]          # registration 7.8: the 8 sequence models of the base panel
CELLS = ["lr_blr", "lr_blrpop", "xgb_blr", "xgb_blrpop"]
BB = ["akt", "simplekt"]
# probe configurations selected on fold-0 validation AUC (append 4 section 6, read 12-12 15:26 EST); cross-checked with the
# configuration that has stage-2 files (folds 1-4)
SH39_PROBE = {"algebra2005": ("10", "0.5"), "assist2009": ("6", "0.9"), "assist2012": ("6", "0.7"), "assist2017": ("10", "0.7"),
              "bridge2algebra2006": ("10", "0.7"), "ednet": ("6", "0.7"), "xes3g5m": ("8", "0.5"), "nips_task34": ("8", "0.7")}
# start of the reproduction batches (released 12-12 03:37 EST; IEKT copies: first output 14:19:19,
# release not recorded, so the earlier bound 12:00 is used); formal files must be older (append 4 section 1.2, item 2)
REPRO_START = {"plug": "2026-12-12 03:37:00", "tune": "2026-12-12 03:37:00", "iekt": "2026-12-12 12:00:00"}
GATE = ("p5/prereg/prereg_paper5_append3*.md", "p5/prereg/prereg_paper5_append5_*.md")
PROBE_TAGS = {"s1": ("probe", "p5_s1"), "s2": ("probe", "p5_s2"), "nots": ("nots", "p5_nots"), "m16": ("ablation16", "p5_m16"),
              "k1": ("singlekey", "p5_k1"), "mr": ("merge_r", "p5_mr"), "c17": ("const17", "p5_c17"), "n7": ("neutral7", "p5_n7"),
              "kc1": ("kc_restricted", "p5_kc1"), "ref": ("ref_rerun", "p5_ref")}
PROBE_TAGS.update({v: ("ablation", f"p5_{v}") for v in ABL})


# ================================================================ small helpers
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def epoch_of(s):
    """'YYYY-mm-dd HH:MM[:SS]' in US Eastern time (the study clock) -> epoch seconds."""
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(TZNAME)
    except Exception:                                      # pragma: no cover
        tz = None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            d = datetime.datetime.strptime(s, fmt)
            return (d.replace(tzinfo=tz) if tz else d).timestamp()
        except ValueError:
            pass
    raise SystemExit(f"bad time {s!r}")


def iso(ep):
    return datetime.datetime.fromtimestamp(ep).isoformat(timespec="seconds")


def clean(o):
    """JSON-safe copy without private keys (leading underscore: bootstrap draws kept in memory only)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items() if not str(k).startswith("_") or str(k) == "_meta"}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


# ================================================================ inference primitives
def tails(d, direction, B):
    """One-sided test from bootstrap draws d (NaN = undefined). direction 'pos': D > 0 (unfavourable D* <= 0); 'neg': D < 0."""
    d = np.asarray(d, float); ok = np.isfinite(d); V = int(ok.sum()); u = int(B - V)
    k = int((d[ok] <= 0).sum()) if direction == "pos" else int((d[ok] >= 0).sum())
    return {"p_drop": ((1 + k) / (V + 1)) if V > 0 else None, "p_unfav": (1 + k + u) / (B + 1), "tail": k, "V": V, "undefined": u,
            "cp_drop": cp_interval(k, V) if V > 0 else [1.0, 1.0], "cp_unfav": cp_interval(k + u, B)}


def cp_interval(k, n, level=0.95):
    """Clopper-Pearson interval of the tail probability (fix 10: Monte Carlo error of the bootstrap p)."""
    from scipy.stats import beta
    a = (1 - level) / 2
    lo = 0.0 if k <= 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta.ppf(1 - a, k + 1, n - k))
    return [lo, hi]


def os_bound(d, a, side):
    """Finite-sample endpoint of the one-sided test above at level a (SH28/SH41; fix 10 inverted), two treatments (SH81)."""
    d = np.asarray(d, float); ok = np.isfinite(d); out = {}
    for tr in ("drop", "unfav"):
        x = d[ok] if tr == "drop" else np.where(ok, d, -100.0 if side == "lower" else 100.0)
        n = len(x); r = int(math.floor(a * (n + 1) + 1e-12))
        if n == 0 or r < 1:
            out[tr] = None
            continue
        xs = np.sort(x)
        out[tr] = float(xs[r - 1]) if side == "lower" else float(xs[n - r])
    return out


def summ(D, d, B, bounds=()):
    """Point difference, percentile interval (registered ci), both one-sided tests, two-sided p, optional endpoints."""
    pos, neg = tails(d, "pos", B), tails(d, "neg", B)
    two = {tr: (min(1.0, 2 * min(pos["p_" + tr], neg["p_" + tr])) if pos["p_" + tr] is not None and neg["p_" + tr] is not None
                else None) for tr in ("drop", "unfav")}
    out = {"D": None if D is None or not np.isfinite(D) else float(D), "ci": P.ci(d), "pos": pos, "neg": neg, "two": two, "_d": d}
    for side, a in bounds:
        out[f"{side}@{a:.6g}"] = os_bound(d, a, side)
    return out


def holm1(ps):
    """Holm-adjusted p with p = 1 for every missing or non-estimable entry (fix 10: the family keeps its denominator)."""
    return P.holm({k: (1.0 if v is None else float(v)) for k, v in ps.items()})


# ================================================================ items, components, families
def comp(name, fx, tw, direction):
    """One directional comparison; fx/tw = summ() of the fixed / two-level draws (None if a required fold or file is missing)."""
    p, cp = {}, {}
    for ver, s in (("fixed", fx), ("two", tw)):
        for tr in ("drop", "unfav"):
            v = f"{ver}_{tr}"
            if s is None:
                p[v], cp[v] = None, [1.0, 1.0]
            elif direction == "two":
                p[v] = s["two"][tr]
                c1, c2 = s["pos"]["cp_" + tr], s["neg"]["cp_" + tr]
                cp[v] = [min(1.0, 2 * min(c1[0], c2[0])), min(1.0, 2 * min(c1[1], c2[1]))]
            else:
                p[v], cp[v] = s[direction]["p_" + tr], s[direction]["cp_" + tr]
    D = fx["D"] if fx is not None else (tw["D"] if tw is not None else None)
    ok_dir = D is not None and (D > 0 if direction == "pos" else (D < 0 if direction == "neg" else True))
    return {"name": name, "direction": direction, "D": D, "complete": fx is not None, "p": p, "cp": cp, "D_ok": ok_dir,
            "fixed": fx, "two": tw}


def item_max(items, name=""):
    """Intersection-union / joint rule: p = max of the component p (a missing component: p = 1, item incomplete)."""
    p, cp = {}, {}
    for v in VERS:
        vals = [it["p"].get(v) for it in items]
        p[v] = 1.0 if (not items or any(x is None for x in vals)) else max(vals)
        cps = [it["cp"].get(v, [1.0, 1.0]) for it in items]
        cp[v] = [max(c[0] for c in cps), max(c[1] for c in cps)] if cps else [1.0, 1.0]
    return {"name": name, "p": p, "cp": cp, "complete": bool(items) and all(it["complete"] for it in items),
            "D_ok": bool(items) and all(it["D_ok"] for it in items), "components": [it["name"] for it in items]}


def item_bonf(items, name=""):
    """Bonferroni minimum over g alternatives (fix 6 / fix 24): p = min(1, g * min p); passes if any alternative is complete."""
    g = len(items); p, cp = {}, {}
    for v in VERS:
        vals = [(1.0 if it["p"].get(v) is None or not it["complete"] else it["p"][v]) for it in items]
        p[v] = min(1.0, g * min(vals)) if vals else 1.0
        cps = [it["cp"].get(v, [1.0, 1.0]) if it["complete"] else [1.0, 1.0] for it in items]
        cp[v] = [min(1.0, g * min(c[0] for c in cps)), min(1.0, g * min(c[1] for c in cps))] if cps else [1.0, 1.0]
    best = min(range(g), key=lambda i: (items[i]["p"]["fixed_drop"] if items[i]["complete"] and items[i]["p"]["fixed_drop"]
                                         is not None else 2.0, i)) if g else None
    return {"name": name, "p": p, "cp": cp, "complete": any(it["complete"] for it in items),
            "D_ok": any(it["complete"] and it["D_ok"] for it in items), "components": [it["name"] for it in items],
            "named": items[best]["name"] if best is not None else None}


def family(items, alpha=ALPHA, provenance="reused", exploratory=False, n_total=None, label=""):
    """Holm over the items of one family for each version and treatment; robust pass = both treatments of the fixed version;
    Monte Carlo flags (fix 10); wording (fix 26)."""
    out = {"label": label, "n_items": len(items), "alpha": alpha, "provenance": provenance, "exploratory": exploratory,
           "versions": {}}
    for v in VERS:
        ps = {k: (it["p"].get(v) if it["complete"] else None) for k, it in items.items()}
        adj = holm1(ps)
        passed = [k for k in items if items[k]["complete"] and items[k]["D_ok"] and adj[k] <= alpha]
        lo = holm1({k: (it["cp"][v][0] if it["complete"] else None) for k, it in items.items()})
        hi = holm1({k: (it["cp"][v][1] if it["complete"] else None) for k, it in items.items()})
        flags = [k for k in items if items[k]["complete"] and items[k]["D_ok"] and (lo[k] <= alpha) != (hi[k] <= alpha)]
        out["versions"][v] = {"p": {k: (1.0 if x is None else x) for k, x in ps.items()}, "p_holm": adj, "pass": passed,
                              "n_pass": len(passed), "mc_flip_possible": flags}
    rob = [k for k in items if k in out["versions"]["fixed_drop"]["pass"] and k in out["versions"]["fixed_unfav"]["pass"]]
    out["robust_fixed"] = rob; out["n_robust_fixed"] = len(rob)
    out["divergent_fixed_vs_two"] = sorted(set(out["versions"]["fixed_drop"]["pass"]) ^ set(out["versions"]["two_drop"]["pass"]))
    out["wording"] = wording(len(rob), n_total or len(items), provenance, exploratory)
    return out


def wording(x, n, provenance, exploratory):
    """Fix 26 wording; 'independent confirmation' is never produced here (only DBE-KT22 under append 3)."""
    if provenance == "independent":
        raise ValueError("p5_ext never labels a result independent; DBE-KT22 is handled by append 3")
    who = {"reused": ("在复用的测试学习者上", "on reused test learners"),
           "unknown": ("在来源未知的测试学习者上", "on test learners of unknown provenance")}[provenance]
    zh = f"{who[0]}，{x}/{n} 个基准达到预定的名义门槛"; en = f"{who[1]}, {x} of {n} benchmarks reached the pre-specified nominal threshold"
    if exploratory:
        zh, en = "探索性：" + zh, "exploratory: " + en
    return {"zh": zh, "en": en}


# ================================================================ numba kernels (new; the AUC kernel is p5_compare.auc_b)
@nb.njit(parallel=True)
def strat_auc_b(order, s, y, g, lidx, W, G):
    """Weighted concordant-pair counts between positives of stratum a and negatives of stratum c, per draw (fix 5)."""
    B = W.shape[0]; n = order.shape[0]
    num = np.zeros((B, G, G)); wp = np.zeros((B, G)); wn = np.zeros((B, G))
    for b in nb.prange(B):
        below = np.zeros(G); tp = np.zeros(G); tn = np.zeros(G)
        i = 0
        while i < n:
            j = i
            for c in range(G):
                tp[c] = 0.0; tn[c] = 0.0
            while j < n and s[order[j]] == s[order[i]]:
                k = order[j]; ww = float(W[b, lidx[k]])
                if y[k] > 0.5:
                    tp[g[k]] += ww
                else:
                    tn[g[k]] += ww
                j += 1
            for a in range(G):
                if tp[a] > 0:
                    for c in range(G):
                        num[b, a, c] += tp[a] * (below[c] + 0.5 * tn[c])
            for c in range(G):
                below[c] += tn[c]; wp[b, c] += tp[c]; wn[b, c] += tn[c]
            i = j
    return num, wp, wn


@nb.njit(parallel=True)
def grouped_wauc_b(order, starts, s, y, lidx, W):
    """Within-group weighted AUC, groups weighted by their weighted event count (SH17); order sorts by group, then score."""
    B = W.shape[0]; G = starts.shape[0] - 1
    out = np.empty(B)
    for b in nb.prange(B):
        tot = 0.0; totw = 0.0
        for gi in range(G):
            i = starts[gi]; e = starts[gi + 1]
            below = 0.0; num = 0.0; wp_ = 0.0; wn_ = 0.0
            while i < e:
                j = i; tp = 0.0; tn = 0.0
                while j < e and s[order[j]] == s[order[i]]:
                    k = order[j]; ww = float(W[b, lidx[k]])
                    if y[k] > 0.5:
                        tp += ww
                    else:
                        tn += ww
                    j += 1
                num += tp * (below + 0.5 * tn); below += tn; wp_ += tp; wn_ += tn
                i = j
            if wp_ > 0 and wn_ > 0:
                gw = wp_ + wn_
                tot += gw * num / (wp_ * wn_); totw += gw
        out[b] = tot / totw if totw > 0 else np.nan
    return out


@nb.njit
def group_auc(order, starts, s, y):
    """Unweighted AUC (ties 1/2) inside each group; NaN for a group without both classes (SH74)."""
    G = starts.shape[0] - 1; out = np.empty(G)
    for gi in range(G):
        i = starts[gi]; e = starts[gi + 1]
        below = 0.0; num = 0.0; np_ = 0.0; nn_ = 0.0
        while i < e:
            j = i; tp = 0.0; tn = 0.0
            while j < e and s[order[j]] == s[order[i]]:
                if y[order[j]] > 0.5:
                    tp += 1.0
                else:
                    tn += 1.0
                j += 1
            num += tp * (below + 0.5 * tn); below += tn; np_ += tp; nn_ += tn
            i = j
        out[gi] = num / (np_ * nn_) if np_ > 0 and nn_ > 0 else np.nan
    return out


@nb.njit(parallel=True)
def auc_b2(order, s, y, lidx, qidx, W, WQ):
    """Weighted AUC per draw with learner x item weights (SH6 two-way bootstrap)."""
    out = np.empty(W.shape[0])
    for b in nb.prange(W.shape[0]):
        w = np.empty(lidx.shape[0])
        for k in range(lidx.shape[0]):
            w[k] = float(W[b, lidx[k]]) * float(WQ[b, qidx[k]])
        out[b] = wauc(order, s, y, w)
    return out


# ================================================================ manifest
def rel_path(mid, ds, k, q="70", sel=None):
    """Registered location of the test predictions of model id `mid` (same patterns as p5_compare.Bench.files for the
    registered ids; append 4 sections 2.x and append 5a for the new experiments); None if the id has no registered pattern."""
    arm = "gt"
    if "|" in mid:
        a, mid = mid.split("|", 1); arm = {"S": "std", "PG": "pg"}[a]
    d = ds + {"gt": f"_gt{q}", "std": "", "pg": f"_pg{q}u"}[arm]
    R, f = "ours_results", f"test_fold{k}.npy"
    parts = mid.split(":"); name = parts[0]; v = parts[1] if len(parts) > 1 else ""
    if name == "probe":
        if v == "":
            return f"{R}/strict/{ds}_question_s_full_{f}" if arm == "std" else f"{R}/gt/{d}_question_s_full_{f}"
        if v in PROBE_TAGS:
            dd, tag = PROBE_TAGS[v]
            return f"{R}/p5/{dd}/{d}_question_{tag}_{f}"
        if v in ("tuned", "tuned_mtrans"):
            if not sel or ds not in sel.get("probe", {}):
                return None
            D, C = sel["probe"][ds]
            if v == "tuned":
                return f"{R}/p5/probe_tune/{d}_question_p5tune_d{D}_c{C}_{f}"
            if (D, C) == ("8", "0.7"):                     # append 4 section 2.9: default configuration -> S5 -trans reused
                return f"{R}/p5/ablation/{d}_question_p5_mtrans_{f}"
            return f"{R}/p5/ablation_tuned/{d}_question_p5_mtrans_d{D}_c{C}_{f}"
        if v == "pop_only":
            return f"{R}/gt/{d}_question_pop_only_{f}"
        return None
    if name in SEQ9:
        if v == "":
            return f"{R}/gt/plugin_pred/{d}_{name}_none_{f}"
        if v in ("s1", "s2"):
            return f"{R}/gt/plugin_pred/{d}_{name}_none_{v}_{f}"
        if v == "tuned" and name in BB and sel and ds in sel.get(name, {}):
            lr, do = sel[name][ds]
            return f"{R}/p5/tune/plugin_pred/{d}_{name}_none_p5tune_lr{lr}_do{do}_{f}"
        return None
    if name == "bestlrplus":
        if v in ("", "s1", "s2"):
            return f"{R}/gt_bestlr/{d}_question_bestlrplus_{f}"
        return f"{R}/p5/factorial/{d}_question_p5x_lr_blr_full_{f}" if v == "full" else None
    if name == "iekt":
        if v == "":
            return f"{R}/p5/iekt_pg/plugin_pred/{d}_iekt_none_p5_{f}" if arm == "pg" else f"{R}/p5/iekt/plugin_pred/{d}_iekt_none_p5_{f}"
        return f"{R}/p5/iekt_seeds/plugin_pred/{d}_iekt_none_p5_{v}_{f}" if v in ("s1", "s2") else None
    if name == "plug":
        w = parts[2] if len(parts) > 2 else ""
        if w == "":
            return f"{R}/p5/plugin/plugin_pred/{d}_{v}_pop_mlp_p5_{f}"
        return f"{R}/p5/plugin_seeds/plugin_pred/{d}_{v}_pop_mlp_p5_{w}_{f}" if w in ("s1", "s2") else None
    if name == "plugneu":
        return f"{R}/p5/plugin_neu/plugin_pred/{d}_{v}_pop_mlp_p5neu_{f}"
    if name == "x":
        return f"{R}/p5/factorial/{d}_question_p5x_{v}_{f}"
    if name == "rt":
        if v in ("table", "flags"):
            return f"{R}/p5/rt/{d}_rt_{v}_{f}"
        return f"{R}/p5/rt/{d}_rt_mix_{parts[2]}_{f}" if v == "mix" else None
    if name == "finer":
        return f"{R}/p5/finer/finer_pred/{d}_finer_fixed_oof_{f}"
    return None


def cutoff_applies(mid, ds, q):
    """Inputs declared complete at the stamp of append 4 (section 0: main, S3, S5, S1, S2, S4) on the 8 main benchmarks."""
    if ds not in DS8 or str(q) != "70" or mid.startswith("PG|"):
        return False
    if mid in ("valid:probe", "valid:akt", "valid:simplekt"):
        return True                                        # stage-1 validation predictions read by the registered selector
    base = mid.split("|")[-1]; parts = base.split(":"); v = parts[1] if len(parts) > 1 else ""
    if parts[0] == "probe":
        return v in ("", "s1", "s2", "tuned", "pop_only") or v in ABL
    if parts[0] in SEQ9:
        return v in ("", "s1", "s2", "tuned")
    if parts[0] == "iekt":
        return v == "" and "|" not in mid or mid.startswith("S|")
    return parts[0] in ("bestlrplus", "plug", "x")


def repro_batch(mid):
    base = mid.split("|")[-1]; parts = base.split(":")
    if parts[0] == "plug":
        return "plug"
    if (parts[0] in BB and len(parts) > 1 and parts[1] == "tuned") or mid in ("valid:akt", "valid:simplekt"):
        return "tune"
    if parts[0] == "iekt" and len(parts) == 1:
        return "iekt"
    return None


def derive_selection(kit, q="70"):
    """Selected tuning configurations = the configuration that has stage-2 files (folds 1-4); from file names only."""
    R = Path(kit) / "ours_results" / "p5"; sel = {"probe": {}, "akt": {}, "simplekt": {}}; notes = []
    for ds in DS8:
        d = f"{ds}_gt{q}"; cfg = set()
        for p in sorted((R / "probe_tune").glob(f"{d}_question_p5tune_d*_c*_test_fold1.npy")):
            m = re.match(rf"{re.escape(d)}_question_p5tune_d(\d+)_c([0-9.]+)_test_fold1\.npy$", p.name)
            if m and all((R / "probe_tune" / f"{d}_question_p5tune_d{m[1]}_c{m[2]}_test_fold{k}.npy").exists() for k in (2, 3, 4)):
                cfg.add((m[1], m[2]))
        if len(cfg) == 1:
            sel["probe"][ds] = cfg.pop()
        else:
            notes.append(f"{ds} probe: {len(cfg)} configurations with stage-2 files")
        for mo in BB:
            cfg = set()
            for p in sorted((R / "tune" / "plugin_pred").glob(f"{d}_{mo}_none_p5tune_lr*_do*_test_fold1.npy")):
                m = re.match(rf"{re.escape(d)}_{mo}_none_p5tune_lr([0-9.e-]+)_do(def|[0-9.]+)_test_fold1\.npy$", p.name)
                if m and all((R / "tune" / "plugin_pred" / f"{d}_{mo}_none_p5tune_lr{m[1]}_do{m[2]}_test_fold{k}.npy").exists()
                             for k in (2, 3, 4)):
                    cfg.add((m[1], m[2]))
            if len(cfg) == 1:
                sel[mo][ds] = cfg.pop()
            else:
                notes.append(f"{ds} {mo}: {len(cfg)} configurations with stage-2 files")
    for ds, c in sel["probe"].items():
        if SH39_PROBE.get(ds) and tuple(c) != SH39_PROBE[ds]:
            notes.append(f"{ds} probe: stage-2 configuration {c} differs from the list stamped in append 4 section 6 {SH39_PROBE[ds]}")
    return sel, notes


SETS = {
    # registered inputs (cut-off applies on the 8 main benchmarks)
    "main": (DS8, ["probe"] + OPP + [f"probe:{v}" for v in ABL] + ["probe:tuned", "akt:tuned", "simplekt:tuned", "bestlrplus:full"]),
    "n1": (DS8, ["probe"] + OPP + [f"plug:{m}" for m in BB] + [f"plug:{m}:{s}" for m in BB for s in ("s1", "s2")]
           + [f"{m}:{s}" for m in BB for s in ("s1", "s2")] + [f"S|plug:{m}" for m in BB] + [f"S|{m}" for m in BB]
           + ["akt:tuned", "simplekt:tuned", "probe:pop_only"]),
    "x2x2": (DS8, [f"x:{c}" for c in CELLS] + ["bestlrplus"]),
    "strata": (DS8, ["probe", "probe:mtrans"] + OPP),
    "within": (DS8, ["probe", "probe:mtrans"] + OPP),
    "calib": (DS8, ["probe"] + OPP + ["S|probe"] + [f"S|{m}" for m in SEQ9 + ["iekt", "bestlrplus"]]),
    "seeds": (DS8, ["probe", "probe:s1", "probe:s2"] + OPP + [f"{m}:{s}" for m in SEQ9 + ["iekt"] for s in ("s1", "s2")]),
    "s8": (S8_DS, ["probe", "probe:mtrans"] + S8_OPP),
    # new experiments (append 4 section 2, append 5a); their manifests are written when they are complete
    "m8": (DS8, ["probe", "probe:nots"] + OPP),
    "kc": (DS8, ["probe", "probe:kc1", "probe:nots"] + OPP),
    "x18": (DS8, ["probe", "probe:m16", "probe:mtrans"] + OPP),
    "sh34": (DS8, ["probe", "probe:k1"]),
    "sh15": (DS8, ["probe", "probe:mr"]),
    "sh68": (DS8, ["probe"] + BB + [f"plug:{m}" for m in BB] + ["rt:table"] + [f"rt:mix:{m}" for m in BB] + ["rt:flags"]),
    "c17": (DS8, ["probe", "probe:c17", "probe:mtrans"] + OPP),
    "n7": (DS8, ["probe", "probe:n7"] + OPP + [f"plug:{m}" for m in BB] + [f"plugneu:{m}" for m in BB]),
    "sh39": (DS8, ["probe", "probe:tuned", "probe:tuned_mtrans"] + OPP + ["akt:tuned", "simplekt:tuned", "bestlrplus:full"]),
    "finer": (DS8, ["probe", "finer"]),
    "strict": (DS8, ["probe", "probe:tuned"] + OPP + ["akt:tuned", "simplekt:tuned", "bestlrplus:full"]),
    "sh4": (DS8, ["PG|probe"] + [f"PG|{m}" for m in OPP]),
    "sh48": (DS8, ["probe"] + [f"probe:{v}" for v in ABL] + ["probe:s1", "probe:s2", "probe:tuned", "probe:ref"]),
    "sh64": (DS8, []),
}


def build_manifest(kit, set_name, out, q="70", extra=None, cutoff=CUTOFF):
    """Hash-only listing (no file is parsed): path, size, mtime, SHA-256 of every input of one set; stops (exit 3) when a formal
    input is newer than the cut-off, lies in a reproduction directory or is newer than the start of its reproduction batch."""
    kit = Path(kit); dss, ids = SETS[set_name]
    sel, sel_notes = derive_selection(kit, q)
    entries, missing, stop = [], [], []
    cut = epoch_of(cutoff)

    def add(mid, ds, k, rel, kind="pred"):
        p = kit / rel
        if not p.is_file():
            missing.append({"id": mid, "ds": ds, "fold": k, "path": rel}); return
        st = p.stat(); ca = cutoff_applies(mid, ds, q) and kind in ("pred", "valid")
        e = {"id": mid, "ds": ds, "fold": k, "q": str(q), "kind": kind, "path": rel, "size": st.st_size, "mtime": iso(st.st_mtime),
             "mtime_epoch": st.st_mtime, "sha256": sha256_file(p), "cutoff_applies": ca}
        if "/repro" in "/" + rel.replace(os.sep, "/"):  # Normalize the host separator for SH80 in this public copy.
            stop.append(f"{rel}: reproduction directory (SH80)")
        if ca and st.st_mtime > cut:
            stop.append(f"{rel}: modified {e['mtime']}, later than the cut-off {cutoff} (cross-check M-2)")
        rb = repro_batch(mid)
        if ca and rb and st.st_mtime >= epoch_of(REPRO_START[rb]):
            stop.append(f"{rel}: modified after the start of the reproduction batch {rb} ({REPRO_START[rb]})")
        entries.append(e)

    for ds in dss:
        for mid in ids:
            for k in range(5):
                rel = rel_path(mid, ds, k, q, sel)
                if rel is None:
                    missing.append({"id": mid, "ds": ds, "fold": k, "path": None})
                else:
                    add(mid, ds, k, rel, "aux" if mid == "rt:flags" else "pred")
    if set_name == "sh64":                                 # fold-0 validation predictions read by the registered selector
        R = "ours_results/p5"
        for ds in DS8:
            d = f"{ds}_gt{q}"
            for p in sorted((kit / R / "probe_tune").glob(f"{d}_question_p5tune_d*_c*_valid_fold0.npy")):
                add("valid:probe", ds, 0, str(p.relative_to(kit)), "valid")
            for mo in BB:
                for p in sorted((kit / R / "tune" / "plugin_pred").glob(f"{d}_{mo}_none_p5tune_lr*_do*_valid_fold0.npy")):
                    add(f"valid:{mo}", ds, 0, str(p.relative_to(kit)), "valid")
        sp = kit / R / "analysis" / "tune_selection.json"
        if sp.is_file():
            add("tune_selection", "*", None, str(sp.relative_to(kit)), "aux")
    for x in (extra or []):                                # explicitly listed files (e.g. strict tuning, PG, pairing, masks)
        add(x["id"], x["ds"], x.get("fold"), x["path"], x.get("kind", "pred"))
    if any("differs from the list stamped" in n for n in sel_notes):
        stop.append("selection from the stage-2 files differs from append 4 section 6")
    man = {"kind": "p5_ext_manifest", "set": set_name, "q": str(q), "created": iso(datetime.datetime.now().timestamp()),
           "host": socket.gethostname(), "job": os.environ.get("SLURM_JOB_ID", "-"), "cutoff": cutoff,
           "script_sha256": sha256_file(__file__), "p5_compare_sha256": P5_COMPARE_SHA256, "selection_from_stage2_files": sel,
           "selection_notes": sel_notes, "entries": entries, "missing": missing, "stop": stop,
           "latest_formal_mtime": max([e["mtime"] for e in entries if e["cutoff_applies"]], default=None)}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(man, open(out, "w"), indent=1)
    print(f"manifest {set_name}: {len(entries)} files, {len(missing)} missing, {len(stop)} stop conditions -> {out}")
    if stop:
        for s in stop[:20]:
            print("STOP:", s)
        raise SystemExit(3)
    return man


# ================================================================ data access
class XBench(P.Bench):
    """p5_compare.Bench whose prediction files come from a manifest and are read once with a size and SHA-256 check."""

    def __init__(self, kit, ds, q, B, entries, freeze=None, sel=None):
        self.verified = []
        P.Bench.__init__(self, kit, ds, q, B, self.verified)
        self.ent = {}
        for e in entries:
            if e["ds"] != ds or str(e.get("q", "70")) != str(q) or e.get("kind", "pred") not in ("pred", "aux"):
                continue
            if freeze is not None and e["mtime_epoch"] >= freeze:
                continue                                    # registered FREEZE_BEFORE semantics (replay only)
            self.ent[(e["id"], None if e.get("fold") is None else int(e["fold"]))] = e
        self.sel = sel or {}
        self.pv, self.sub, self.lif, self.rof, self.pof, self.evc = {}, {}, {}, {}, {}, {}
        self._tcols = None; self._train = None

    def view(self, exclude):
        """Same benchmark and caches, with the cells in `exclude` ((id, ds, fold)) treated as missing (SH107)."""
        import copy
        v = copy.copy(self)
        v.ent = {key: e for key, e in self.ent.items() if (key[0], self.ds, key[1]) not in exclude}
        return v

    # ---------------------------------------------------------------- reading
    def read_verified(self, e):
        p = self.kit / e["path"]; b = p.read_bytes()
        if len(b) != e["size"] or sha256_bytes(b) != e["sha256"]:
            raise SystemExit(f"{self.ds}: {e['path']}: size or SHA-256 differs from the manifest; nothing more is read")
        self.verified.append({"file": e["path"], "id": e["id"], "fold": e["fold"], "size": e["size"], "mtime": e["mtime"],
                              "sha256": e["sha256"]})
        return b

    def load_entry(self, e):
        """Steps of p5_compare.Bench.load on the verified bytes; returns the predictions of the fold's post-T events."""
        key = (e["id"], int(e["fold"]))
        if key in self.pv:
            return self.pv[key]
        A = np.load(io.BytesIO(self.read_verified(e)), allow_pickle=False); fold = int(e["fold"])
        ro, po = A[0].astype(np.int64), A[1].astype(np.int64)
        t = np.array([self.Tt[r][p_] for r, p_ in zip(ro, po)]); mk = t >= self.T
        ro, po, p, y = ro[mk], po[mk], A[2][mk].astype(np.float64), A[3][mk].astype(np.float64)
        k = ro * 1000 + po; o = np.argsort(k, kind="mergesort"); ro, po, p, y, k = ro[o], po[o], p[o], y[o], k[o]
        yy = np.array([self.Yt[r][p_] for r, p_ in zip(ro, po)], np.float64)
        if not (yy == y).all():
            raise SystemExit(f"{self.ds} fold {fold}: {e['path']}: labels differ from the test file")
        r0 = self.ref.setdefault(fold, (k, y, e["path"]))
        if len(k) != len(r0[0]) or not (k == r0[0]).all() or not (y == r0[1]).all():
            raise SystemExit(f"{self.ds} fold {fold}: {e['path']} scores other events or labels than {r0[2]}")
        if fold not in self.lif:
            self.lif[fold], self.rof[fold], self.pof[fold] = self.lrow[ro], ro, po
        self.pv[key] = p
        return p

    def load_aligned(self, e):
        """Auxiliary per-event array (e.g. rt flags, SH26 mask) aligned with the fold's post-T keys (rows 0, 1 = row, position)."""
        A = np.load(io.BytesIO(self.read_verified(e)), allow_pickle=False); fold = int(e["fold"])
        ro, po = A[0].astype(np.int64), A[1].astype(np.int64)
        t = np.array([self.Tt[r][p_] for r, p_ in zip(ro, po)]); mk = t >= self.T
        A = A[:, mk]; k = ro[mk] * 1000 + po[mk]; o = np.argsort(k, kind="mergesort"); A, k = A[:, o], k[o]
        if fold not in self.ref or len(k) != len(self.ref[fold][0]) or not (k == self.ref[fold][0]).all():
            raise SystemExit(f"{self.ds} fold {fold}: {e['path']}: keys differ from the prediction files")
        return A

    def files(self, spec, fold):
        """For the registered an_s2 (which opens the two files itself): verified paths."""
        out = []
        for i in self.ids_of(spec):
            e = self.ent.get((i, fold))
            if e is None:
                return []
            self.read_verified(e); out.append(self.kit / e["path"])
        return out

    # ---------------------------------------------------------------- models
    def ids_of(self, spec):
        if isinstance(spec, str):
            return [spec]
        if isinstance(spec, list):
            return spec
        name, arm, var = spec
        pre = {"gt": "", "std": "S|"}[arm]
        if var == "seeds":
            if name == "bestlrplus":
                return [pre + name]
            if name == "probe" or name in SEQ9 or name == "iekt" or name.startswith("plug:"):
                return [pre + name] + [f"{pre}{name}:s{s}" for s in (1, 2)]
            raise ValueError(spec)
        if var in (None, "s0"):
            return [pre + name]
        if var.startswith("abl:"):
            return [f"{pre}probe:{var[4:]}"]
        if var == "tune:full":
            return [f"{pre}bestlrplus:full"]
        if var.startswith("tune:"):
            a, b = var[5:].split("/")
            want = self.sel.get(name, {}).get(self.ds)
            if want is not None and tuple(want) != (a, b):
                raise SystemExit(f"{self.ds} {name}: tuned setting {a}/{b} of the selection file differs from the stage-2 files {want}")
            return [f"{pre}{name}:tuned"]
        raise ValueError(spec)

    def exists(self, i, k):
        if i.startswith("mix:"):
            a, b = i[4:].split("+")
            return self.exists(a, k) and self.exists(b, k)
        return (i, k) in self.ent

    def pvec(self, i, k):
        if i.startswith("mix:"):                            # fixed 50/50 mixture of two models (SH52)
            a, b = i[4:].split("+")
            return 0.5 * self.pvec(a, k) + 0.5 * self.pvec(b, k)
        return self.load_entry(self.ent[(i, k)])

    def rep(self, i, k, subset=None):
        key = (i, k, subset.name if subset is not None else None)
        if key in self.sub:
            return self.sub[key]
        p = self.pvec(i, k); y = self.ref[k][1]; li = self.lif[k]
        if subset is not None:
            m = subset.mask[k]; p, y, li = p[m], y[m], li[m]
        if len(p) == 0:
            x = {"pt": np.nan, "bv": np.full(self.B, np.nan), "n": 0}
        else:
            o2 = np.argsort(p, kind="mergesort")
            x = {"pt": 100 * wauc(o2, p, y, np.ones(len(y))), "bv": 100 * P.auc_b(o2, p, y, li, self.W), "n": int(len(y))}
        self.sub[key] = x
        return x

    def model(self, spec, subset=None):
        ids = self.ids_of(spec); folds = {}
        for k in range(5):
            if all(self.exists(i, k) for i in ids):
                folds[k] = [self.rep(i, k, subset) for i in ids]
        return {"ids": ids, "folds": folds, "complete": len(folds) == 5,
                "pt": float(np.mean([np.mean([r["pt"] for r in v]) for v in folds.values()])) if folds else None}

    # ---------------------------------------------------------------- events and training statistics (label-free)
    def test_cols(self):
        if self._tcols is None:
            src = self.kit / "ours_data" / ("assist2009_asof" if self.ds == "assist2009" else self.ds)
            te = pd.read_csv(src / "test_sequences_quelevel.csv", usecols=["uid", "questions", "concepts"])
            self._tcols = ([np.array([int(v) for v in s.split(",")]) for s in te["questions"].astype(str)],
                           [s.split(",") for s in te["concepts"].astype(str)])
        return self._tcols

    def events(self, k):
        """Attributes of fold k's post-T events (needs one loaded prediction file of the fold)."""
        if k in self.evc:
            return self.evc[k]
        Q, C = self.test_cols(); ro, po = self.rof[k], self.pof[k]
        q = np.array([Q[r][p_] for r, p_ in zip(ro, po)], np.int64)
        qp = np.array([Q[r][p_ - 1] if p_ >= 1 else -1 for r, p_ in zip(ro, po)], np.int64)
        kc = [C[r][p_] for r, p_ in zip(ro, po)]; kcp = [C[r][p_ - 1] if p_ >= 1 else "" for r, p_ in zip(ro, po)]
        t = np.array([self.Tt[r][p_] for r, p_ in zip(ro, po)])
        ev = {"q": q, "qprev": qp, "kc": kc, "kcprev": kcp, "t": t, "li": self.lif[k], "y": self.ref[k][1]}
        self.evc[k] = ev
        return ev

    def train(self):
        if self._train is None:
            self._train = TrainStats(self.kit, self.ds, self.q)
        return self._train


class Subset:
    def __init__(self, name, mask):
        self.name, self.mask = name, mask


MANIFEST = {"kit": None, "entries": [], "read": []}


def eligibility_exclusions():
    """SH107: cells marked ineligible (scoring-trace audit) in the version-hashed table, aux id 'eligibility' (ds '*'):
    {"version": ..., "cells": [{"id", "ds", "fold" (null = all folds), "eligible": false, "reason"}]}."""
    b = aux_bytes("eligibility")
    if b is None:
        return None, None
    js = json.loads(b); ex = set()
    for c in js.get("cells", []):
        if c.get("eligible", True):
            continue
        for k in (range(5) if c.get("fold") is None else [int(c["fold"])]):
            ex.add((c["id"], c["ds"], k))
    return ex, js.get("version")


def aux_bytes(aux_id):
    """Verified bytes of a benchmark-independent auxiliary input of the manifest (ds '*'), e.g. the dispatcher output."""
    for e in MANIFEST["entries"]:
        if e["id"] == aux_id and e["ds"] == "*":
            b = (Path(MANIFEST["kit"]) / e["path"]).read_bytes()
            if len(b) != e["size"] or sha256_bytes(b) != e["sha256"]:
                raise SystemExit(f"{e['path']}: size or SHA-256 differs from the manifest")
            MANIFEST["read"].append({"file": e["path"], "id": aux_id, "fold": None, "size": e["size"], "mtime": e["mtime"],
                                     "sha256": e["sha256"]})
            return b
    return None


class TrainStats:
    """Item and adjacent-pair counts of each fold's training rows (G arm, folds != k); questions only, no labels."""

    def __init__(self, kit, ds, q):
        tv = pd.read_csv(Path(kit) / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "train_valid_sequences_quelevel.csv",
                         usecols=["fold", "uid", "questions"])
        self.fold = tv["fold"].to_numpy(); self.uid = tv["uid"].to_numpy()
        self.Q = [np.array([int(v) for v in s.split(",")]) for s in tv["questions"].astype(str)]
        self.cache = {}

    def counts(self, k):
        if k in self.cache:
            return self.cache[k]
        items, pairs = [], []
        for f, qq in zip(self.fold, self.Q):
            if f == k:
                continue
            v = qq[qq >= 0]; items.append(v)
            if len(v) > 1:
                pairs.append(v[:-1] * 10_000_000 + v[1:])
        iu, ic = np.unique(np.concatenate(items) if items else np.zeros(0, np.int64), return_counts=True)
        pu, pc = np.unique(np.concatenate(pairs) if pairs else np.zeros(0, np.int64), return_counts=True)
        self.cache[k] = (dict(zip(iu.tolist(), ic.tolist())), dict(zip(pu.tolist(), pc.tolist())))
        return self.cache[k]


# ================================================================ comparisons on XBench
def fixed_pair(a, b):
    """Fixed version of a - b over the five folds; None unless both models have all five folds (fix 10: p = 1)."""
    if not (a["complete"] and b["complete"]):
        return None
    da = np.stack([np.mean(np.stack([r["bv"] for r in a["folds"][k]]), axis=0) for k in range(5)])
    db = np.stack([np.mean(np.stack([r["bv"] for r in b["folds"][k]]), axis=0) for k in range(5)])
    pa = np.array([np.mean([r["pt"] for r in a["folds"][k]]) for k in range(5)])
    pb = np.array([np.mean([r["pt"] for r in b["folds"][k]]) for k in range(5)])
    return float((pa - pb).mean()), (da - db).mean(axis=0)


def two_pair(xb, a, b, ka, kb, share=False):
    """Registered two-level version (Bench.boot, same keys and streams as p5_compare.Bench.contrast); needs all five folds."""
    if not (a["complete"] and b["complete"]):
        return None
    fl = [0, 1, 2, 3, 4]; pick = None
    if share:
        rs = np.random.default_rng([2026, 5, xb.idx, zlib.crc32((ka + "|" + kb).encode())])
        pick = rs.integers(0, 1 << 30, size=(xb.B, len(fl)))
    da = xb.boot(a, ka, fl, pick); db = xb.boot(b, kb, fl, pick)
    pa = np.mean([np.mean([r["pt"] for r in a["folds"][f]]) for f in fl])
    pb = np.mean([np.mean([r["pt"] for r in b["folds"][f]]) for f in fl])
    return float(pa - pb), da - db


def compare(xb, a_spec, b_spec, direction, name=None, subset=None, ka=None, kb=None, share=False, bounds=()):
    """Component a - b with the fixed and the two-level versions (fix 22)."""
    a, b = xb.model(a_spec, subset), xb.model(b_spec, subset)
    fx = fixed_pair(a, b); tw = two_pair(xb, a, b, ka or f"x:{a_spec}", kb or f"x:{b_spec}", share)
    c = comp(name or f"{a_spec}-{b_spec}", summ(*fx, xb.B, bounds) if fx else None, summ(*tw, xb.B, bounds) if tw else None,
             direction)
    c["a_auc"], c["b_auc"] = a["pt"], b["pt"]
    return c


def iut_x(xb, a_spec, opp, label="x", subset=None, bounds_level=None):
    """a against each opponent (dict name -> spec): c* (highest point AUC among complete opponents, registered order for ties),
    second, max-p opponent, IUT item (fix 10: any missing opponent -> p = 1), simultaneous band of the lead over the strongest
    opponent (fix 8: Bonferroni over the K opponents, minimum of the endpoints) and the SH28 lower bound at 0.05/8."""
    a = xb.model(a_spec, subset)
    comps, res = [], {"a": str(a_spec), "a_auc": a["pt"], "a_complete": a["complete"], "opponents": {}}
    for name, spec in opp.items():
        m = xb.model(spec, subset)
        fx = fixed_pair(a, m); tw = two_pair(xb, a, m, f"{label}:probe", f"{label}:{name}")
        c = comp(name, summ(*fx, xb.B) if fx else None, summ(*tw, xb.B) if tw else None, "pos")
        c["auc"], c["opp_complete"] = m["pt"], m["complete"]
        comps.append(c); res["opponents"][name] = c
    full = {k: v for k, v in res["opponents"].items() if v["opp_complete"] and v["auc"] is not None and np.isfinite(v["auc"])}
    star = max(full, key=lambda k: full[k]["auc"]) if full else None
    res["strongest"] = star
    res["second"] = sorted(full, key=lambda k: -full[k]["auc"])[1] if len(full) > 1 else None
    it = item_max(comps, "iut")
    it["complete"] = bool(a["complete"] and comps and all(c["opp_complete"] for c in comps) and star is not None)
    res["item"] = it; res["complete"] = it["complete"]
    res["lead"] = res["opponents"][star]["D"] if star else None
    if it["complete"]:
        maxp = max(comps, key=lambda c: (1.0 if c["p"]["fixed_drop"] is None else c["p"]["fixed_drop"], -list(opp).index(c["name"])))
        res["max_p_opponent"] = maxp["name"]
        K = len(comps); lo, hi, lo8 = {}, {}, {}
        for tr in ("drop", "unfav"):
            ls = [os_bound(c["fixed"]["_d"], ALPHA / (2 * K), "lower")[tr] for c in comps]
            us = [os_bound(c["fixed"]["_d"], ALPHA / (2 * K), "upper")[tr] for c in comps]
            l8 = [os_bound(c["fixed"]["_d"], ALPHA / (bounds_level or 8), "lower")[tr] for c in comps]
            lo[tr] = None if any(x is None for x in ls) else min(ls)
            hi[tr] = None if any(x is None for x in us) else min(us)
            lo8[tr] = None if any(x is None for x in l8) else min(l8)
        res["lead_band_simultaneous"] = {"level": f"two-sided 0.05, Bonferroni over {K} opponents", "lower": lo, "upper": hi}
        res["lead_lower_sh28"] = {"level": f"one-sided 0.05/{bounds_level or 8}", "lower": lo8}
    return res


def iut_family(xbs, a_spec, panel, label="x", provenance="reused", exploratory=False, subset_of=None):
    """IUT on every benchmark, Holm over the benchmarks; median lead as registered (incomplete -> 0)."""
    per, items = {}, {}
    for ds, xb in xbs.items():
        sub = subset_of(xb) if subset_of else None
        r = iut_x(xb, a_spec(ds) if callable(a_spec) else a_spec, {n: n if isinstance(n, str) else n for n in panel(ds)}
                  if not isinstance(panel(ds), dict) else panel(ds), label, sub)
        per[ds] = r; items[ds] = r["item"]
    fam = family(items, provenance=provenance, exploratory=exploratory, n_total=len(xbs), label=label)
    leads = [(r["lead"] if r["complete"] and r["lead"] is not None else 0.0) for r in per.values()]
    fam["median_lead"] = float(np.median(leads)) if leads else None
    fam["strongest"] = {ds: r["strongest"] for ds, r in per.items()}
    return {"benchmarks": per, "family": fam}


def pair_family(xbs, a_spec, b_spec, direction, label, provenance="reused", exploratory=False, subset_of=None, bounds=()):
    per, items = {}, {}
    for ds, xb in xbs.items():
        sub = subset_of(xb) if subset_of else None
        a = a_spec(ds) if callable(a_spec) else a_spec; b = b_spec(ds) if callable(b_spec) else b_spec
        c = compare(xb, a, b, direction, f"{a}-{b}", sub, bounds=bounds)
        per[ds] = c; items[ds] = item_max([c], label)
    fam = family(items, provenance=provenance, exploratory=exploratory, n_total=len(xbs), label=label)
    if direction == "two":                                 # claim map: "improves" needs a significant and positive difference
        fam["robust_fixed_positive"] = [ds for ds in fam["robust_fixed"] if per[ds]["D"] is not None and per[ds]["D"] > 0]
        fam["robust_fixed_negative"] = [ds for ds in fam["robust_fixed"] if per[ds]["D"] is not None and per[ds]["D"] < 0]
    return {"benchmarks": per, "family": fam}


def joint_family(per_items, label, provenance="reused", exploratory=False, n_total=None):
    return family(per_items, provenance=provenance, exploratory=exploratory, n_total=n_total or len(per_items), label=label)


# ================================================================ registered summaries reused in process
def registered(xbs, analysis, main_json=None, sel_json=None, s5_json=None, tuned_json=None):
    """The registered p5_compare analysis on the verified inputs (identical procedure; used side by side, fix 22, and for fix 12)."""
    if analysis in ("main", "s8"):
        return P.an_main(xbs)
    if analysis == "s5":
        return P.an_s5(xbs)
    if analysis == "s1":
        return P.an_s1(xbs)
    if analysis == "s2":
        return P.an_s2(xbs)
    if analysis == "tuned":
        return P.an_tuned(xbs, main_json, sel_json)
    if analysis == "s4":
        return P.an_s4(xbs, main_json)
    if analysis in ("s6", "s7"):
        return {"s6": P.an_s6, "s7": P.an_s7}[analysis](xbs)
    raise ValueError(analysis)


def sel_json_from(sel, q="70"):
    """tune_selection.json format of the registered selector (settings only) from the stage-2 file names."""
    out = {}
    for ds in DS8:
        if ds in sel.get("probe", {}):
            out[f"{ds}_gt{q}|probe"] = {"setting": list(sel["probe"][ds])}
        for m in BB:
            if ds in sel.get(m, {}):
                out[f"{ds}_gt{q}|{m}"] = {"setting": list(sel[m][ds])}
    return out


# ================================================================ analyses
def panel_all(ds):
    return OPP


def panel_unread(ds):
    return sorted(UNREAD_ALL) + (["bestlrplus"] if ds in UNREAD_BLR else [])


def panel_deep(ds):
    return DEEP


def panel_deep_unread(ds):
    return sorted(UNREAD_ALL)


PANELS = {"all_cells": panel_all, "unread_cells": panel_unread, "deep_only": panel_deep, "deep_only_unread": panel_deep_unread}


def source_table(prov):
    """Fix 11: 8 x 11 source table (37 cells read in v1, 51 unread at registration) with the provenance notes of append 5."""
    rows = {}
    for ds in DS8:
        rows[ds] = {}
        for m in OPP:
            unread = (m in UNREAD_ALL) or (m == "bestlrplus" and ds in UNREAD_BLR)
            rows[ds][m] = "unread_at_registration" if unread else "read_in_v1"
    n_read = sum(v == "read_in_v1" for r in rows.values() for v in r.values())
    return {"cells": rows, "n_read_v1": n_read, "n_unread": len(DS8) * len(OPP) - n_read, "notes": prov.get("notes", []),
            "unread_version_valid": prov.get("unread_version_valid", True)}


DEFAULT_PROV = {
    "unread_version_valid": True,
    "notes": [],  # historical access narrative is kept in the private record only
    "exploratory_families": ["n7.plugin_title_seven_rates", "n7.neutral_head"],
}


def a3_fixed(xbs, reg_main, selj):
    """A3 as registered (tuned probe; the two strongest default opponents of each version replaced by their S3 / full-grid
    versions, others default; p5_compare.tuned_vars), fixed and two-level versions with fix 10."""
    a3 = {}
    for label, names in (("all_cells", OPP), ("deep_only", DEEP)):
        per, items, leads = {}, {}, []
        for ds, xb in xbs.items():
            base = reg_main[label]["benchmarks"][ds]
            top2 = [m for m in (base["strongest"], base["second"]) if m]
            pv, ov, notes = P.tuned_vars(ds, top2, selj) if f"{ds}_gt70|probe" in selj else (None, {}, {"probe": "no selection"})
            if pv is None:
                per[ds] = {"complete": False, "notes": notes}
                items[ds] = {"p": {v: None for v in VERS}, "cp": {v: [1, 1] for v in VERS}, "complete": False, "D_ok": False}
                leads.append(0.0); continue
            r = iut_x(xb, ("probe", "gt", pv), {n: (n, "gt", ov.get(n, "s0")) for n in names}, f"tuned:{label}")
            r["tuned"] = {"probe": pv, "opponents": ov, "notes": notes, "top2_default": top2}
            per[ds] = r; items[ds] = r["item"]
            leads.append(r["lead"] if r["complete"] and r["lead"] is not None else 0.0)
        fam = family(items, n_total=8, label=f"A3 recomputation {label}"); fam["median_lead"] = float(np.median(leads))
        a3[label] = {"benchmarks": per, "family": fam}
    return a3


def verifiable(xbs, reg_main, selj):
    """SH107: A1 (all, deep), A2 and A3 recomputed with the ineligible cells of the eligibility table treated as missing
    (p = 1, the family keeps its eight places, median counts 0); the signed results stay as they are."""
    ex, ver = eligibility_exclusions()
    if ex is None:
        return "not computed: no eligibility table (aux id 'eligibility') in the manifest"
    vx = {ds: xb.view(ex) for ds, xb in xbs.items()}
    out = {"eligibility_version": ver, "ineligible_cells": sorted(list(map(list, ex))),
           "a1": {lab: iut_family(vx, "probe", fn, label="gt:s0")["family"] for lab, fn in (("all_cells", panel_all), ("deep_only", panel_deep))},
           "a2": pair_family(vx, "probe", "probe:mtrans", "pos", "full--trans (verifiable)")["family"],
           "a3": {k: v["family"] for k, v in a3_fixed(vx, reg_main, selj).items()}}
    return out


def an_x_main(xbs, prov, sel):
    """Fixed version of A1 (four panels), fix 8 reverse tests and bands, fix 10, A2 (fix 22), A3 recomputation (fixed and
    two-level), fix 16 fixed panels and joint default-and-upgrade test, fix 4 / SH49 attribution, decide check (AC9,
    AC10), fix 11 source table, fix 26 wording. The registered outputs are recomputed in process for side by side."""
    out = {"source_table": source_table(prov)}
    reg_main = registered(xbs, "main")
    reg_s5 = registered(xbs, "s5")
    selj = sel_json_from(sel)
    reg_tuned = registered(xbs, "tuned", main_json=reg_main, sel_json=selj)
    reg_decide = P.an_decide(reg_main, reg_tuned, reg_s5)
    out["registered_recomputed"] = {"main_family": {k: reg_main[k]["family"] for k in reg_main},
                                    "s5_mtrans": {"n_significant": reg_s5["full_minus_mtrans"]["n_significant"]},
                                    "tuned_family": {k: reg_tuned[k]["family"] for k in reg_tuned}, "decide": reg_decide}
    main = {pn: iut_family(xbs, "probe", fn, label="gt:s0") for pn, fn in PANELS.items()}
    out["main_fixed"] = main
    # fix 8: reverse (behind) tests against every opponent, one Holm family of 8 x 11; the registered behind-c* family is kept
    rev = {}
    for ds, r in main["all_cells"]["benchmarks"].items():
        for name, c in r["opponents"].items():
            it = {"p": {v: (c["p"][v] if c["fixed"] is not None else None) for v in VERS}, "cp": c["cp"], "complete": c["complete"],
                  "D_ok": c["D"] is not None and c["D"] < 0, "name": f"{ds}|{name}"}
            for v in VERS:
                ver, tr = v.split("_")
                s = c["fixed"] if ver == "fixed" else c["two"]
                it["p"][v] = s["neg"]["p_" + tr] if s is not None else None
                it["cp"] = dict(it["cp"]); it["cp"][v] = s["neg"]["cp_" + tr] if s is not None else [1.0, 1.0]
            rev[f"{ds}|{name}"] = it
    out["behind_all_opponents"] = family(rev, n_total=len(rev), label="behind 8x11")
    # A2 (fix 22): full - -trans, one-sided; the other variants two-sided as registered
    out["a2_fixed"] = {v: pair_family(xbs, "probe", f"probe:{v}", "pos" if v == "mtrans" else "two", f"full-{v}") for v in ABL}
    # A3: registered recomputation (tuned probe; tuned top-2 of each version, others default), fixed version
    a3 = a3_fixed(xbs, reg_main, selj)
    out["a3_fixed"] = a3
    # fix 16: fixed tuned panels (tuned probe vs the 11 defaults + tuned AKT, simpleKT, full-grid Best-LR+; deep: 10 + 2)
    up_all = {**{m: m for m in OPP}, "akt@tuned": "akt:tuned", "simplekt@tuned": "simplekt:tuned", "bestlrplus@full": "bestlrplus:full"}
    up_deep = {**{m: m for m in DEEP}, "akt@tuned": "akt:tuned", "simplekt@tuned": "simplekt:tuned"}
    f16 = {"all_cells": iut_family(xbs, "probe:tuned", lambda ds: up_all, label="fix16 all"),
           "deep_only": iut_family(xbs, "probe:tuned", lambda ds: up_deep, label="fix16 deep")}
    for label, base in (("all_cells", main["all_cells"]), ("deep_only", main["deep_only"])):
        items = {ds: item_max([base["benchmarks"][ds]["item"], f16[label]["benchmarks"][ds]["item"]], f"default&fixed {ds}")
                 for ds in xbs}
        f16[f"joint_default_and_fixed_{label}"] = family(items, n_total=8, label=f"fix16 joint {label}")
    out["fix16_fixed_panel"] = f16
    # fix 4 / SH49: attribution of the lead to the transition block (-trans)
    att, att_half, nec = {}, {}, {}
    for ds, xb in xbs.items():
        r = main["all_cells"]["benchmarks"][ds]
        A = compare(xb, "probe", "probe:mtrans", "pos", "full--trans")
        att[ds] = item_max([r["item"], A], f"win&gain {ds}")
        fa = fixed_pair(xb.model("probe"), xb.model("probe:mtrans"))
        hs, ds_ = [], []
        ub = []
        for name in OPP:
            c = r["opponents"][name]
            m_tr = xb.model("probe:mtrans"); m_c = xb.model(name)
            rr = fixed_pair(m_tr, m_c)                     # residual lead of the -trans tree over opponent c
            ub.append(os_bound(rr[1], ALPHA / (len(OPP) * 8), "upper")["unfav"] if rr else None)
            if fa is None or c["fixed"] is None:
                hs.append(None); continue
            h = fa[1] - c["fixed"]["_d"] / 2.0
            hs.append(summ(fa[0] - c["fixed"]["D"] / 2.0, h, xb.B)); ds_.append(c)
        nec[ds] = {"min_upper_bound_residual_lead": (min(x for x in ub if x is not None) if any(x is not None for x in ub) else None),
                   "level": f"one-sided 0.05/({len(OPP)}*8)", "upper_by_opponent": dict(zip(OPP, ub))}
        nec[ds]["necessity_supported"] = bool(nec[ds]["min_upper_bound_residual_lead"] is not None and nec[ds]["min_upper_bound_residual_lead"] <= 0)
        if any(h is None for h in hs) or not r["complete"]:
            att_half[ds] = {"p": {v: None for v in VERS}, "cp": {v: [1.0, 1.0] for v in VERS}, "complete": False, "D_ok": False}
            continue
        p, cpv = {}, {}
        for v in ("fixed_drop", "fixed_unfav"):
            tr = v.split("_")[1]
            pD = max(c["fixed"]["pos"]["p_" + tr] for c in ds_)
            pH = min(1.0, len(hs) * min(h["pos"]["p_" + tr] for h in hs))
            p[v] = max(pD, pH); cpv[v] = [p[v], p[v]]
        for v in ("two_drop", "two_unfav"):
            p[v] = None; cpv[v] = [1.0, 1.0]
        stat = np.minimum(np.min(np.stack([c["fixed"]["_d"] for c in ds_]), axis=0), np.max(np.stack([h["_d"] for h in hs]), axis=0))
        att_half[ds] = {"p": p, "cp": cpv, "complete": True, "D_ok": bool(fa[0] > 0),
                        "lower_min_D_max_H": os_bound(stat, ALPHA / 8, "lower"), "name": ds}
    out["fix4_win_and_gain"] = family(att, n_total=8, label="fix4 win & -trans gain")
    out["sh49_more_than_half"] = family(att_half, n_total=8, label="SH49 -trans explains more than half")
    out["sh49_more_than_half"]["note"] = "fixed version only (SH49 is defined on the fixed five fits)"
    out["fix4_necessity_upper_bounds"] = nec
    # decide check (AC9, AC10): the four judgments, registered category, fixed-version category
    a2_fixed_n = out["a2_fixed"]["mtrans"]["family"]["n_robust_fixed"]
    reg = reg_decide
    fixed_def = category(main["all_cells"]["family"]["n_robust_fixed"], main["all_cells"]["family"]["median_lead"],
                         main["deep_only"]["family"]["n_robust_fixed"], a2_fixed_n >= 4)
    fixed_tun = category(a3["all_cells"]["family"]["n_robust_fixed"], a3["all_cells"]["family"]["median_lead"],
                         a3["deep_only"]["family"]["n_robust_fixed"], a2_fixed_n >= 4)
    out["decide_check"] = {
        "registered_category": reg["final"], **decide_flags(reg),
        "fixed_version_category": {"default": fixed_def, "tuned": fixed_tun, "final": max(fixed_def, fixed_tun)},
        "unrounded_medians": {"default": reg["default"]["median_lead"], "tuned": reg["tuned"]["median_lead"]},
        "rule": "category = registered program (signed); fixed version alongside (fix 22); B-tier text needs both deep panels >= 4"}
    out["registered_vs_fixed_counts"] = {
        pn: {"registered_wins": reg_main[pn]["family"]["n_wins"], "fixed_robust": main[pn]["family"]["n_robust_fixed"],
             "fixed_drop": main[pn]["family"]["versions"]["fixed_drop"]["n_pass"],
             "divergent": sorted(set(reg_main[pn]["family"]["wins"]) ^ set(main[pn]["family"]["robust_fixed"]))}
        for pn in PANELS}
    out["verifiable_sh107"] = verifiable(xbs, reg_main, selj)
    return out


def category(nw, med, nd, a2):
    """Registration 5.1 on unrounded inputs (AC10): A needs A1 (>= 5 wins and median lead >= 1.0) and A2."""
    a1 = nw >= 5 and med is not None and med >= 1.0
    return "A" if (a1 and a2) else ("B" if nd >= 4 else "C")


def decide_flags(reg):
    """AC9: the four judgments of the registered decide output; the B-tier text needs both deep panels >= 4."""
    four = {"default_all_A1": reg["default"]["A1"], "default_deep_ge4": reg["default"]["B_deep_wins_ge4"],
            "tuned_all_A1": reg["tuned"]["A1"], "tuned_deep_ge4": reg["tuned"]["B_deep_wins_ge4"]}
    ok = bool(four["default_deep_ge4"] and four["tuned_deep_ge4"])
    return {"four_judgments": four, "B_text_supported": ok, "mixed_case_flag": bool(reg["final"] == "B" and not ok)}


def n1_lists(robust, threshold=4):
    """SH105: AKT and simpleKT pass lists (from the 16-item family), their intersection and union (each benchmark once); the
    four-benchmark abstract threshold applies to the subject that is named."""
    per = {m: sorted({k.split("|")[0] for k in robust if k.endswith("|" + m)}, key=ORDER.index) for m in BB}
    inter = sorted(set(per["akt"]) & set(per["simplekt"]), key=ORDER.index)
    union = sorted(set(per["akt"]) | set(per["simplekt"]), key=ORDER.index)
    gate = {m: len(per[m]) >= threshold for m in BB}
    gate["at_least_one_backbone"] = len(union) >= threshold
    subject = next((m for m in BB if gate[m]), None) or ("at_least_one_backbone" if gate["at_least_one_backbone"] else None)
    return {"per_backbone": per, "intersection": inter, "union": union, "n": {m: len(per[m]) for m in BB},
            "n_intersection": len(inter), "n_union": len(union), "abstract_threshold": threshold, "gate": gate,
            "abstract_subject": subject}


def an_x_n1(xbs, prov, sel):
    """Cross-check N1 as specified by plan SH89 / SH105: each plug-in model (AKT, simpleKT + 22 population features, S1 seed 0)
    replaces the probe in the IUT against the 11 default opponents (including its own bare backbone); one Holm over the 16
    (benchmark x backbone) items; an item passes only if all 11 differences are positive; SH81 both treatments; per-backbone
    lists, intersection and union (SH105); reported with the exploratory nominal wording (S1 arrays were opened by the
    reproduction program, SH89). Also fix 6 / 24 (section 5.3 branch), S1 gains (fixed), SH36, SH62, SH52."""
    out = {}
    per_bb = {m: iut_family(xbs, f"plug:{m}", panel_all, label=f"n1:{m}") for m in BB}
    items16 = {f"{ds}|{m}": per_bb[m]["benchmarks"][ds]["item"] for ds in xbs for m in BB}
    fam = family(items16, n_total=16, label="N1 / SH89: plug-in vs 11 opponents, 16 items", exploratory=True)
    lists = n1_lists(fam["robust_fixed"])
    lb = {}
    for k in items16:
        ds, m = k.split("|"); r = per_bb[m]["benchmarks"][ds]
        bs = [os_bound(c["fixed"]["_d"], ALPHA / 16, "lower")["unfav"] for c in r["opponents"].values() if c["fixed"] is not None]
        lb[k] = min(bs) if r["complete"] and bs and all(b is not None for b in bs) else None
    fam["lead_lower_0.05/16_min_over_11"] = lb
    fam["n1_lists"] = lists
    out["n1"] = {"per_backbone": per_bb, "sixteen": {"items": items16, "family": fam}}
    out["n1_deep_only_descriptive"] = {m: iut_family(xbs, f"plug:{m}", panel_deep, label=f"n1 deep:{m}")["family"] for m in BB}
    # fix 6 / 24: section 5.3 branch (plug-in beats the probe), combined over the two backbones
    ppb = {m: pair_family(xbs, f"plug:{m}", "probe", "pos", f"plug:{m}-probe") for m in BB}
    items = {ds: item_bonf([dict(item_max([ppb[m]["benchmarks"][ds]]), name=m) for m in BB], f"5.3 {ds}") for ds in xbs}
    out["sec53_branch_combined"] = {"per_backbone": ppb, "family": family(items, n_total=8, label="5.3 plug-in beats probe (fix 6)")}
    reg_s1 = registered(xbs, "s1")
    out["sec53_signed_branch"] = {m: reg_s1[f"plug_minus_probe_G_{m}"]["n_significant"] for m in BB}
    out["sec53_title_rule"] = title_rule(max(out["sec53_signed_branch"].values()),
                                         out["sec53_branch_combined"]["family"]["n_robust_fixed"])
    # S1 gains, fixed version (registered two-level in reg_s1)
    g = {}
    for m in BB:
        g[f"gain_G_{m}"] = pair_family(xbs, f"plug:{m}", m, "two", f"gain G {m}")
        g[f"gain_S_{m}"] = pair_family(xbs, f"S|plug:{m}", f"S|{m}", "two", f"gain S {m}")
    out["s1_fixed"] = g
    ex, ver = eligibility_exclusions()
    if ex is None:
        out["s1_verifiable_sh107"] = "not computed: no eligibility table (aux id 'eligibility') in the manifest"
    else:
        vx = {ds: xb.view(ex) for ds, xb in xbs.items()}
        out["s1_verifiable_sh107"] = {"eligibility_version": ver,
                                      **{f"gain_G_{m}": pair_family(vx, f"plug:{m}", m, "two", f"gain G {m} (verifiable)")["family"] for m in BB}}
    out["s1_registered_recomputed"] = {k: {"n_significant": v["n_significant"]} for k, v in reg_s1.items()}
    # SH36: (G gain) - (S gain) with the four seed-0 models, fixed; G seeds paired by number (seed means per fold)
    sh36 = {}
    for m in BB:
        items = {}
        for ds, xb in xbs.items():
            ms = [xb.model(s) for s in (f"plug:{m}", m, f"S|plug:{m}", f"S|{m}")]
            if not all(x["complete"] for x in ms):
                items[ds] = comp(f"{ds}", None, None, "two"); continue
            f1, f2 = fixed_pair(ms[0], ms[1]), fixed_pair(ms[2], ms[3])
            items[ds] = comp(ds, summ(f1[0] - f2[0], f1[1] - f2[1], xb.B), None, "two")
        sh36[f"G_minus_S_{m}"] = family({k: item_max([v]) for k, v in items.items()}, n_total=8, label=f"SH36 G-S {m}")
        items = {}
        for ds, xb in xbs.items():
            diffs, Ds = [], []
            for s in ("", ":s1", ":s2"):
                a, b = xb.model(f"plug:{m}{s}"), xb.model(f"{m}{s}" if s else m)
                fp = fixed_pair(a, b)
                if fp is None:
                    diffs = None; break
                diffs.append(fp[1]); Ds.append(fp[0])
            items[ds] = item_max([comp(ds, summ(float(np.mean(Ds)), np.mean(np.stack(diffs), axis=0), xb.B), None, "two")]) \
                if diffs else item_max([comp(ds, None, None, "two")])
        sh36[f"G_seeds_paired_{m}"] = family(items, n_total=8, label=f"SH36 G seeds {m}")
    out["sh36"] = sh36
    # SH62: plug-in against its default and its validation-selected bare backbone (max of the two one-sided p, Holm over 16)
    items = {}
    for ds, xb in xbs.items():
        for m in BB:
            c1 = compare(xb, f"plug:{m}", m, "pos"); c2 = compare(xb, f"plug:{m}", f"{m}:tuned", "pos")
            items[f"{ds}|{m}"] = item_max([c1, c2], f"{ds}|{m}")
    out["sh62"] = family(items, n_total=16, label="SH62 plug-in vs default and tuned backbone")
    # SH52: plug-in minus the fixed 50/50 mixture of its bare backbone and the frozen G pop_only probe
    items = {}
    for ds, xb in xbs.items():
        for m in BB:
            items[f"{ds}|{m}"] = item_max([compare(xb, f"plug:{m}", f"mix:{m}+probe:pop_only", "pos")], f"{ds}|{m}")
    out["sh52"] = family(items, n_total=16, label="SH52 plug-in vs 50/50 mixture")
    return out


def title_rule(signed_wins, fixed_wins):
    """Fix 24: the plug-in title needs the signed branch (>= 4) and >= 4 fixed passes; otherwise the tree title is used."""
    ok = signed_wins >= 4 and fixed_wins >= 4
    return {"signed_branch_wins": signed_wins, "fixed_version_passes": fixed_wins, "plug_in_title_allowed": ok,
            "title": "plug-in (population transition features)" if ok else "tree and population transition statistics"}


def an_x_2x2(xbs, prov, sel):
    """M10 / fix 7: per benchmark max of the one-sided p of the two feature gains (LR and tree), Holm over 8; the four
    registered contrasts and the interaction in the fixed version."""
    out = {"pairs_fixed": {}}
    pairs = {"pop_gain_lr": ("x:lr_blrpop", "x:lr_blr"), "pop_gain_tree": ("x:xgb_blrpop", "x:xgb_blr"),
             "learner_gain_blr": ("x:xgb_blr", "x:lr_blr"), "learner_gain_blrpop": ("x:xgb_blrpop", "x:lr_blrpop")}
    for k, (a, b) in pairs.items():
        out["pairs_fixed"][k] = pair_family(xbs, a, b, "two", k)
    items = {}
    for ds, xb in xbs.items():
        items[ds] = item_max([compare(xb, "x:lr_blrpop", "x:lr_blr", "pos"), compare(xb, "x:xgb_blrpop", "x:xgb_blr", "pos")], ds)
    out["both_learners_gain"] = family(items, n_total=8, label="LR and tree both gain (joint)")
    inter = {}
    for ds, xb in xbs.items():
        ms = {c: xb.model(f"x:{c}") for c in CELLS}
        if not all(m["complete"] for m in ms.values()):
            inter[ds] = item_max([comp(ds, None, None, "two")]); continue
        t1, t2 = fixed_pair(ms["xgb_blrpop"], ms["xgb_blr"]), fixed_pair(ms["lr_blrpop"], ms["lr_blr"])
        inter[ds] = item_max([comp(ds, summ(t1[0] - t2[0], t1[1] - t2[1], xb.B), None, "two")])
    out["interaction_fixed"] = family(inter, n_total=8, label="2x2 interaction")
    return out


# ---------------------------------------------------------------- strata (M7, fix 5, fix 14, SH16)
def estimable(xb, subset, min_learn=50, min_ev=2000):
    """Inferential stratum: every fold has >= 50 learners, >= 2,000 events and both classes (SH16 rule, used for all strata)."""
    rows = []
    for k in range(5):
        m = subset.mask[k]; y = xb.ref[k][1][m]; li = xb.lif[k][m]
        rows.append({"events": int(m.sum()), "learners": int(len(np.unique(li))), "pos": int((y > 0.5).sum()),
                     "neg": int((y <= 0.5).sum())})
    ok = all(r["learners"] >= min_learn and r["events"] >= min_ev and r["pos"] > 0 and r["neg"] > 0 for r in rows)
    return ok, rows


def strata_masks(xb, kind):
    """Label-free event strata of the post-T events of each fold."""
    masks = {}
    for k in range(5):
        ev = xb.events(k)
        if kind == "m7":
            ic, _ = xb.train().counts(k)
            c = np.array([ic.get(int(q), 0) for q in ev["q"]])
            masks[k] = {"0": c == 0, "1-9": (c >= 1) & (c <= 9), ">=10": c >= 10}
        elif kind == "fix14":
            same = ev["q"] == ev["qprev"]
            share = np.array([bool(set(a.split("_")) & set(b.split("_"))) if b else False for a, b in zip(ev["kc"], ev["kcprev"])])
            _, pc = xb.train().counts(k)
            pf = np.array([pc.get(int(a) * 10_000_000 + int(b), 0) if a >= 0 else 0 for a, b in zip(ev["qprev"], ev["q"])])
            masks[k] = {"same_item": same, "different_item": ~same, "diff_same_kc": (~same) & share, "diff_cross_kc": (~same) & ~share}
            for nm, sel_ in (("same_item", same), ("different_item", ~same)):
                masks[k][f"{nm}|pairfreq0"] = sel_ & (pf == 0)
                masks[k][f"{nm}|pairfreq1-9"] = sel_ & (pf >= 1) & (pf <= 9)
                masks[k][f"{nm}|pairfreq>=10"] = sel_ & (pf >= 10)
        elif kind == "sh16":
            t = ev["t"]
            if xb.ds == "assist2009":                       # event order, three equal-count groups of the post-T events
                r = np.argsort(np.argsort(t, kind="mergesort"), kind="mergesort"); n = len(t)
                masks[k] = {"order_t1": r < n / 3, "order_t2": (r >= n / 3) & (r < 2 * n / 3), "order_t3": r >= 2 * n / 3}
            else:
                days = (t - xb.T) / 86_400_000.0
                masks[k] = {"0-7d": days < 7, "7-30d": (days >= 7) & (days < 30), ">=30d": days >= 30}
    names = list(masks[0])
    return {nm: Subset(f"{kind}:{nm}", {k: masks[k][nm] for k in range(5)}) for nm in names}


def an_x_strata(xbs, prov, sel):
    """M7 / fix 5 (training frequency 0, 1-9, >= 10), fix 14 (same / different item as the previous position, same-KC and
    cross-KC, training pair frequency), SH16 (horizon). Per stratum: IUT (all and unread panels; Holm over the benchmarks of the
    stratum), full - -trans, sizes. Not estimable strata (SH16 rule) enter their family with p = 1 and are descriptive."""
    out = {}
    for kind in ("m7", "fix14", "sh16"):
        res = {}
        for ds, xb in xbs.items():
            xb.model("probe")                               # loads the folds' keys
        subs = {ds: strata_masks(xb, kind) for ds, xb in xbs.items()}
        names = []
        for ds in xbs:
            for nm in subs[ds]:
                if nm not in names:
                    names.append(nm)
        for nm in names:
            fams, sizes, est = {}, {}, {}
            for ds, xb in xbs.items():
                if nm in subs[ds]:
                    est[ds], sizes[ds] = estimable(xb, subs[ds][nm])
            for pn in ("all_cells", "unread_cells"):
                per, items = {}, {}
                for ds, xb in xbs.items():
                    if nm not in subs[ds]:
                        items[ds] = item_max([comp(ds, None, None, "pos")]); continue
                    r = iut_x(xb, "probe", {m: m for m in PANELS[pn](ds)}, f"{kind}:{nm}", subs[ds][nm])
                    it = dict(r["item"]); it["complete"] = it["complete"] and est[ds]
                    per[ds] = r; items[ds] = it
                fam = family(items, n_total=len(xbs), label=f"{kind} {nm} {pn}")
                fams[pn] = {"benchmarks": per, "family": fam}
            tr = {ds: compare(xb, "probe", "probe:mtrans", "pos", "full--trans", subs[ds][nm]) for ds, xb in xbs.items()
                  if nm in subs[ds]}
            trf = family({ds: dict(item_max([c]), complete=item_max([c])["complete"] and est[ds]) for ds, c in tr.items()},
                         n_total=len(xbs), label=f"{kind} {nm} full - -trans")
            res[nm] = {"sizes": sizes, "estimable": est, "panels": fams, "full_minus_mtrans": {"benchmarks": tr, "family": trf}}
        out[kind] = res
    out["fix5_decomposition"] = fix5_decomposition(xbs)
    return out


def decompose(xb, ref):
    """Fix 5 decomposition of AUC(probe) - AUC(ref) into the 9 (positive stratum, negative stratum) cells of the training
    frequency strata 0, 1-9, >= 10, each weighted by its share of positive-negative pairs (exact; fixed five fits): per-draw
    terms [B, 3, 3] and point terms [3, 3]. None if a required fold is missing (fix 10)."""
    if not (xb.model("probe")["complete"] and xb.model(ref)["complete"]):
        return None
    subs = strata_masks(xb, "m7"); G = 3; terms_b, terms_pt = [], []
    for k in range(5):
        g = np.zeros(len(xb.ref[k][1]), np.int64); g[subs["1-9"].mask[k]] = 1; g[subs[">=10"].mask[k]] = 2
        y = xb.ref[k][1]; li = xb.lif[k]; nums = {}
        for mid in ("probe", ref):
            p = xb.pvec(mid, k); o = np.argsort(p, kind="mergesort")
            num, wp, wn = strat_auc_b(o, p, y, g, li, xb.W, G)
            n1, wp1, wn1 = strat_auc_b(o, p, y, g, li, np.ones((1, xb.W.shape[1]), np.int32), G)
            nums[mid] = (num, wp, wn, n1, wp1, wn1)
        a, b = nums["probe"], nums[ref]
        tot_b = (a[1].sum(1) * a[2].sum(1))[:, None, None]; tot_p = (a[4].sum(1) * a[5].sum(1))[:, None, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            terms_b.append(100 * (a[0] - b[0]) / tot_b); terms_pt.append(100 * (a[3] - b[3]) / tot_p)
    return np.mean(np.stack(terms_b), axis=0), np.mean(np.stack(terms_pt), axis=0)[0]


def fix5_decomposition(xbs, ref="bestlrplus"):
    """Fix 5 with SH106: the inferential reference is the default seed-0 Best-LR+ on all eight benchmarks (fixed in advance,
    not nominated by test AUC). D = total lead, C0 = the cells that involve stratum 0 (the 0-0 cell once). A benchmark is named
    only if D > 0 and the lower bound of C0 - D/2 at 0.05/8 is positive (both treatments), and the joint one-sided test
    max(p(D > 0), p(C0 - D/2 > 0)) passes Holm over 8. The decomposition against the observed strongest opponent c* is
    descriptive (point terms only)."""
    res, items = {}, {}
    for ds, xb in xbs.items():
        main = iut_x(xb, "probe", {m: m for m in OPP}, "gt:s0"); cs = main["strongest"]
        dec = decompose(xb, ref)
        if dec is None:
            items[ds] = item_max([comp(ds, None, None, "pos")]); res[ds] = {"reference": ref, "complete": False}; continue
        Tb, Tp = dec
        total_b = Tb.sum(axis=(1, 2)); total = float(Tp.sum())
        c0_b = Tb[:, 0, :].sum(1) + Tb[:, :, 0].sum(1) - Tb[:, 0, 0]; c0 = float(Tp[0, :].sum() + Tp[:, 0].sum() - Tp[0, 0])
        s_tot = summ(total, total_b, xb.B); s_half = summ(c0 - total / 2, c0_b - total_b / 2, xb.B, bounds=(("lower", ALPHA / 8),))
        lbh = s_half.get(f"lower@{ALPHA / 8:.6g}")
        it = item_max([comp("total", s_tot, None, "pos"), comp("c0-half", s_half, None, "pos")], ds)
        it["D_ok"] = bool(it["D_ok"] and lbh and lbh["drop"] is not None and lbh["unfav"] is not None
                          and lbh["drop"] > 0 and lbh["unfav"] > 0)
        items[ds] = it
        fx = fixed_pair(xb.model("probe"), xb.model(ref))
        res[ds] = {"reference": ref, "terms_point": Tp.tolist(), "total_point": total,
                   "sum_of_terms_equals_total": bool(fx is not None and abs(Tp.sum() - fx[0]) < 1e-6), "c0_point": c0,
                   "c0_minus_half_lower@0.05/8": lbh}
        if cs is not None and cs != ref:
            dc = decompose(xb, cs)
            res[ds]["descriptive_cstar"] = {"opponent": cs, "terms_point": dc[1].tolist() if dc else None,
                                            "note": "observed strongest opponent; descriptive only (SH106)"}
    return {"reference": ref, "benchmarks": res, "family": family(items, n_total=8, label="fix5 / SH106 unseen-item share > half")}


# ---------------------------------------------------------------- within-item (SH17) and within-learner (SH74)
def within_vals(xb, mid, k, by):
    """Fixed-version per-draw value of fold k: SH17 within-item AUC (bootstrap-weighted) or SH74 learner-mean AUC."""
    ev = xb.events(k); p = xb.pvec(mid, k); y = ev["y"]; li = ev["li"]
    grp = ev["q"] if by == "item" else li
    o = np.lexsort((p, grp)); gs = grp[o]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(gs)) + 1, [len(gs)]]).astype(np.int64)
    if by == "item":
        bv = 100 * grouped_wauc_b(o, starts, p, y, li, xb.W)
        pt = 100 * grouped_wauc_b(o, starts, p, y, li, np.ones((1, xb.W.shape[1]), np.int32))[0]
        return pt, bv
    au = group_auc(o, starts, p, y); lu = gs[starts[:-1]]; ok = np.isfinite(au)
    Wl = xb.W[:, lu[ok]].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        bv = 100 * (Wl @ au[ok]) / Wl.sum(1)
    return 100 * float(np.mean(au[ok])) if ok.any() else np.nan, bv


def an_x_within(xbs, prov, sel):
    """SH17 (within-item AUC, items weighted by qualifying events) and SH74 (learner-mean AUC over learners with both classes,
    then folds); paired differences against every opponent and -trans; SH74 claim: max of the 12 one-sided p, Holm over 8."""
    out = {}
    for by in ("item", "learner"):
        per, items = {}, {}
        for ds, xb in xbs.items():
            xb.model("probe")
            ok_all = all(xb.exists(m, k) for m in ["probe", "probe:mtrans"] + OPP for k in range(5))
            if not ok_all:
                items[ds] = item_max([comp(ds, None, None, "pos")]); per[ds] = {"complete": False}; continue
            vals = {m: [within_vals(xb, m, k, by) for k in range(5)] for m in ["probe", "probe:mtrans"] + OPP}

            def pair(a, b):
                D = float(np.mean([vals[a][k][0] - vals[b][k][0] for k in range(5)]))
                d = np.mean(np.stack([vals[a][k][1] - vals[b][k][1] for k in range(5)]), axis=0)
                return summ(D, d, xb.B)
            comps = [comp(m, pair("probe", m), None, "pos") for m in OPP]
            ctr = comp("full--trans", pair("probe", "probe:mtrans"), None, "pos")
            per[ds] = {"opponents": {c["name"]: c for c in comps}, "full_minus_mtrans": ctr,
                       "auc": {m: float(np.mean([vals[m][k][0] for k in range(5)])) for m in vals}}
            items[ds] = item_max(comps + ([ctr] if by == "learner" else []), ds)
        lab = "SH74 within learner: 11 opponents and -trans" if by == "learner" else "SH17 within item: 11 opponents"
        out["sh74" if by == "learner" else "sh17"] = {"benchmarks": per, "family": family(items, n_total=8, label=lab)}
    return out


# ---------------------------------------------------------------- calibration (SH5), two-way bootstrap (SH6), fix 3 S table
def an_x_calib(xbs, prov, sel):
    out = {"sh5": {}, "sh6": {}, "fix3_s_full_test": {}}
    for ds, xb in xbs.items():
        xb.model("probe")
        cal = {}
        for m in ["probe"] + OPP:
            if not all(xb.exists(m, k) for k in range(5)):
                cal[m] = None; continue
            ll, br, ece = [], [], []
            for k in range(5):
                p = np.clip(xb.pvec(m, k), 1e-7, 1 - 1e-7); y = xb.ref[k][1]
                ll.append(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))); br.append(float(np.mean((p - y) ** 2)))
                bins = np.minimum((p * 10).astype(int), 9)
                ece.append(float(sum(abs(y[bins == j].mean() - p[bins == j].mean()) * (bins == j).mean() for j in range(10)
                                     if (bins == j).any())))
            cal[m] = {"log_loss": float(np.mean(ll)), "brier": float(np.mean(br)), "ece_10_equal_width": float(np.mean(ece)),
                      "note": "IEKT samples at prediction time (fixed seed per evaluation)" if m == "iekt" else ""}
        out["sh5"][ds] = cal
        # SH6: learner x item two-way bootstrap of the lead over c*; item weights from SeedSequence([2026, 5, i, 6])
        r = iut_x(xb, "probe", {m: m for m in OPP}, "gt:s0"); c = r["strongest"]
        if r["complete"] and c:
            ev0 = xb.events(0); items = np.unique(np.concatenate([xb.events(k)["q"] for k in range(5)]))
            qmap = {int(q): i for i, q in enumerate(items)}
            WQ = np.random.default_rng(np.random.SeedSequence([2026, 5, xb.idx, 6])).multinomial(
                len(items), np.full(len(items), 1.0 / len(items)), size=xb.B).astype(np.int32)
            ds_ = []
            for k in range(5):
                ev = xb.events(k); qi = np.array([qmap[int(q)] for q in ev["q"]], np.int64); y = ev["y"]; li = ev["li"]
                vals = []
                for mid in ("probe", c):
                    p = xb.pvec(mid, k); o = np.argsort(p, kind="mergesort")
                    vals.append(100 * auc_b2(o, p, y, li, qi, xb.W, WQ))
                ds_.append(vals[0] - vals[1])
            d2 = np.mean(np.stack(ds_), axis=0); s2 = summ(r["opponents"][c]["D"], d2, xb.B)
            w1 = r["opponents"][c]["fixed"]["ci"]; w2 = s2["ci"]
            out["sh6"][ds] = {"opponent": c, "learner_only_ci": w1, "learner_x_item_ci": w2,
                              "width_ratio": (w2[1] - w2[0]) / (w1[1] - w1[0]) if None not in w1 + w2 and w1[1] > w1[0] else None,
                              "school_cluster": "needs a learner -> school map in the manifest (aux id 'cluster_map'); not computed"}
        # fix 3: standard split, full test set (all events), point AUC per model (descriptive; reference table compared by hand)
        tab = {}
        for m in ["probe"] + SEQ9 + ["iekt", "bestlrplus"]:
            sid = f"S|{m}"
            if not all((sid, k) in xb.ent for k in range(5)):
                tab[m] = None; continue
            au = []
            for k in range(5):
                A = np.load(io.BytesIO(xb.read_verified(xb.ent[(sid, k)])), allow_pickle=False)
                p, y = A[2].astype(np.float64), A[3].astype(np.float64); o = np.argsort(p, kind="mergesort")
                au.append(100 * wauc(o, p, y, np.ones(len(y))))
            tab[m] = {"auc_full_test_mean": float(np.mean(au)), "per_fold": au}
        out["fix3_s_full_test"][ds] = tab
    return out


# ---------------------------------------------------------------- seeds (SH18, SH29, SH66, M11)
def an_x_seeds(xbs, prov, sel):
    out = {}
    reg_main = registered(xbs, "main")
    col = {"col1_11opp_seed0": {}, "col2_top2_seed0": {}, "col3_top2_seeds012": {}, "sh29_seed1": {}, "sh29_seed2": {},
           "sh29_both": {}, "sh66_seed_resampled": {}}
    for ds, xb in xbs.items():
        base = reg_main["all_cells"]["benchmarks"][ds]
        top2 = [m for m in (base["strongest"], base["second"]) if m]
        col["col1_11opp_seed0"][ds] = iut_x(xb, "probe", {m: m for m in OPP}, "s4")["item"]
        col["col2_top2_seed0"][ds] = iut_x(xb, "probe", {m: m for m in top2}, "s4")["item"]
        sp = {m: ("bestlrplus" if m == "bestlrplus" else [m, f"{m}:s1", f"{m}:s2"]) for m in top2}
        col["col3_top2_seeds012"][ds] = iut_x(xb, ["probe", "probe:s1", "probe:s2"], sp, "s4")["item"]
        its = []
        for s in (1, 2):
            o = {m: ("bestlrplus" if m == "bestlrplus" else f"{m}:s{s}") for m in top2}
            r = iut_x(xb, f"probe:s{s}", o, f"sh29:{s}"); col[f"sh29_seed{s}"][ds] = r["item"]; its.append(r["item"])
        col["sh29_both"][ds] = item_max(its, ds)
        # SH66: three seed numbers drawn with replacement per draw and model, shared by the five folds
        mods = {"probe": ["probe", "probe:s1", "probe:s2"], **{m: ([m] if m == "bestlrplus" else [m, f"{m}:s1", f"{m}:s2"]) for m in top2}}
        if all(all(xb.exists(i, k) for i in ids for k in range(5)) for ids in mods.values()):
            vals = {}
            for nm, ids in mods.items():
                bv = np.stack([np.stack([xb.rep(i, k)["bv"] for k in range(5)]) for i in ids])   # [S,5,B]
                if len(ids) == 1:
                    vals[nm] = bv[0].mean(0); continue
                pick = np.random.default_rng([2026, 5, xb.idx, zlib.crc32(nm.encode()), 66]).integers(0, len(ids), size=(xb.B, 3))
                vals[nm] = np.stack([bv[pick[:, j], :, np.arange(xb.B)].mean(1) for j in range(3)]).mean(0)
            comps = []
            for m in top2:
                D = float(np.mean([np.mean([xb.rep(i, k)["pt"] for i in mods["probe"]]) - np.mean([xb.rep(i, k)["pt"] for i in mods[m]])
                                   for k in range(5)]))
                comps.append(comp(m, summ(D, vals["probe"] - vals[m], xb.B), None, "pos"))
            col["sh66_seed_resampled"][ds] = item_max(comps, ds)
        else:
            col["sh66_seed_resampled"][ds] = item_max([comp(ds, None, None, "pos")])
    for k, v in col.items():
        out[k] = family(v, n_total=8, label=k)
    out["registered_s4_recomputed"] = registered(xbs, "s4", main_json=reg_main)["all_cells"]["family"]
    return out


# ---------------------------------------------------------------- S8 (fix 8, fix 11, fix 24, fix 14 on S8)
def an_x_s8(xbs, prov, sel):
    panel = {m: m for m in S8_OPP}
    per, items, rev = {}, {}, {}
    for ds, xb in xbs.items():
        r = iut_x(xb, "probe", panel, "s8", bounds_level=2)
        it = dict(r["item"]); it["D_ok"] = it["D_ok"]
        per[ds] = r; items[ds] = it
        for name, c in r["opponents"].items():
            p = {}; cpv = {}
            for v in VERS:
                ver, tr = v.split("_"); s = c["fixed"] if ver == "fixed" else c["two"]
                p[v] = s["neg"]["p_" + tr] if s is not None else None
                cpv[v] = s["neg"]["cp_" + tr] if s is not None else [1.0, 1.0]
            rev[f"{ds}|{name}"] = {"p": p, "cp": cpv, "complete": c["complete"], "D_ok": c["D"] is not None and c["D"] < 0}
    return {"benchmarks": per, "family": family(items, n_total=2, label="S8 8 opponents"),
            "behind_16": family(rev, n_total=16, label="S8 behind, 2 x 8"),
            "panel_note": "Best-LR+, CoKT, IEKT not run on S8 (registration 7.8): outside the S8 panel"}


# ---------------------------------------------------------------- new experiments of append 4 section 2
def an_x_m8(xbs, prov, sel):
    """2.2 M8: NO_TS probe against the 11 opponents (IUT, Holm 8); full - NO_TS two-sided (descriptive); fix 4 for time."""
    main = iut_family(xbs, "probe", panel_all, label="gt:s0")
    nots = iut_family(xbs, "probe:nots", panel_all, label="m8")
    diff = pair_family(xbs, "probe", "probe:nots", "two", "full - NO_TS")
    items = {ds: item_max([main["benchmarks"][ds]["item"], compare(xbs[ds], "probe", "probe:nots", "pos")], ds) for ds in xbs}
    return {"nots_iut": nots, "full_minus_nots": diff,
            "lead_not_from_time": {"rule": "benchmark passes the NO_TS IUT (item 1)", "benchmarks": nots["family"]["robust_fixed"]},
            "lead_partly_from_time": family(items, n_total=8, label="fix4 time: max(p full-NO_TS, p default IUT)")}


def an_x_kc(xbs, prov, sel):
    """XC-M4 / SH14: KC-restricted probe (first KC, training-period Q matrix, fixed unknown fallback) against the 11 opponents."""
    return {"kc_iut": iut_family(xbs, "probe:kc1", panel_all, label="kc"),
            "full_minus_kc": pair_family(xbs, "probe", "probe:kc1", "two", "full - KC-restricted"),
            "nots_iut_for_the_same_abstract_sentence": iut_family(xbs, "probe:nots", panel_all, label="m8")["family"]}


def an_x_18(xbs, prov, sel):
    """2.3 fix 18: full - drop16 one-sided joint with the fixed 11-opponent IUT (>= 4 needed); trans_te alone (two-sided)."""
    main = iut_family(xbs, "probe", panel_all, label="gt:s0")
    items = {ds: item_max([main["benchmarks"][ds]["item"], compare(xbs[ds], "probe", "probe:m16", "pos")], ds) for ds in xbs}
    fam = family(items, n_total=8, label="fix18 16 columns help a winning benchmark")
    fam["claim_allowed"] = fam["n_robust_fixed"] >= 4
    return {"full_minus_m16": pair_family(xbs, "probe", "probe:m16", "pos", "full - drop16"), "joint": fam,
            "trans_te_alone": pair_family(xbs, "probe:m16", "probe:mtrans", "two", "drop16 - drop17")}


def an_x_sh34(xbs, prov, sel):
    return {"full_minus_single_key": pair_family(xbs, "probe", "probe:k1", "pos", "full - single key")}


def an_x_sh15(xbs, prov, sel):
    """2.5 SH15 (and SH26 when the manifest lists a per-event support mask, aux id 'sh26mask', rows [row, pos, flag])."""
    out = {"full_minus_merge": pair_family(xbs, "probe", "probe:mr", "pos", "full - merged response")}
    subs = {}
    for ds, xb in xbs.items():
        xb.model("probe")
        if all(("sh26mask", k) in xb.ent for k in range(5)):
            subs[ds] = Subset("sh26", {k: xb.load_aligned(xb.ent[("sh26mask", k)])[2] > 0.5 for k in range(5)})
    if subs:
        items = {}
        for ds, xb in xbs.items():
            if ds not in subs:
                items[ds] = item_max([comp(ds, None, None, "pos")]); continue
            ok, _ = estimable(xb, subs[ds], 1, 1)
            c = compare(xb, "probe", "probe:mr", "pos", ds, subs[ds]); it = item_max([c]); it["complete"] = it["complete"] and ok
            items[ds] = it
        out["sh26_supported_subset"] = family(items, n_total=8, label="SH26 >= 5 donors per merged mode")
    else:
        out["sh26_supported_subset"] = "not computed: no sh26mask in the manifest"
    return out


def an_x_sh68(xbs, prov, sel):
    """2.6 SH68: per benchmark x backbone max(p plug-in - bare, p plug-in - mixture), Holm over 16; tree - table, Holm over 8;
    unseen item with known KC: coverage and descriptive differences."""
    items, cov = {}, {}
    for ds, xb in xbs.items():
        for m in BB:
            items[f"{ds}|{m}"] = item_max([compare(xb, f"plug:{m}", m, "pos"), compare(xb, f"plug:{m}", f"rt:mix:{m}", "pos")], f"{ds}|{m}")
        xb.model("probe")
        if all(("rt:flags", k) in xb.ent for k in range(5)):
            fl = {k: xb.load_aligned(xb.ent[("rt:flags", k)]) for k in range(5)}
            sub = Subset("unseen_known_kc", {k: fl[k][2] > 0.5 for k in range(5)})
            cov[ds] = {"share": float(np.mean([sub.mask[k].mean() for k in range(5)])),
                       "plug_minus_bare": {m: compare(xb, f"plug:{m}", m, "two", subset=sub)["D"] for m in BB},
                       "tree_minus_table": compare(xb, "probe", "rt:table", "two", subset=sub)["D"]}
    return {"plugin_vs_bare_and_mix": family(items, n_total=16, label="SH68 plug-in vs bare and mixture"),
            "tree_minus_table": pair_family(xbs, "probe", "rt:table", "pos", "tree - table"),
            "unseen_item_known_kc": cov, "note": "Response Tabling adapted to items (append 4 section 2.6)"}


def an_x_c17(xbs, prov, sel):
    main = iut_family(xbs, "probe", panel_all, label="gt:s0")
    items = {ds: item_max([main["benchmarks"][ds]["item"], compare(xbs[ds], "probe", "probe:c17", "pos")], ds) for ds in xbs}
    fam = family(items, n_total=8, label="C5 17-column values help a winning benchmark"); fam["claim_allowed"] = fam["n_robust_fixed"] >= 4
    return {"full_minus_const": pair_family(xbs, "probe", "probe:c17", "pos", "full - constant17"), "joint": fam,
            "const_minus_drop": pair_family(xbs, "probe:c17", "probe:mtrans", "two", "constant17 - drop17")}


def an_x_n7(xbs, prov, sel):
    """2.8: tree seven-rate neutralisation and the plug-in neutral head (exploratory, append 5 section 1); fix 24 title test."""
    tree = pair_family(xbs, "probe", "probe:n7", "pos", "tree full - seven rates neutral")
    main = iut_family(xbs, "probe", panel_all, label="gt:s0")
    plug_items, joint_tree = {}, {}
    for ds, xb in xbs.items():
        tr = compare(xb, "probe", "probe:n7", "pos", "tree-n7")
        for m in BB:
            cs = [compare(xb, f"plug:{m}", m, "pos", "whole-bare"), compare(xb, f"plug:{m}", f"plugneu:{m}", "pos", "whole-neutral"),
                  compare(xb, f"plug:{m}", "probe", "pos", "whole-probe")]
            plug_items[f"{ds}|{m}"] = item_max(cs, f"{ds}|{m}")
            joint_tree[f"{ds}|{m}"] = item_max(cs + [tr, main["benchmarks"][ds]["item"]], f"{ds}|{m}")
    fp = family(plug_items, n_total=16, label="fix24 seven-rate plug-in title", exploratory=True)
    ft = family(joint_tree, n_total=16, label="fix18/24 joint with the tree", exploratory=True)
    for f in (fp, ft):
        per_bb = {m: sorted({k.split("|")[0] for k in f["robust_fixed"] if k.endswith("|" + m)}) for m in BB}
        f["same_backbone_ge4"] = {m: len(v) >= 4 for m, v in per_bb.items()}; f["benchmarks_by_backbone"] = per_bb
    return {"tree_seven_rates": tree, "plugin_title_seven_rates": fp, "joint_with_tree": ft,
            "neutral_head": {m: pair_family(xbs, f"plug:{m}", f"plugneu:{m}", "pos", f"whole - neutral {m}", exploratory=True)
                             for m in BB},
            "status": "exploratory (fix 6 neutral head released 15:29:15 EST after the 14:10 read of S1 arrays; append 5 section 1)"}


UP_ALL = {**{m: m for m in OPP}, "akt@tuned": "akt:tuned", "simplekt@tuned": "simplekt:tuned", "bestlrplus@full": "bestlrplus:full"}
UP_DEEP = {**{m: m for m in DEEP}, "akt@tuned": "akt:tuned", "simplekt@tuned": "simplekt:tuned"}


def sh49_family(xbs, full, mtrans, panel, label):
    """SH49 on the fixed version: A = full - mtrans, D_c = full - c, H_c = A - D_c/2; per benchmark
    p = max(max_c p(D_c > 0), min(1, K min_c p(H_c > 0))), Holm over 8; resolution = K/(B+1) is the smallest attainable p."""
    items, K = {}, len(panel)
    f16 = iut_family(xbs, full, lambda ds: panel, label=label)
    for ds, xb in xbs.items():
        fa = fixed_pair(xb.model(full), xb.model(mtrans)); r = f16["benchmarks"][ds]
        if fa is None or not r["complete"]:
            items[ds] = {"p": {v: None for v in VERS}, "cp": {v: [1.0, 1.0] for v in VERS}, "complete": False, "D_ok": False}; continue
        comps = list(r["opponents"].values())
        hs = [summ(fa[0] - c["D"] / 2, fa[1] - c["fixed"]["_d"] / 2, xb.B) for c in comps]
        p = {}
        for v in ("fixed_drop", "fixed_unfav"):
            tr = v.split("_")[1]
            p[v] = max(max(c["fixed"]["pos"]["p_" + tr] for c in comps), min(1.0, K * min(h["pos"]["p_" + tr] for h in hs)))
        p.update({"two_drop": None, "two_unfav": None})
        items[ds] = {"p": p, "cp": {v: [p[v] or 1.0, p[v] or 1.0] for v in VERS}, "complete": True, "D_ok": fa[0] > 0}
    fam = family(items, n_total=8, label=label)
    fam["resolution"] = {"K": K, "B": next(iter(xbs.values())).B, "smallest_p": K / (next(iter(xbs.values())).B + 1),
                         "first_holm_threshold": ALPHA / 8}
    return f16, fam


def an_x_sh39(xbs, prov, sel):
    """2.9 SH39: tuned full - tuned -trans joint with the fix 16 fixed-panel IUT (14 versions); SH49 on the tuned
    configuration (fixed version) with the registered 2,000 draws and, per SH108, 9,999 draws of the same learner stream
    (the first 2,000 rows of W are the 2,000-draw W); the 9,999-draw result decides the SH49 claim, the 2,000 result is
    reported with its resolution (14/2001 > 0.05/8)."""
    f16, half2000 = sh49_family(xbs, "probe:tuned", "probe:tuned_mtrans", UP_ALL, "SH49 tuned, B = 2,000")
    items = {}
    for ds, xb in xbs.items():
        A = compare(xb, "probe:tuned", "probe:tuned_mtrans", "pos")
        items[ds] = item_max([f16["benchmarks"][ds]["item"], A], ds)
    xbs9 = {ds: XBench(xb.kit, ds, xb.q, 9999, list(xb.ent.values()), None, xb.sel) for ds, xb in xbs.items()}
    w_same = all(bool((xbs9[ds].W[:xb.B] == xb.W).all()) for ds, xb in xbs.items())
    _, half9999 = sh49_family(xbs9, "probe:tuned", "probe:tuned_mtrans", UP_ALL, "SH49 tuned, B = 9,999 (SH108)")
    for xb9 in xbs9.values():
        MANIFEST["read"].extend(xb9.verified)
    return {"joint": family(items, n_total=8, label="SH39 tuned -trans with fix16 panel"),
            "sh49_tuned_B2000": half2000, "sh49_tuned_B9999": half9999,
            "sh108": {"first_2000_rows_of_W_identical": w_same, "decision": "sh49_tuned_B9999"}}


def an_x_finer(xbs, prov, sel):
    return {"probe_minus_finer": pair_family(xbs, "probe", "finer", "pos", "probe - causal FINER"),
            "note": "own family, outside the 11-opponent categories (fix 13)"}


def an_x_strict(xbs, prov, sel):
    """Fix 2 strict version and fix 21 alignment. The manifest lists the strict files with ids '<model>:strict' (extra) and the
    dispatcher output (aux id 'dispatch', p5/dispatch_top2.py); a finalist without strict files -> p = 1, median 0."""
    reg_main = registered(xbs, "main")
    b = aux_bytes("dispatch")
    disp = json.loads(b) if b is not None else None
    main = {lab: iut_family(xbs, "probe", fn, label="gt:s0") for lab, fn in (("all_cells", panel_all), ("deep_only", panel_deep))}
    up_all = {**{m: m for m in OPP}, "akt@tuned": "akt:tuned", "simplekt@tuned": "simplekt:tuned", "bestlrplus@full": "bestlrplus:full"}
    up_deep = {**{m: m for m in DEEP}, "akt@tuned": "akt:tuned", "simplekt@tuned": "simplekt:tuned"}
    f16 = {"all_cells": iut_family(xbs, "probe:tuned", lambda ds: up_all, label="fix16 all"),
           "deep_only": iut_family(xbs, "probe:tuned", lambda ds: up_deep, label="fix16 deep")}
    strict, align = {}, {}
    for lab, names in (("all_cells", OPP), ("deep_only", DEEP)):
        per, items, leads = {}, {}, []
        for ds, xb in xbs.items():
            base = reg_main[lab]["benchmarks"][ds]; top2 = [m for m in (base["strongest"], base["second"]) if m]
            opp, missing = {}, []
            for n in names:
                if n not in top2:
                    opp[n] = n
                elif n in BB:
                    opp[n] = f"{n}:tuned"
                elif n == "bestlrplus":
                    opp[n] = "bestlrplus:full"
                else:
                    opp[n] = f"{n}:strict"
                    if not all(xb.exists(f"{n}:strict", k) for k in range(5)):
                        missing.append(n)
            r = iut_x(xb, "probe:tuned", opp, f"strict:{lab}")
            if missing:
                r["item"] = dict(r["item"], complete=False); r["complete"] = False
            r["finalists"] = top2; r["missing_strict"] = missing
            per[ds] = r; items[ds] = r["item"]
            leads.append(r["lead"] if r["complete"] and r["lead"] is not None else 0.0)
        fam = family(items, n_total=8, label=f"fix2 strict {lab}"); fam["median_lead"] = float(np.median(leads))
        strict[lab] = {"benchmarks": per, "family": fam}
        rows = {}
        for ds in xbs:
            d_ = main[lab]["benchmarks"][ds]; f_ = f16[lab]["benchmarks"][ds]; s_ = per[ds]
            rows[ds] = {"default": {"strongest": d_["strongest"], "lead": d_["lead"], "pass": ds in main[lab]["family"]["robust_fixed"]},
                        "fix16_fixed": {"strongest": f_["strongest"], "lead": f_["lead"], "pass": ds in f16[lab]["family"]["robust_fixed"]},
                        "strict": {"finalists": s_["finalists"], "lead": s_["lead"], "pass": ds in fam["robust_fixed"],
                                   "missing": s_["missing_strict"]}}
        inter = [ds for ds, r in rows.items() if r["default"]["pass"] and r["fix16_fixed"]["pass"] and r["strict"]["pass"]]
        align[lab] = {"rows": rows, "observed_intersection": inter,
                      "note": "strict passes are conditional on finalists nominated by default post-T test AUC (fix 21)"}
    return {"dispatcher": disp, "strict": strict, "fix21_alignment": align}


def an_x_sh4(xbs, prov, sel):
    """SH4: PG version of the main comparison (descriptive); keys must equal the post-T events of the G analysis."""
    return {"pg": iut_family(xbs, "PG|probe", lambda ds: {m: f"PG|{m}" for m in OPP}, label="pg"),
            "note": "descriptive; panel coverage = complete opponents per benchmark (SH31 fold version checked by the manifest paths)"}


def an_x_sh48(xbs, prov, sel):
    """SH48: v1 full tree - current full tree (reference rerun) and current full tree - ablation, per benchmark; the pairing of
    variant folds to same-model full trees is given in the manifest by ids 'pair:<variant>' (extra)."""
    out = {"v1_minus_rerun": pair_family(xbs, "probe", "probe:ref", "two", "v1 full - reference rerun")}
    for v in ABL:
        out[f"paired_full_minus_{v}"] = pair_family(xbs, lambda ds, v=v: (f"pair:{v}" if all(xbs[ds].exists(f"pair:{v}", k)
                                                                                              for k in range(5)) else "probe:ref"),
                                                    f"probe:{v}", "pos" if v == "mtrans" else "two", f"paired full - {v}")
    return out


ANALYSES = {"x_main": ("main", an_x_main), "x_n1": ("n1", an_x_n1), "x_2x2": ("x2x2", an_x_2x2),
            "x_strata": ("strata", an_x_strata), "x_within": ("within", an_x_within), "x_calib": ("calib", an_x_calib),
            "x_seeds": ("seeds", an_x_seeds), "x_s8": ("s8", an_x_s8), "x_m8": ("m8", an_x_m8), "x_kc": ("kc", an_x_kc),
            "x_18": ("x18", an_x_18), "x_sh34": ("sh34", an_x_sh34), "x_sh15": ("sh15", an_x_sh15), "x_sh68": ("sh68", an_x_sh68),
            "x_c17": ("c17", an_x_c17), "x_n7": ("n7", an_x_n7), "x_sh39": ("sh39", an_x_sh39), "x_finer": ("finer", an_x_finer),
            "x_strict": ("strict", an_x_strict), "x_sh4": ("sh4", an_x_sh4), "x_sh48": ("sh48", an_x_sh48)}


# ================================================================ claim map (cross-check N1, round 13 fix 33, SH103-SH105)
TITLES = {
    ("A", "joint"): "Boosted Trees on Population Transition Statistics Outperform Published Knowledge-Tracing Models on {N} Benchmarks{H} Under a Global Time Split",
    ("A", "separate"): "Boosted Trees on Population Transition Statistics Outperform Published Knowledge-Tracing Models in Default and in Retuned Comparisons Under a Global Time Split{H}",
    ("B", "joint"): "Under a Global Time Split, a Feature-Based Model Outperforms Deep Knowledge-Tracing Models on {N} Benchmarks{H}",
    ("B", "separate"): "Under a Global Time Split, a Feature-Based Model Outperforms Deep Knowledge-Tracing Models in Default and in Retuned Comparisons{H}",
}
WORDS = {4: "Four of Eight", 5: "Five of Eight", 6: "Six of Eight", 7: "Seven of Eight", 8: "All Eight"}


def claim_map(cat, f, s9=None):
    """Fix 33: every number of the title and the abstract comes from one named panel (default, fixed upgrade, the joint
    default-and-upgrade test, the test-nominated strict version, the signed A3), and the abstract always states the joint
    result next to the separate ones. Title: a count only from the joint list and only when it reaches the tier threshold
    (A: >= 5 on the 11-opponent joint list; B: >= 4 on the deep joint list); otherwise the title says "in Default and in
    Retuned Comparisons" (each comparison passed on its own; no common benchmark set is claimed). The title never says
    "eight benchmarks" without a count. S9 enters the title only when confirmed (append 3 section 9.2).
    f: lists of benchmarks that pass (robust, fixed version) per panel, signed counts, and optional plug-in fields."""
    L = lambda k: None if f.get(k) is None else (len(f[k]) if isinstance(f[k], (list, tuple)) else f[k])
    out = {"tier": cat, "s9": s9, "slots": {}, "sentences": [], "title_key": None, "title": None}

    def slot(name, key, panel):
        out["slots"][name] = {"value": L(key), "benchmarks": f.get(key) if isinstance(f.get(key), (list, tuple)) else None,
                              "panel": panel, "field": key}
    deep = cat == "B"
    sfx = "deep" if deep else "all"
    slot("D", "default_all", "default panel, 11 opponents, fixed version")
    slot("Dr", "registered_default_all", "default panel, 11 opponents, signed two-level")
    slot("DB", "default_deep", "default deep panel, 10 opponents, fixed version")
    slot("DBr", "registered_default_deep", "default deep panel, signed two-level")
    slot("T", f"a3_fixed_{sfx}", "signed A3 (test-nominated top 2 replaced by S3 / full-grid versions), fixed version")
    slot("Tr", f"registered_tuned_{sfx}", "signed A3, two-level")
    slot("U", f"upgrade_{sfx}", "fix 16 fixed upgrade panel (11 or 10 defaults + tuned AKT, simpleKT [+ full-grid Best-LR+])")
    slot("J", f"joint_{sfx}", "fix 16 joint test: default and fixed upgrade on the same benchmark (max of the two IUT p, Holm 8)")
    slot("S", f"strict_{sfx}", "fix 2 strict version, conditional on test nomination")
    slot("Sc", f"strict_complete_{sfx}", "benchmarks whose nominated opponents were all retuned")
    slot("M", "median_lead", "signed median lead (all cells)")
    slot("Xn", "nots", "NO_TS probe against the 11 default opponents")
    slot("Xk", "kc", "KC-restricted probe against the 11 default opponents")
    slot("A2", "a2_fixed", "full - -trans, fixed version"); slot("A2r", "registered_a2", "full - -trans, signed")
    slot("S1a", "s1_akt", "S1 gain under G, AKT, significant and positive"); slot("S1s", "s1_simplekt", "S1 gain under G, simpleKT")
    if cat not in ("A", "B"):
        out["title_key"] = "C"; out["title"] = None
        out["sentences"].append({"key": "closure", "text": "Rule (C): no Paper 5. Default column {D} (signed {Dr}), deep {DB} (signed {DBr}); "
                                 "signed A3 {Tr}; A2 {A2r}.", "slots": ["D", "Dr", "DB", "DBr", "Tr", "A2r"]})
    else:
        thr = 5 if cat == "A" else 4; J = L(f"joint_{sfx}")
        mode = "joint" if J is not None and J >= thr else "separate"
        h = ""
        if s9 == "confirmed":
            h = " and a Held-Out Dataset" if mode == "joint" else ", Including on a Held-Out Dataset"
        out["title_key"] = f"{cat}.{mode}" + (".s9" if s9 == "confirmed" else "")
        out["title"] = TITLES[(cat, mode)].format(N=WORDS.get(J, ""), H=h)
        main = ("On reused test learners, the tree reached the pre-specified paired threshold against all eleven default models "
                "on {D} of 8 benchmarks ({Dr} of 8 under the registered two-level bootstrap; median lead {M} AUC points).") if not deep else (
                "On reused test learners, the tree reached the pre-specified paired threshold against all ten deep models on {DB} of 8 "
                "benchmarks ({DBr} of 8 under the registered two-level bootstrap); against all eleven models including Best-LR+ it did so on {D} of 8.")
        out["sentences"] += [
            {"key": "main", "text": main, "slots": ["D", "Dr", "M"] if not deep else ["DB", "DBr", "D"]},
            {"key": "parity", "text": "Without time features it did so on {Xn} of 8; using only the first knowledge component of each item, as the "
                                      "opponents do, on {Xk} of 8.", "slots": ["Xn", "Xk"]},
            {"key": "mechanism", "text": "Removing the transition statistics lowered the tree's AUC on {A2} of 8 benchmarks ({A2r} of 8 signed).",
             "slots": ["A2", "A2r"]},
            {"key": "signed_retuned", "text": "In the registered retuned comparison, where the tree and the two opponents with the highest default "
                                              "post-T AUC were retuned on pre-T validation data, it did so on {T} of 8 ({Tr} of 8 signed).",
             "slots": ["T", "Tr"]},
            {"key": "upgrade", "text": ("Against a fixed panel that adds retuned AKT and simpleKT and a fully grid-searched Best-LR+ to the eleven "
                                        "default models" if not deep else "Against a fixed panel that adds retuned AKT and simpleKT to the ten "
                                        "deep default models") + ", the retuned tree did so on {U} of 8.", "slots": ["U"]},
            {"key": "joint", "text": ("No single benchmark passed both the default and the fixed-panel comparison." if J == 0 else
                                      "On {J} of 8 benchmarks it passed both the default and the fixed-panel comparison."), "slots": ["J"]}]
        if L(f"strict_{sfx}") is not None:
            out["sentences"].append({"key": "strict", "text": "When the nominated opponents were themselves retuned, it did so on {S} of 8 (nominated "
                                     "opponents all retuned on {Sc} of 8 benchmarks; nominations used post-T test scores).", "slots": ["S", "Sc"]})
    s1a, s1s = L("s1_akt"), L("s1_simplekt")
    if s1a is not None:
        out["sentences"].append({"key": "plugin", "text": "Adding the same statistics to AKT and simpleKT improved the unchanged backbones on {S1a} "
                                 "and {S1s} of 8 benchmarks.", "slots": ["S1a", "S1s"]})
    n1 = f.get("n1")
    if n1:
        subj = n1.get("abstract_subject")
        out["slots"]["N1"] = {"value": (n1["n"][subj] if subj in BB else n1["n_union"]) if subj else None, "panel":
                              "N1 / SH89 16-item Holm; SH105 list of the named subject", "field": f"n1_lists.{subj}"}
        if subj in BB:
            out["sentences"].append({"key": "n1", "text": f"In an exploratory comparison, {'AKT' if subj == 'akt' else 'simpleKT'} with these "
                                     "statistics reached the nominal threshold against all eleven published models on {N1} of 8 benchmarks.",
                                     "slots": ["N1"]})
        elif subj == "at_least_one_backbone":
            out["sentences"].append({"key": "n1", "text": "In an exploratory comparison, at least one of the two enhanced backbones reached the "
                                     "nominal threshold against all eleven published models on {N1} of 8 benchmarks.", "slots": ["N1"]})
    for snt in out["sentences"]:
        txt = snt["text"]
        for name in snt["slots"]:
            v = out["slots"][name]["value"]
            txt = txt.replace("{" + name + "}", "untested" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v)))
        snt["filled"] = txt
    out["rules"] = {"title_needs_joint_at_least": {"A": 5, "B": 4}.get(cat), "joint_sentence_always_present": cat in ("A", "B"),
                    "fixed_upgrade_count_independent_of_strict": True}
    return out


def claim_fields(js):
    """Fields of claim_map from the outputs: js = {'x_main': ..., 'x_strict': ..., 'x_m8': ..., 'x_kc': ..., 'x_n1': ...}."""
    f = {}; xm = js.get("x_main")
    if xm:
        rob = lambda fam: fam["robust_fixed"]
        f.update(default_all=rob(xm["main_fixed"]["all_cells"]["family"]), default_deep=rob(xm["main_fixed"]["deep_only"]["family"]),
                 upgrade_all=rob(xm["fix16_fixed_panel"]["all_cells"]["family"]), upgrade_deep=rob(xm["fix16_fixed_panel"]["deep_only"]["family"]),
                 joint_all=rob(xm["fix16_fixed_panel"]["joint_default_and_fixed_all_cells"]),
                 joint_deep=rob(xm["fix16_fixed_panel"]["joint_default_and_fixed_deep_only"]),
                 a3_fixed_all=rob(xm["a3_fixed"]["all_cells"]["family"]), a3_fixed_deep=rob(xm["a3_fixed"]["deep_only"]["family"]),
                 a2_fixed=rob(xm["a2_fixed"]["mtrans"]["family"]))
        rr = xm["registered_recomputed"]
        f.update(registered_default_all=rr["main_family"]["all_cells"]["n_wins"], registered_default_deep=rr["main_family"]["deep_only"]["n_wins"],
                 registered_tuned_all=rr["tuned_family"]["all_cells"]["n_wins"], registered_tuned_deep=rr["tuned_family"]["deep_only"]["n_wins"],
                 median_lead=rr["main_family"]["all_cells"]["median_lead"], registered_a2=rr["s5_mtrans"]["n_significant"])
    xs = js.get("x_strict")
    if xs:
        for lab, sfx in (("all_cells", "all"), ("deep_only", "deep")):
            f[f"strict_{sfx}"] = xs["strict"][lab]["family"]["robust_fixed"]
            f[f"strict_complete_{sfx}"] = sum(1 for r in xs["strict"][lab]["benchmarks"].values() if not r.get("missing_strict"))
    if js.get("x_m8"):
        f["nots"] = js["x_m8"]["nots_iut"]["family"]["robust_fixed"]
    if js.get("x_kc"):
        f["kc"] = js["x_kc"]["kc_iut"]["family"]["robust_fixed"]
    if js.get("x_n1"):
        n = js["x_n1"]
        f["s1_akt"] = n["s1_fixed"]["gain_G_akt"]["family"]["robust_fixed_positive"]
        f["s1_simplekt"] = n["s1_fixed"]["gain_G_simplekt"]["family"]["robust_fixed_positive"]
        f["n1"] = n["n1"]["sixteen"]["family"]["n1_lists"]
    cat = xm["registered_recomputed"]["decide"]["final"] if xm else None
    return cat, f


# ================================================================ SH64: recomputation of the 24 tuning selections
def rank_auc(p, y):
    """Mann-Whitney AUC from average ranks (independent of sklearn's ROC integration)."""
    from scipy.stats import rankdata
    r = rankdata(p); n1 = float((y > 0.5).sum()); n0 = float(len(y) - n1)
    return (r[y > 0.5].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 > 0 and n0 > 0 else np.nan


def an_sh64(kit, man, selection_path=None):
    """SH64 (append 4 section 1.3 step 3): from the fold-0 validation predictions only, recompute each selection with the
    registered order (validation AUC; smaller learning rate / depth; default dropout / colsample), then numeric ascending
    (SH42); check that the nine candidates score the same validation keys and labels (AC10), that the selection
    equals the configuration run on folds 1-4 and the 'setting' fields of tune_selection.json. No AUC value is written."""
    kit = Path(kit); groups = {}; read = []
    for e in man["entries"]:
        if e["kind"] != "valid":
            continue
        b = (kit / e["path"]).read_bytes()
        if len(b) != e["size"] or sha256_bytes(b) != e["sha256"]:
            raise SystemExit(f"{e['path']}: SHA-256 differs from the manifest")
        read.append({"file": e["path"], "id": e["id"], "fold": e["fold"], "size": e["size"], "mtime": e["mtime"], "sha256": e["sha256"]})
        A = np.load(io.BytesIO(b), allow_pickle=False); name = Path(e["path"]).name
        if e["id"] == "valid:probe":
            m = re.match(r"(.+_gt\d+)_question_p5tune_d(\d+)_c([0-9.]+)_valid_fold0\.npy$", name)
            key = (m[1], "probe"); cfg = (m[2], m[3]); order = (-int(m[2]), m[3] == "0.7", -float(m[3]))
        else:
            m = re.match(r"(.+_gt\d+)_(akt|simplekt)_none_p5tune_lr([0-9.e-]+)_do(def|[0-9.]+)_valid_fold0\.npy$", name)
            key = (m[1], m[2]); cfg = (m[3], m[4]); order = (-float(m[3]), m[4] == "def", -(0.0 if m[4] == "def" else float(m[4])))
        groups.setdefault(key, []).append((cfg, order, A))
    sel_file = None
    for e in man["entries"]:
        if e["id"] == "tune_selection":
            b = (kit / e["path"]).read_bytes()
            if sha256_bytes(b) != e["sha256"]:
                raise SystemExit("tune_selection.json: SHA-256 differs from the manifest")
            read.append({"file": e["path"], "id": e["id"], "fold": None, "size": e["size"], "mtime": e["mtime"], "sha256": e["sha256"]})
            js = json.loads(b); sel_file = {k: tuple(v["setting"]) for k, v in js.items()}   # only the 'setting' fields are used
    stage2 = man.get("selection_from_stage2_files", {})
    rows = {}
    for (d, mo), cands in sorted(groups.items()):
        keys_same = all(c[2].shape == cands[0][2].shape and (c[2][:2] == cands[0][2][:2]).all() and (c[2][3] == cands[0][2][3]).all()
                        for c in cands)
        scored = sorted(((rank_auc(c[2][2], c[2][3]), c[1], c[0]) for c in cands), key=lambda x: (x[0], x[1]), reverse=True)
        best = scored[0]; near = len(scored) > 1 and abs(scored[0][0] - scored[1][0]) < 1e-12
        ds = d.rsplit("_gt", 1)[0]
        st2 = stage2.get(mo, {}).get(ds)
        rows[f"{d}|{mo}"] = {"n_candidates": len(cands), "same_validation_keys_and_labels": bool(keys_same),
                             "recomputed": list(best[2]), "stage2_files": list(st2) if st2 else None,
                             "selection_file": list(sel_file[f"{d}|{mo}"]) if sel_file and f"{d}|{mo}" in sel_file else None,
                             "exact_tie_with_runner_up": bool(near)}
        r = rows[f"{d}|{mo}"]
        r["agree"] = bool(r["recomputed"] == r["stage2_files"] and (r["selection_file"] is None or r["recomputed"] == r["selection_file"]))
    return {"rows": rows, "n": len(rows), "n_agree": sum(r["agree"] for r in rows.values()),
            "n_same_keys": sum(r["same_validation_keys_and_labels"] for r in rows.values()), "_inputs_read": read}


# ================================================================ label-free data audits (no model output is read)
def read_seq(path, cols):
    df = pd.read_csv(path, usecols=lambda c: c in cols)
    return df


def arr(s, typ=float):
    return np.array([typ(float(v)) for v in str(s).split(",")])


def audit_m16(kit, ds, q="70"):
    """M16: recompute T with the v1 generator rule (make_gt.py: the q-quantile of the valid training/validation event times),
    rebuild the G training prefixes (rows cut at the first position at or after T, rows shorter than 3 dropped) and compare
    them with the stored G file; post-T candidate keys of the test file (position >= 1, question >= 0, selectmask 1, time >= T)
    with their digest; events exactly at floor(T); EdNet with T = 1562122780904 and the stored 1562122780904.3. Responses are
    used only as the validity flag r >= 0, as in make_gt.py; no response value enters any output."""
    kit = Path(kit); src = kit / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds)
    gdir = kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}"
    info = json.load(open(gdir / "gt_info.json"))
    tv = pd.read_csv(src / "train_valid_sequences_quelevel.csv")
    col = "asof_time" if "asof_time" in tv.columns else "timestamps"
    times = [arr(s) for s in tv[col]]; qs = [arr(s) for s in tv["questions"]]; rs = [arr(s) for s in tv["responses"]]
    ev = np.concatenate([t[(qq >= 0) & (r >= 0) & (t >= 0)] for t, qq, r in zip(times, qs, rs)])
    T = float(np.quantile(ev, float(q) / 100)); Tst = float(info["T"])
    out = {"T_recomputed": repr(T), "T_stored": repr(Tst), "T_equal": T == Tst, "time_column": col}
    Ts = {"stored": Tst}
    if ds == "ednet":
        Ts["integer_1562122780904"] = 1562122780904.0
    te = pd.read_csv(src / "test_sequences_quelevel.csv")
    tcol = "asof_time" if "asof_time" in te.columns else "timestamps"
    tt = [arr(s) for s in te[tcol]]; tq = [arr(s) for s in te["questions"]]
    sm = [arr(s) for s in te["selectmasks"]] if "selectmasks" in te.columns else [np.ones(len(x)) for x in tq]
    rebuilt = {}
    for nm, Tv in Ts.items():
        rows = []
        for i, (t, qq) in enumerate(zip(times, qs)):
            valid = qq >= 0; bad = np.flatnonzero(valid & ((t >= Tv) | (t < 0)))
            L = int(bad[0]) if len(bad) else int(valid.sum())
            if L < 3:
                continue
            qv = str(tv.at[i, "questions"]).split(","); tw = str(tv.at[i, col]).split(",")
            rows.append((int(tv.at[i, "fold"]), int(tv.at[i, "uid"]), ",".join(qv[:L] + ["-1"] * (len(qv) - L)),
                         ",".join(tw[:L] + ["-1"] * (len(tw) - L))))
        rebuilt[nm] = sorted(rows)
        h = hashlib.sha256("\n".join("|".join(map(str, r)) for r in rebuilt[nm]).encode()).hexdigest()
        keys = [(r, p_) for r in range(len(tt)) for p_ in range(1, len(tt[r])) if tq[r][p_] >= 0 and sm[r][p_] > 0 and tt[r][p_] >= Tv]
        hk = hashlib.sha256("\n".join(f"{a},{b}" for a, b in keys).encode()).hexdigest()
        fl = math.floor(Tv)
        out[nm] = {"T": repr(Tv), "kept_rows": len(rebuilt[nm]), "prefix_digest": h, "scored_candidate_keys": len(keys),
                   "scored_key_digest": hk,
                   "train_valid_events_at_floor_T": int(sum(int(((t == fl) & (qq >= 0)).sum()) for t, qq in zip(times, qs))),
                   "test_events_at_floor_T": int(sum(int(((t == fl) & (qq >= 0)).sum()) for t, qq in zip(tt, tq)))}
    gt = pd.read_csv(gdir / "train_valid_sequences_quelevel.csv")
    gcol = "asof_time" if "asof_time" in gt.columns else "timestamps"
    stored = sorted((int(r[0]), int(r[1]), str(r[2]), str(r[3])) for r in zip(gt["fold"], gt["uid"], gt["questions"], gt[gcol]))
    out["g_train_file_rows"] = len(stored)
    out["g_train_file_equals_rebuild"] = stored == rebuilt["stored"]
    if ds == "ednet":
        a, b = out["stored"], out["integer_1562122780904"]
        out["ednet_masks_identical"] = a["scored_key_digest"] == b["scored_key_digest"] and a["prefix_digest"] == b["prefix_digest"]
    return out



def audit_m14d(kit, ds, q="70"):
    """M14 (data part): whole-learner folds, test learners disjoint from training learners, every G training event before T."""
    kit = Path(kit); info = json.load(open(kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json")); T = float(info["T"])
    gt = pd.read_csv(kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "train_valid_sequences_quelevel.csv")
    src = kit / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds)
    te = pd.read_csv(src / "test_sequences_quelevel.csv", usecols=["uid"])
    col = "asof_time" if "asof_time" in gt.columns else "timestamps"
    per_uid = gt.groupby("uid")["fold"].nunique()
    late = sum(int(((arr(t) >= T) & (arr(qq) >= 0)).sum()) for t, qq in zip(gt[col], gt["questions"]))
    return {"learners_in_more_than_one_fold": int((per_uid > 1).sum()),
            "test_learners_also_in_training": int(len(set(te["uid"]) & set(gt["uid"]))),
            "training_events_at_or_after_T": late, "rows_per_fold": gt["fold"].value_counts().sort_index().to_dict(),
            "learners_per_fold": gt.groupby("fold")["uid"].nunique().to_dict()}


def audit_sh25(kit, ds, q="70"):
    """SH25: items never in a fold's training rows, split by first record before T (anywhere) or at/after T; coverage."""
    kit = Path(kit); info = json.load(open(kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json")); T = float(info["T"])
    src = kit / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds)
    first = {}
    for f in ("train_valid_sequences_quelevel.csv", "test_sequences_quelevel.csv"):
        df = pd.read_csv(src / f); col = "asof_time" if "asof_time" in df.columns else "timestamps"
        for t, qq in zip(df[col], df["questions"]):
            t, qq = arr(t), arr(qq, int)
            for a, b in zip(qq, t):
                if a >= 0 and (a not in first or b < first[a]):
                    first[a] = b
    ts = TrainStats(kit, ds, q); te = pd.read_csv(src / "test_sequences_quelevel.csv")
    col = "asof_time" if "asof_time" in te.columns else "timestamps"
    out = {}
    for k in range(5):
        ic, _ = ts.counts(k); n0 = nb_ = na = tot = 0
        for t, qq in zip(te[col], te["questions"]):
            t, qq = arr(t), arr(qq, int)
            for p_ in range(1, len(qq)):
                if qq[p_] < 0 or t[p_] < T:
                    continue
                tot += 1
                if ic.get(int(qq[p_]), 0) == 0:
                    n0 += 1
                    if first.get(int(qq[p_]), np.inf) < T:
                        nb_ += 1
                    else:
                        na += 1
        out[k] = {"post_T_positions": tot, "unseen_in_training": n0, "first_record_before_T": nb_, "first_record_at_or_after_T": na}
    return out


def audit_sh32(kit, ds="xes3g5m", q="70"):
    """SH32: learners whose 201st interaction (all rows of the standard files, time order) lies before T, at/after T, or none."""
    kit = Path(kit); info = json.load(open(kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json")); T = float(info["T"])
    src = kit / "ours_data" / ds; hist = {}
    gt_uids = set(pd.read_csv(kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "train_valid_sequences_quelevel.csv", usecols=["uid"])["uid"])
    test_uids = set(pd.read_csv(src / "test_sequences_quelevel.csv", usecols=["uid"])["uid"])
    for f in ("train_valid_sequences_quelevel.csv", "test_sequences_quelevel.csv"):
        df = pd.read_csv(src / f, usecols=["uid", "questions", "timestamps"])
        for u, t, qq in zip(df["uid"], df["timestamps"], df["questions"]):
            t, qq = arr(t), arr(qq, int); hist.setdefault(int(u), []).append(t[qq >= 0])
    out = {}
    for grp, us in (("fitting_and_donors", gt_uids), ("test", test_uids)):
        b = a = none = 0
        for u in us:
            t = np.sort(np.concatenate(hist.get(int(u), [np.zeros(0)])))
            if len(t) < 201:
                none += 1
            elif t[200] < T:
                b += 1
            else:
                a += 1
        out[grp] = {"201st_before_T": b, "201st_at_or_after_T": a, "fewer_than_201": none}
    return out


def audit_x17(kit, ds, q="70"):
    """Fix 17 (counts): training/validation labels by row time relative to T, scored events by time, and the share of equal
    adjacent timestamps in the full test file (time-field semantics are listed in append 5, not inferred here)."""
    kit = Path(kit); info = json.load(open(kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json")); T = float(info["T"])
    gt = pd.read_csv(kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "train_valid_sequences_quelevel.csv")
    src = kit / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds)
    te = pd.read_csv(src / "test_sequences_quelevel.csv"); col = "asof_time" if "asof_time" in gt.columns else "timestamps"
    n_before = n_after = n_unknown = 0
    for t, qq in zip(gt[col], gt["questions"]):
        t, qq = arr(t), arr(qq, int); v = qq >= 0
        n_before += int(((t < T) & (t >= 0) & v).sum()); n_after += int(((t >= T) & v).sum()); n_unknown += int(((t < 0) & v).sum())
    s_after = s_before = eq = adj = 0
    for t, qq in zip(te[col], te["questions"]):
        t, qq = arr(t), arr(qq, int); v = qq >= 0
        s_after += int(((t >= T) & v)[1:].sum()); s_before += int(((t < T) & v)[1:].sum())
        vv = v[1:] & v[:-1]; adj += int(vv.sum()); eq += int(((t[1:] == t[:-1]) & vv).sum())
    return {"train_valid_labels_row_time_before_T": n_before, "train_valid_at_or_after_T": n_after, "train_valid_time_missing": n_unknown,
            "test_positions_at_or_after_T": s_after, "test_positions_before_T": s_before,
            "full_test_equal_adjacent_time_share": eq / adj if adj else None}


def audit_x20(kit, ds, q="70"):
    """Fix 20 (counts): distinct questions per test learner before T; learners with >= 50 distinct questions before T."""
    kit = Path(kit); info = json.load(open(kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json")); T = float(info["T"])
    src = kit / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds)
    te = pd.read_csv(src / "test_sequences_quelevel.csv"); col = "asof_time" if "asof_time" in te.columns else "timestamps"
    d = {}
    for u, t, qq in zip(te["uid"], te[col], te["questions"]):
        t, qq = arr(t), arr(qq, int); d.setdefault(int(u), set()).update(qq[(qq >= 0) & (t < T)].tolist())
    n = np.array([len(v) for v in d.values()])
    return {"test_learners": int(len(n)), "distinct_before_T_quantiles": np.quantile(n, [0, .25, .5, .75, 1]).tolist() if len(n) else None,
            "ge50_distinct_before_T": int((n >= 50).sum())}


AUDITS = {"m16": audit_m16, "m14d": audit_m14d, "sh25": audit_sh25, "sh32": audit_sh32, "x17": audit_x17, "x20": audit_x20}


# ================================================================ main
def gate(kit, fixture):
    """Cross-check M-2: nothing is read before appends 3 and 5 are stamped (p5/prereg)."""
    kit = Path(kit)
    if fixture:
        if not (kit / "SYNTHETIC_KIT").exists():
            raise SystemExit("--fixture needs a synthetic kit (marker file SYNTHETIC_KIT)")
        return {"fixture": True}
    found = {}
    for pat in GATE:
        hits = sorted(kit.glob(pat))
        if not hits:
            raise SystemExit(f"gate (cross-check M-2): no stamped file {pat}; nothing is read")
        found[pat] = [{"file": str(h.relative_to(kit)), "sha256": sha256_file(h), "mtime": iso(h.stat().st_mtime)} for h in hits]
    return found


def credential(log, line):
    if log:
        with open(log, "a") as fh:
            fh.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kit"); ap.add_argument("cmd", choices=["manifest", "run", "audit", "sh64", "replay", "claims"])
    ap.add_argument("--set"); ap.add_argument("--analysis"); ap.add_argument("--manifest"); ap.add_argument("--out", required=True)
    ap.add_argument("--q", default="70"); ap.add_argument("--B", type=int, default=2000); ap.add_argument("--extra")
    ap.add_argument("--cutoff", default=CUTOFF); ap.add_argument("--log", default=""); ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--datasets", default=""); ap.add_argument("--registered"); ap.add_argument("--selection")
    ap.add_argument("--main"); ap.add_argument("--prov")
    for k in ("x-main", "x-strict", "x-m8", "x-kc", "x-n1"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--s9", choices=["confirmed", "not_confirmed", "behind", "untested"], default="untested")
    a = ap.parse_args()
    kit = Path(a.kit)
    if a.cmd == "claims":                                  # fix 33: title and abstract fields from the frozen outputs
        g = gate(kit, a.fixture)
        js, src = {}, {}
        for k in ("x_main", "x_strict", "x_m8", "x_kc", "x_n1"):
            path = getattr(a, k)
            if path:
                js[k] = json.load(open(path)); src[k] = {"file": path, "sha256": sha256_file(path)}
        cat, f = claim_fields(js)
        res = claim_map(cat, f, a.s9)
        res["_meta"] = {"script_sha256": sha256_file(__file__), "inputs": src, "gate": g, "s9": a.s9, "host": socket.gethostname()}
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        fn = out / "p5x_claims.json"; json.dump(clean(res), open(fn, "w"), indent=1)
        credential(a.log, f"{datetime.datetime.now().isoformat(timespec='seconds')} p5_ext.py claims sha256={res['_meta']['script_sha256']} "
                          f"inputs={';'.join(v['sha256'][:12] for v in src.values())} output={fn} output_sha256={sha256_file(fn)}")
        print(f"{fn.name} written"); return
    if a.cmd == "manifest":
        extra = json.load(open(a.extra)) if a.extra else None
        build_manifest(kit, a.set, a.out, a.q, extra, a.cutoff); return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "audit":                                   # label-free data audits: no model output, no gate needed
        dss = a.datasets.split(",") if a.datasets else (["xes3g5m"] if a.analysis == "sh32" else DS8)
        res = {ds: AUDITS[a.analysis](kit, ds, a.q) for ds in dss}
        res["_meta"] = {"audit": a.analysis, "script_sha256": sha256_file(__file__), "datasets": dss, "host": socket.gethostname(),
                        "job": os.environ.get("SLURM_JOB_ID", "-"),
                        "reads": "data files under ours_data and pykt-toolkit/data only; no model output"}
        fn = out / f"p5x_audit_{a.analysis}.json"; json.dump(clean(res), open(fn, "w"), indent=1)
        print(f"{fn.name} written"); return
    g = gate(kit, a.fixture)
    man = json.load(open(a.manifest)); man_sha = sha256_file(a.manifest)
    if man.get("stop"):
        raise SystemExit("the manifest records stop conditions; nothing is read")
    MANIFEST.update(kit=str(kit), entries=man["entries"], read=[])
    t0 = datetime.datetime.now(); xbs = {}
    if a.cmd == "sh64":
        res = an_sh64(kit, man, a.selection)
        tag = "sh64"
    else:
        dss = a.datasets.split(",") if a.datasets else sorted({e["ds"] for e in man["entries"] if e["ds"] in ORDER},
                                                               key=ORDER.index)
        sel = {k: {ds: tuple(v) for ds, v in d.items()} for k, d in man.get("selection_from_stage2_files", {}).items()}
        if a.cmd == "run" and a.analysis == "x_main" and not a.fixture and not a.prov:
            raise SystemExit("x_main requires the separately maintained original provenance via --prov")
        prov = json.load(open(a.prov)) if a.prov else DEFAULT_PROV
        if a.cmd == "replay":                              # fix 12: the registered analysis recomputed from verified inputs
            regjs = json.load(open(a.registered)); fz = regjs.get("_meta", {}).get("freeze_before")
            freeze = datetime.datetime.strptime(fz, "%Y-%m-%d %H:%M").timestamp() if fz else None   # as p5_compare parses it
            xbs = {ds: XBench(kit, ds, a.q, a.B, man["entries"], freeze, sel) for ds in dss}
            mj = json.load(open(a.main)) if a.analysis in ("tuned", "s4") else None
            sj = {k: {"setting": v["setting"]} for k, v in json.load(open(a.selection)).items()} if a.analysis == "tuned" else None
            res_new = registered(xbs, a.analysis, main_json=mj, sel_json=sj)
            diffs = diff_json(clean(res_new), clean({k: v for k, v in regjs.items() if k != "_meta"}))
            res = {"analysis": a.analysis, "registered_file": a.registered, "registered_sha256": sha256_file(a.registered),
                   "n_differences": len(diffs), "differences": diffs[:200], "replay_identical": len(diffs) == 0}
            tag = f"replay_{a.analysis}"
        else:
            set_name, fn_ = ANALYSES[a.analysis]
            if man["set"] != set_name:
                raise SystemExit(f"analysis {a.analysis} needs a manifest of set {set_name}, got {man['set']}")
            xbs = {ds: XBench(kit, ds, a.q, a.B, man["entries"], None, sel) for ds in dss}
            res = fn_(xbs, prov, sel)
            tag = a.analysis
    inputs = [x for xb in xbs.values() for x in xb.verified] + MANIFEST["read"] + res.pop("_inputs_read", [])
    meta = {"analysis": tag, "script_sha256": sha256_file(__file__), "p5_compare_sha256": P5_COMPARE_SHA256, "B": a.B, "q": a.q,
            "manifest": a.manifest, "manifest_sha256": man_sha, "gate": g, "start": t0.isoformat(timespec="seconds"),
            "end": datetime.datetime.now().isoformat(timespec="seconds"), "host": socket.gethostname(),
            "job": os.environ.get("SLURM_JOB_ID", "-")}
    res["_meta"] = meta
    fn = out / f"p5x_{tag}.json"; json.dump(clean(res), open(fn, "w"), indent=1)
    fi = out / f"p5x_inputs_{tag}.json"; json.dump(inputs, open(fi, "w"), indent=1)
    credential(a.log, f"{meta['end']} p5_ext.py {tag} sha256={meta['script_sha256']} job={meta['job']} host={meta['host']} "
                      f"manifest={a.manifest} manifest_sha256={man_sha} output={fn} output_sha256={sha256_file(fn)} "
                      f"inputs={len(inputs)} inputs_sha256={sha256_file(fi)}")
    print(f"{fn.name} written ({len(inputs)} verified input reads listed in {fi.name})")


def diff_json(a, b, path="", tol=1e-9):
    """Fix 12: differences between a recomputed and a registered JSON (numbers within tol)."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing on one side")
            else:
                out += diff_json(a[k], b[k], f"{path}/{k}", tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out += diff_json(x, y, f"{path}[{i}]", tol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if not (abs(a - b) <= tol or (a != a and b != b)):
            out.append(f"{path}: {a!r} vs {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
    return out


if __name__ == "__main__":
    main()
