"""Offline CPU test. From the source root run python -I -B p5/test_p5_compare.py.
No positional arguments. Synthetic inputs and derived files live only in a new temporary directory.

Synthetic fixture tests of p5/p5_compare.py (registration section 9). No real data or result file is read.

Builds a synthetic kit (8 benchmarks with the registered names, 40 test learners each, one row per learner, times before
and after T), writes prediction files whose statistics are known in advance, runs p5_compare.py and checks:
 1  perfect probe vs constant opponents: D = +50.00 exactly, interval [50, 50], p = 1/(B+1)
 2  intersection-union: one opponent equal to the probe -> p_b = 1 -> no win, although every other p is minimal
 3  Holm: wins and adjusted p of the main family; holm() on a hand-computed example
 4  missing cell: an opponent without fold 4 -> benchmark incomplete, not a win, lead enters the median as 0
 5  all cells / unread cells / deep-only: different opponent sets give the expected wins and strongest opponents
 6  independent recomputation of the two-level bootstrap (sklearn weighted AUC, same random streams) on random scores
 7  key / label assertion: a file with one post-T event fewer stops the run
 8  FREEZE_BEFORE: a file written "after" the freeze is treated as missing
 9  s5 (one-sided Holm for -trans), s1 (gain under G minus gain under S, seeds paired) and s2 (interaction) on known values
10  decide: categories A / B / C from constructed main, tuned and s5 outputs

"""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ != "__main__" or len(sys.argv) != 1:
    raise SystemExit("Run the offline test as a script without arguments")
_test_space = TemporaryDirectory(prefix="kt-check-")
W = Path(_test_space.name).resolve()
sys.dont_write_bytecode = True
os.environ.update(NUMBA_CACHE_DIR=str(W / "cache"), CUDA_VISIBLE_DEVICES="", XGB_DEVICE="cpu",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1")
for _option in ("FREEZE_BEFORE", "KT_KINDS", "DROP", "KEEP_ONLY", "TS_SHIFT", "NO_IDORDER", "NO_TS", "TCUT",
                "ASOF_BLOCKS", "ASOF_MODE", "ASOF_SEED", "INSAMPLE", "LEARNER", "FOLDS", "QM_TRAIN_ONLY",
                "QTE_KC_BACKOFF", "P5_KC_FIRST", "P5_KC_UNKNOWN", "P5_MERGE_R", "P5_CONST", "P5_NEUTRAL7"):
    os.environ.pop(_option, None)

import json
import shutil
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ours")); sys.path.insert(0, str(HERE))
import p5_compare as P  # noqa: E402

PY = sys.executable; B = 2000
OK = []


def check(name, cond, info=""):
    OK.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)


rng = np.random.default_rng(7)
NL, L, T = 40, 30, 1000.0


def make_kit(kit):
    """test files: learner u has one row with L positions, times 0..L-1 scaled so that positions >= 10 are after T."""
    data = {}
    for ds in P.DS8 + ["junyi2015"]:
        src = kit / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds); src.mkdir(parents=True)
        (kit / "pykt-toolkit" / "data" / f"{ds}_gt70").mkdir(parents=True)
        json.dump({"T": T}, open(kit / "pykt-toolkit" / "data" / f"{ds}_gt70" / "gt_info.json", "w"))
        col = "asof_time" if ds == "assist2009" else "timestamps"
        lines = [f"fold,uid,questions,concepts,responses,{col},selectmasks"]
        Y = rng.integers(0, 2, size=(NL, L))
        for u in range(NL):
            ts = [str(int(t * 100)) for t in range(L)]           # 0, 100, ..., positions >= 10 have time >= T
            q = ",".join(str(int(x)) for x in rng.integers(0, 20, L))
            lines.append(f"-1,{100 + u},\"{q}\",\"{q}\",\"{','.join(map(str, Y[u]))}\",\"{','.join(ts)}\",\"{','.join(['1'] * L)}\"")
        (src / "test_sequences_quelevel.csv").write_text("\n".join(lines) + "\n")
        data[ds] = Y
    return data


def keys(Y):
    ro, po = np.meshgrid(np.arange(NL), np.arange(1, L), indexing="ij")
    return ro.ravel(), po.ravel(), Y[ro.ravel(), po.ravel()].astype(float)


def write(path, Y, kind, seed=0):
    ro, po, y = keys(Y)
    if kind == "perfect":
        p = y.copy()
    elif kind == "const":
        p = np.full(len(y), 0.5)
    else:                                                      # random scores, weakly informative
        r = np.random.default_rng(seed); p = np.clip(0.5 + 0.15 * (y - 0.5) + r.normal(0, 0.2, len(y)), 0.01, 0.99)
    path.parent.mkdir(parents=True, exist_ok=True); np.save(path, np.stack([ro, po, p, y]))


def fname(kit, ds, model, f, arm="gt"):
    R = kit / "ours_results"; d = ds + ("_gt70" if arm == "gt" else "")
    if model == "probe":
        return (R / "gt" / f"{d}_question_s_full_test_fold{f}.npy") if arm == "gt" else (R / "strict" / f"{ds}_question_s_full_test_fold{f}.npy")
    if model == "bestlrplus":
        return R / "gt_bestlr" / f"{d}_question_bestlrplus_test_fold{f}.npy"
    if model == "iekt":
        return R / "p5" / "iekt" / "plugin_pred" / f"{d}_iekt_none_p5_test_fold{f}.npy"
    return R / "gt" / "plugin_pred" / f"{d}_{model}_none_test_fold{f}.npy"


def run(kit, analysis, out, extra=(), env=None):
    e = dict(os.environ); e.update(env or {})
    return subprocess.run([PY, "-I", "-B", str(HERE / "p5_compare.py"), str(kit), "--analysis", analysis, "--out", str(out), "--B", str(B), *extra],
                          capture_output=True, text=True, env=e)


# ---------------------------------------------------------------- main scenario
kit = W / "kit"; Y = make_kit(kit)
spec = {ds: {m: "const" for m in P.OPP} for ds in P.DS8}
spec["assist2017"]["akt"] = "perfect"            # a read opponent ties the probe: all cells no win, unread cells win
spec["algebra2005"]["bestlrplus"] = "perfect"    # Best-LR+ ties: all cells no win, deep-only win (read cell on algebra2005)
spec["assist2012"]["iekt"] = "perfect"           # an unread deep opponent ties: no win in any version
spec["xes3g5m"]["bestlrplus"] = "perfect"        # probe constant there (below): behind
for ds in P.DS8:
    for f in range(5):
        write(fname(kit, ds, "probe", f), Y[ds], "const" if ds == "xes3g5m" else "perfect")
        for m in P.OPP:
            if ds == "bridge2algebra2006" and m == "cokt" and f == 4:
                continue                          # missing cell
            write(fname(kit, ds, m, f), Y[ds], spec[ds][m])
r = run(kit, "main", W / "out_main")
check("main runs", r.returncode == 0, r.stderr[-500:])
M = json.load(open(W / "out_main" / "p5_main.json"))
A, U, D = M["all_cells"], M["unread_cells"], M["deep_only"]
c = A["benchmarks"]["assist2009"]["opponents"]["dkt"]["contrast"]
check("1 perfect vs constant: D = 50.00, CI [50, 50], p = 1/(B+1)",
      abs(c["D"] - 50) < 1e-9 and abs(c["ci"][0] - 50) < 1e-9 and abs(c["ci"][1] - 50) < 1e-9 and abs(c["p_pos"] - 1 / (B + 1)) < 1e-12,
      f"{c['D']} {c['ci']} {c['p_pos']}")
b12 = A["benchmarks"]["assist2012"]
check("2 intersection-union: tie with iekt -> p_b = 1, no win, strongest = iekt",
      b12["p_iut"] == 1.0 and not b12["win"] and b12["strongest"] == "iekt", f"{b12['p_iut']} {b12['strongest']}")
check("3 Holm: all-cell wins = assist2009, nips_task34, ednet; adjusted p = 3/(B+1)*... monotone",
      sorted(A["family"]["wins"]) == ["assist2009", "ednet", "nips_task34"]
      and all(abs(A["benchmarks"][b]["p_holm"] - 8 / (B + 1)) < 1e-12 for b in ["assist2009", "ednet", "nips_task34"]),
      f"{A['family']['wins']} {[A['benchmarks'][b]['p_holm'] for b in ['assist2009', 'ednet', 'nips_task34']]}")
h = P.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
check("3 holm() hand example", all(abs(h[k] - v) < 1e-12 for k, v in {"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06}.items()), str(h))
bb = A["benchmarks"]["bridge2algebra2006"]
check("4 missing cell: bridge incomplete, not a win, cokt complete=False",
      (not bb["complete"]) and (not bb["win"]) and bb["opponents"]["cokt"]["complete"] is False and "bridge2algebra2006" in A["family"]["incomplete"])
check("4 median lead with incomplete -> 0: all cells median 0.0 ([-50,0,0,0,0,50,50,50])", abs(A["family"]["median_lead"] - 0.0) < 1e-9,
      str(A["family"]["median_lead"]))
check("5 unread cells: wins = assist2017, algebra2005, assist2009, nips_task34, ednet",
      sorted(U["family"]["wins"]) == sorted(["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet"]), str(U["family"]["wins"]))
check("5 deep only: wins = algebra2005, assist2009, nips_task34, ednet",
      sorted(D["family"]["wins"]) == sorted(["algebra2005", "assist2009", "nips_task34", "ednet"]), str(D["family"]["wins"]))
check("5 strongest opponents: assist2017 akt, algebra2005 bestlrplus, xes3g5m bestlrplus",
      A["benchmarks"]["assist2017"]["strongest"] == "akt" and A["benchmarks"]["algebra2005"]["strongest"] == "bestlrplus"
      and A["benchmarks"]["xes3g5m"]["strongest"] == "bestlrplus")
check("5 scope clause: probe behind on xes3g5m only", A["family"]["behind"] == ["xes3g5m"], str(A["family"]["behind"]))
inp = json.load(open(W / "out_main" / "p5_inputs_main.json"))
check("input manifest lists every file once with sha256", len(inp) == len({x["file"] for x in inp}) and all(len(x["sha256"]) == 64 for x in inp),
      f"{len(inp)} files")

# ---------------------------------------------------------------- 11 tuned analysis (A3 / B): tuned probe and tuned two strongest
R = kit / "ours_results"; sel = {}
for ds in P.DS8:
    sel[f"{ds}_gt70|probe"] = {"setting": ["6", "0.5"]}
    sel[f"{ds}_gt70|akt"] = {"setting": ["0.0003", "0.25"]}; sel[f"{ds}_gt70|simplekt"] = {"setting": ["0.001", "def"]}
    for f in range(5):
        write(R / "p5" / "probe_tune" / f"{ds}_gt70_question_p5tune_d6_c0.5_test_fold{f}.npy", Y[ds], "perfect")
        write(R / "p5" / "tune" / "plugin_pred" / f"{ds}_gt70_akt_none_p5tune_lr0.0003_do0.25_test_fold{f}.npy", Y[ds], "const")
        write(R / "p5" / "tune" / "plugin_pred" / f"{ds}_gt70_simplekt_none_p5tune_lr0.001_dodef_test_fold{f}.npy", Y[ds], "const")
        write(R / "p5" / "factorial" / f"{ds}_gt70_question_p5x_lr_blr_full_test_fold{f}.npy", Y[ds], "const")
json.dump(sel, open(W / "sel.json", "w"))
r = run(kit, "tuned", W / "out_tuned", ["--main", str(W / "out_main" / "p5_main.json"), "--selection", str(W / "sel.json")])
check("11 tuned runs", r.returncode == 0, r.stderr[-500:])
TU = json.load(open(W / "out_tuned" / "p5_tuned.json"))
want = sorted(["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "xes3g5m"])
x12 = TU["all_cells"]["benchmarks"]["assist2012"]["tuned"]
check("11 tuned: wins with tuned probe / tuned top-2 (iekt untuned on assist2012, bridge incomplete)",
      sorted(TU["all_cells"]["family"]["wins"]) == want and sorted(TU["deep_only"]["family"]["wins"]) == want
      and x12["opponents"] == {"akt": "tune:0.0003/0.25"} and "iekt" in x12["notes"]
      and TU["all_cells"]["benchmarks"]["xes3g5m"]["tuned"]["opponents"].get("bestlrplus") == "tune:full",
      f"{TU['all_cells']['family']['wins']} | {x12}")
# ---------------------------------------------------------------- 12 s4 (seeds), s7 (standard split), s6 (q = 60)
for ds in P.DS8:
    for f in range(5):
        for s_ in (1, 2):
            write(R / "p5" / "probe" / f"{ds}_gt70_question_p5_s{s_}_test_fold{f}.npy", Y[ds], "const" if ds == "xes3g5m" else "perfect")
            for m in P.SEQ9:
                write(R / "gt" / "plugin_pred" / f"{ds}_gt70_{m}_none_s{s_}_test_fold{f}.npy", Y[ds], spec[ds][m])
r = run(kit, "s4", W / "out_s4", ["--main", str(W / "out_main" / "p5_main.json")])
S4 = json.load(open(W / "out_s4" / "p5_s4.json")) if r.returncode == 0 else {}
check("12 s4: same wins as main with seeds 0-2 for the probe and the two strongest",
      r.returncode == 0 and sorted(S4["all_cells"]["family"]["wins"]) == sorted(A["family"]["wins"])
      and S4["all_cells"]["benchmarks"]["ednet"]["seeded"] == ["probe", "akt", "simplekt"], r.stderr[-300:])
for f in range(5):
    write(fname(kit, "ednet", "probe", f, "std"), Y["ednet"], "perfect")
    for m in P.OPP:
        write(fname(kit, "ednet", m, f, "std").with_name(fname(kit, "ednet", m, f, "std").name), Y["ednet"], "const")
r = run(kit, "s7", W / "out_s7", ["--datasets", "ednet"])
S7 = json.load(open(W / "out_s7" / "p5_s7.json")) if r.returncode == 0 else {}
check("12 s7: standard-split files are read (ednet win)", r.returncode == 0 and S7["all_cells"]["family"]["wins"] == ["ednet"], r.stderr[-300:])
(kit / "pykt-toolkit" / "data" / "ednet_gt60").mkdir(parents=True, exist_ok=True)
json.dump({"T": 1500.0}, open(kit / "pykt-toolkit" / "data" / "ednet_gt60" / "gt_info.json", "w"))
for f in range(5):
    write(R / "gt" / f"ednet_gt60_question_s_full_test_fold{f}.npy", Y["ednet"], "perfect")
    for m in P.OPP:
        p_ = fname(kit, "ednet", m, f).as_posix().replace("ednet_gt70", "ednet_gt60")
        write(Path(p_), Y["ednet"], "const")
r = run(kit, "s6", W / "out_s6", ["--datasets", "ednet", "--q", "60"])
S6 = json.load(open(W / "out_s6" / "p5_s6_q60.json")) if r.returncode == 0 else {}
n60 = S6["all_cells"]["benchmarks"]["ednet"]["opponents"]["akt"]["contrast"]["n_events"] if S6 else None
check("12 s6: q = 60 uses its own T (events after 1500: 15 per learner)", r.returncode == 0 and S6["_meta"]["T"]["ednet"] == 1500.0 and n60 == NL * 15,
      f"{n60}")

# ---------------------------------------------------------------- 6 independent recomputation of the two-level bootstrap
from sklearn.metrics import roc_auc_score  # noqa: E402
kit6 = W / "kit6"; Y6 = make_kit(kit6)
for f in range(5):
    write(fname(kit6, "ednet", "probe", f), Y6["ednet"], "rand", seed=100 + f)
    for m in P.OPP:
        write(fname(kit6, "ednet", m, f), Y6["ednet"], "rand", seed=200 + 10 * f + P.OPP.index(m))
r = run(kit6, "main", W / "out6", ["--datasets", "ednet"])
check("6 runs on random scores", r.returncode == 0, r.stderr[-500:])
M6 = json.load(open(W / "out6" / "p5_main.json"))["all_cells"]["benchmarks"]["ednet"]["opponents"]["sakt"]["contrast"]
i = P.ORDER.index("ednet")
g = np.random.default_rng(np.random.SeedSequence([2026, 5]).spawn(len(P.ORDER))[i])
Wt = g.multinomial(NL, np.full(NL, 1.0 / NL), size=B); Ft = g.integers(0, 5, size=(B, 5))


def post(path):
    A_ = np.load(path); m = A_[1] * 100 >= T
    return A_[0][m].astype(int), A_[2][m], A_[3][m]


pa = [post(fname(kit6, "ednet", "probe", f)) for f in range(5)]; pb = [post(fname(kit6, "ednet", "sakt", f)) for f in range(5)]
d_ind = np.empty(B)
for b in range(B):
    w = Wt[b]
    aa = np.mean([100 * roc_auc_score(pa[f][2], pa[f][1], sample_weight=w[pa[f][0]]) for f in Ft[b]])
    bb_ = np.mean([100 * roc_auc_score(pb[f][2], pb[f][1], sample_weight=w[pb[f][0]]) for f in Ft[b]])
    d_ind[b] = aa - bb_
pt_ind = np.mean([100 * roc_auc_score(x[2], x[1]) for x in pa]) - np.mean([100 * roc_auc_score(x[2], x[1]) for x in pb])
ci_ind = [np.percentile(d_ind, 2.5), np.percentile(d_ind, 97.5)]; p_ind = (1 + (d_ind <= 0).sum()) / (B + 1)
check("6 point, interval and p equal an independent recomputation",
      abs(M6["D"] - pt_ind) < 1e-9 and abs(M6["ci"][0] - ci_ind[0]) < 1e-7 and abs(M6["ci"][1] - ci_ind[1]) < 1e-7 and abs(M6["p_pos"] - p_ind) < 1e-12,
      f"D {M6['D']:.6f}/{pt_ind:.6f} ci {M6['ci']}/{ci_ind} p {M6['p_pos']}/{p_ind}")

# ---------------------------------------------------------------- 7 key assertion, 8 freeze
kit7 = W / "kit7"; shutil.copytree(kit6, kit7)
A7 = np.load(fname(kit7, "ednet", "dkt", 2)); drop = int(np.flatnonzero(A7[1] * 100 >= T)[0])
np.save(fname(kit7, "ednet", "dkt", 2), np.delete(A7, drop, axis=1))
r = run(kit7, "main", W / "out7", ["--datasets", "ednet"])
check("7 one post-T event fewer stops the run", r.returncode != 0 and "scores other events" in (r.stdout + r.stderr), (r.stdout + r.stderr)[-300:])
kit8 = W / "kit8"; shutil.copytree(kit6, kit8)
fut = fname(kit8, "ednet", "qdkt", 3); os.utime(fut, (4102444800, 4102444800))       # year 2100
r = run(kit8, "main", W / "out8", ["--datasets", "ednet"], env={"FREEZE_BEFORE": "2030-01-01 00:00"})
M8 = json.load(open(W / "out8" / "p5_main.json"))["all_cells"]["benchmarks"]["ednet"]
check("8 a file after FREEZE_BEFORE is missing: qdkt incomplete, benchmark incomplete",
      r.returncode == 0 and M8["opponents"]["qdkt"]["complete"] is False and not M8["complete"])

# ---------------------------------------------------------------- 9 s5, s1, s2 on known values
R = kit / "ours_results"
for ds in P.DS8:
    for f in range(5):
        for v in P.ABL:                                    # -trans constant on 4 benchmarks, equal to the full probe elsewhere
            kind = "const" if (v == "mtrans" and ds in P.DS8[:4]) else ("const" if ds == "xes3g5m" else "perfect")
            write(R / "p5" / "ablation" / f"{ds}_gt70_question_p5_{v}_test_fold{f}.npy", Y[ds], kind)
        for m in ("akt", "simplekt"):                      # plug-in perfect under G, constant under S; backbones constant
            write(R / "p5" / "plugin" / "plugin_pred" / f"{ds}_gt70_{m}_pop_mlp_p5_test_fold{f}.npy", Y[ds], "perfect")
            write(R / "p5" / "plugin" / "plugin_pred" / f"{ds}_{m}_pop_mlp_p5_test_fold{f}.npy", Y[ds], "const")
            write(R / "gt" / "plugin_pred" / f"{ds}_{m}_none_test_fold{f}.npy", Y[ds], "const")
            write(R / "gt" / "plugin_pred" / f"{ds}_gt70_{m}_none_test_fold{f}.npy", Y[ds], "const")
            for s in (1, 2):
                write(R / "p5" / "plugin_seeds" / "plugin_pred" / f"{ds}_gt70_{m}_pop_mlp_p5_s{s}_test_fold{f}.npy", Y[ds], "perfect")
                write(R / "gt" / "plugin_pred" / f"{ds}_gt70_{m}_none_s{s}_test_fold{f}.npy", Y[ds], "const")
        for cell, kind in (("xgb_blrpop", "perfect"), ("xgb_blr", "const"), ("lr_blrpop", "const"), ("lr_blr", "const")):
            write(R / "p5" / "factorial" / f"{ds}_gt70_question_p5x_{cell}_test_fold{f}.npy", Y[ds], kind)
r = run(kit, "s5", W / "out_s5"); S5 = json.load(open(W / "out_s5" / "p5_s5.json"))
check("9 s5: -trans significant (one-sided Holm) on exactly the 4 constructed benchmarks",
      r.returncode == 0 and S5["full_minus_mtrans"]["n_significant"] == 4
      and S5["full_minus_mtrans"]["benchmarks"]["assist2017"]["holm_direction"] == "pos", f"{S5['full_minus_mtrans']['n_significant']}")
r = run(kit, "s1", W / "out_s1"); S1 = json.load(open(W / "out_s1" / "p5_s1.json"))
g_ = S1["gain_G_minus_S_akt"]["benchmarks"]["ednet"]["contrast"]; gs = S1["gain_G_seeds_akt"]["benchmarks"]["ednet"]["contrast"]
check("9 s1: (plug - none)_G - (plug - none)_S = 50, seeds-paired gain = 50",
      r.returncode == 0 and abs(g_["D"] - 50) < 1e-9 and abs(gs["D"] - 50) < 1e-9 and abs(gs["ci"][0] - 50) < 1e-9, f"{g_['D']} {gs['D']}")
r = run(kit, "s2", W / "out_s2"); S2 = json.load(open(W / "out_s2" / "p5_s2.json"))
it = S2["interaction"]["benchmarks"]["ednet"]["contrast"]
check("9 s2: interaction = 50, pop gain (tree) = 50, pop gain (logistic) = 0",
      r.returncode == 0 and abs(it["D"] - 50) < 1e-9 and abs(S2["pop_gain_tree"]["benchmarks"]["ednet"]["contrast"]["D"] - 50) < 1e-9
      and abs(S2["pop_gain_lr"]["benchmarks"]["ednet"]["contrast"]["D"]) < 1e-9)

# ---------------------------------------------------------------- 10 decide
def fake(wins, med, deep):
    return {"all_cells": {"family": {"n_wins": wins, "median_lead": med}}, "deep_only": {"family": {"n_wins": deep}}}


cases = [((5, 1.2, 6), (5, 1.1, 6), 4, "A"), ((5, 1.2, 6), (5, 1.1, 6), 3, "B"), ((5, 1.2, 6), (4, 1.1, 5), 4, "B"),
         ((5, 0.9, 6), (5, 1.1, 6), 4, "B"), ((5, 1.2, 3), (4, 1.1, 3), 4, "C"), ((6, 2.0, 6), (3, 2.0, 3), 5, "C")]
good = True
for k, (m_, t_, a2, want) in enumerate(cases):
    for n_, js in (("main", fake(*m_)), ("tuned", fake(*t_)), ("s5", {"full_minus_mtrans": {"n_significant": a2}})):
        json.dump(js, open(W / f"d{k}_{n_}.json", "w"))
    r = run(kit, "decide", W / f"out_d{k}", ["--main", str(W / f"d{k}_main.json"), "--tuned", str(W / f"d{k}_tuned.json"),
                                             "--s5", str(W / f"d{k}_s5.json")])
    got = json.load(open(W / f"out_d{k}" / "p5_decide.json"))["final"]
    good &= got == want
    print(f"   decide case {k}: main {m_} tuned {t_} A2 {a2} -> {got} (expected {want})")
check("10 decide: categories A/B/C, lower of default and tuned", good)

print(f"{sum(OK)}/{len(OK)} checks passed")
sys.exit(0 if all(OK) else 1)
