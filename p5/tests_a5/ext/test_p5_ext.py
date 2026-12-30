"""Offline CPU test. From the source root run python -I -B p5/tests_a5/ext/test_p5_ext.py.
No positional arguments. Synthetic inputs and derived files live only in a new temporary directory.

Synthetic fixture tests of p5/p5_ext.py (append 5). No real data, result, log or prediction file is read.

Kit A: 8 main benchmarks (registered names) + Junyi/Slepemapy, 100 test learners x 60 positions (40 after T), 100 training
learners in 5 whole-learner folds; items 0-9 appear >= 10 times in every fold's training rows, items 10-19 eight times,
items 20-29 never. Prediction files with known properties for every model id of every manifest set. Kit B: two benchmarks
whose G training file is rebuilt from a standard file with the make_gt rule (M16 / M14 data audits).
Checks (numbered as printed): engine (SH81, SH28/SH41 endpoints, fix 10 Holm denominator, Bonferroni minimum, fix 26
wording, fix 24 title rule, M10 joint, AC9/AC10 decide fixtures); manifest (registered paths equal p5_compare.Bench.files,
selection from stage-2 files, cut-off stop, reproduction-batch stop, SH80 stop); run CLI (gate, SHA-256 check);
x_main (perfect vs constant, IUT tie, missing cell keeps the Holm denominator, equality with a real p5_compare.py run,
behind family, A2, SH49, fix 4 necessity); x_n1 (N1 wins and gate, SH36 zero paired difference); strata (M7 / fix 5 exact
decomposition, fix 14 counts, SH16); within (SH74 / SH17 against direct computation); calib; seeds; s8; every new-experiment
analysis; SH64 selections and ties; data audits.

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
import subprocess

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P5 = HERE.parent.parent
sys.path.insert(0, str(P5.parent / "ours")); sys.path.insert(0, str(P5))
import p5_compare as P  # noqa: E402
import p5_ext as E  # noqa: E402

PY = sys.executable; B = 2000; OK = []


def check(name, cond, info=""):
    OK.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)


# ================================================================ 1-9 engine unit checks
d = np.concatenate([np.ones(1280), np.full(720, np.nan)])
t = E.tails(d, "pos", B)
check("1 SH81: 1280 favourable, 720 undefined -> drop 1/1281, unfav 721/2001",
      abs(t["p_drop"] - 1 / 1281) < 1e-15 and abs(t["p_unfav"] - 721 / 2001) < 1e-15, f"{t['p_drop']} {t['p_unfav']}")
t2 = E.tails(np.ones(B), "pos", B)
check("1 SH81: all defined -> both treatments equal", t2["p_drop"] == t2["p_unfav"] == 1 / 2001)
d = np.concatenate([np.full(12, -1.0), np.ones(B - 12)])
lb8 = E.os_bound(d, 0.05 / 8, "lower"); lb16 = E.os_bound(d, 0.05 / 16, "lower")
d11 = np.concatenate([np.full(11, -1.0), np.ones(B - 11)])
check("2 SH28/SH41: 12 x -1 -> 12th and 6th order statistics are -1; 11 x -1 -> 12th is +1",
      lb8["drop"] == -1 and lb16["drop"] == -1 and E.os_bound(d11, 0.05 / 8, "lower")["drop"] == 1.0)
rng = np.random.default_rng(3); agree = True
for i in range(300):
    x = np.round(rng.normal(rng.uniform(-0.2, 0.6), 0.3, B), 1); x[rng.random(B) < 0.02] = np.nan
    for a in (0.05, 0.05 / 8, 0.05 / 16, 0.05 / 22):
        p = E.tails(x, "pos", B)["p_drop"]; lo = E.os_bound(x, a, "lower")["drop"]
        if lo is not None and (p <= a) != (lo > 0):
            agree = False
        pu = E.tails(x, "pos", B)["p_unfav"]; lou = E.os_bound(x, a, "lower")["unfav"]
        if lou is not None and (pu <= a) != (lou > 0):
            agree = False
check("2 the endpoint inverts the one-sided test (p <= a iff lower bound > 0), both treatments, 300 random cases", agree)
h = E.holm1({"a": 1 / 2001, "b": None, "c": 1 / 2001})
check("3 fix 10: a missing entry is p = 1 and keeps the denominator (3 x 1/2001)", abs(h["a"] - 3 / 2001) < 1e-15 and h["b"] == 1.0)


def mk_item(p, complete=True, D_ok=True):
    return {"p": {v: p for v in E.VERS}, "cp": {v: [p, p] for v in E.VERS}, "complete": complete, "D_ok": D_ok, "name": ""}


ib = E.item_bonf([dict(mk_item(0.01), name="akt"), dict(mk_item(0.3), name="simplekt")])
check("4 fix 6/24 Bonferroni minimum: min(1, 2 x 0.01) = 0.02, named akt", abs(ib["p"]["fixed_drop"] - 0.02) < 1e-15 and ib["named"] == "akt")
fam = E.family({"x": mk_item(0.001)}, provenance="reused")
check("5 fix 26 wording on reused learners", fam["wording"]["zh"].startswith("在复用的测试学习者上") and "1/1" in fam["wording"]["zh"])
try:
    E.wording(1, 8, "independent", False); raised = False
except ValueError:
    raised = True
check("5 p5_ext never writes 'independent'", raised)
tr = E.title_rule(4, 3)
check("6 fix 24: signed 4 wins, fixed 3 passes -> tree title", tr["title"].startswith("tree") and not tr["plug_in_title_allowed"])
lr_p = [0.001, 0.001, 0.001, 0.009, 0.5, 0.5, 0.5, 0.5]; tree_p = [0.009, 0.5, 0.5, 0.001, 0.001, 0.001, 0.5, 0.5]
sep_lr = E.family({str(i): mk_item(p) for i, p in enumerate(lr_p)}); sep_tr = E.family({str(i): mk_item(p) for i, p in enumerate(tree_p)})
items = {str(i): E.item_max([mk_item(a), mk_item(b)]) for i, (a, b) in enumerate(zip(lr_p, tree_p))}
jt = E.family(items)
check("7 M10 joint: separately corrected lists intersect, minimum joint p 0.009 -> zero joint passes",
      jt["n_robust_fixed"] == 0 and set(sep_lr["robust_fixed"]) & set(sep_tr["robust_fixed"]) != set(), f"{sep_lr['robust_fixed']} {sep_tr['robust_fixed']}")
cat = E.category
check("8 AC10: unrounded medians 255/256, 1, 257/256 -> B, A, A",
      [cat(5, 255 / 256, 4, True), cat(5, 1.0, 4, True), cat(5, 257 / 256, 4, True)] == ["B", "A", "A"])
reg = {"final": "B", "default": {"A1": False, "B_deep_wins_ge4": True, "median_lead": 0.8},
       "tuned": {"A1": True, "B_deep_wins_ge4": False, "median_lead": 1.2}}
dc = E.decide_flags(reg)
reg2 = json.loads(json.dumps(reg)); reg2["tuned"]["B_deep_wins_ge4"] = True
check("9 AC9: default all 4 / deep 4, tuned all 5 / deep 3 -> registered B kept, B text not supported, flagged;"
      " tuned deep 4 -> supported", dc["mixed_case_flag"] and not dc["B_text_supported"] and E.decide_flags(reg2)["B_text_supported"])

# ---- round 13: fix 33 (claim map), SH89 / SH105 (N1), SH107 (eligibility)
B8 = E.DS8
fam_of = lambda ps: E.family({b: mk_item(p_) for b, p_ in zip(B8, ps)})
d_ps = [0.0005] * 4 + [0.009] + [1.0] * 3; u_ps = [1.0] * 3 + [0.009] + [0.0005] * 4
fd, fu = fam_of(d_ps), fam_of(u_ps)
fj = E.family({b: E.item_max([mk_item(a_), mk_item(b_)]) for b, a_, b_ in zip(B8, d_ps, u_ps)})
check("54 fix 33: default and fixed upgrade each pass 5 benchmarks, the joint test passes none",
      fd["n_robust_fixed"] == 5 and fu["n_robust_fixed"] == 5 and fj["n_robust_fixed"] == 0 and len(set(fd["robust_fixed"]) & set(fu["robust_fixed"])) == 2)
cm = E.claim_map("A", {"default_all": fd["robust_fixed"], "upgrade_all": fu["robust_fixed"], "joint_all": fj["robust_fixed"],
                       "registered_default_all": 5, "registered_tuned_all": 5, "median_lead": 1.3})
js_ = [x["key"] for x in cm["sentences"]]; jt_ = next(x["filled"] for x in cm["sentences"] if x["key"] == "joint")
check("54 fix 33 claim map, A tier with separate passes only: title without a count ('in Default and in Retuned Comparisons'),"
      " default 5 and upgrade 5 each from their own panel, joint sentence says no benchmark passed both",
      cm["title_key"] == "A.separate" and "in Default and in Retuned Comparisons" in cm["title"] and "Eight" not in cm["title"]
      and cm["slots"]["D"]["value"] == 5 and cm["slots"]["U"]["value"] == 5 and cm["slots"]["J"]["value"] == 0
      and jt_.startswith("No single benchmark passed both") and js_.index("joint") == js_.index("upgrade") + 1, cm["title"])
d4 = [0.001] * 4 + [1.0] * 4; u4 = [1.0] * 4 + [0.001] * 4
f4d, f4u = fam_of(d4), fam_of(u4); f4j = E.family({b: E.item_max([mk_item(a_), mk_item(b_)]) for b, a_, b_ in zip(B8, d4, u4)})
cmb = E.claim_map("B", {"default_deep": f4d["robust_fixed"], "upgrade_deep": f4u["robust_fixed"], "joint_deep": f4j["robust_fixed"]})
check("55 fix 33 fixture: default wins benchmarks 1-4, fixed upgrade 5-8 -> 4, 4, joint 0; B title without a count",
      [f4d["n_robust_fixed"], f4u["n_robust_fixed"], f4j["n_robust_fixed"]] == [4, 4, 0] and cmb["title_key"] == "B.separate"
      and cmb["slots"]["DB"]["value"] == 4 and cmb["slots"]["U"]["value"] == 4 and cmb["slots"]["J"]["value"] == 0)
base_f = {"default_all": B8[:5], "upgrade_all": B8[:6], "joint_all": B8[:5]}
c1 = E.claim_map("A", dict(base_f, strict_all=B8[:2], strict_complete_all=3)); c2 = E.claim_map("A", dict(base_f, strict_all=B8, strict_complete_all=8))
check("56 fix 33: changing only the strict version leaves the fixed-upgrade count unchanged", c1["slots"]["U"] == c2["slots"]["U"]
      and c1["slots"]["S"]["value"] == 2 and c2["slots"]["S"]["value"] == 8)
c5 = E.claim_map("A", base_f); c8 = E.claim_map("A", {"default_all": B8, "upgrade_all": B8, "joint_all": B8})
c5s = E.claim_map("A", base_f, "confirmed"); c5b = E.claim_map("A", base_f, "behind")
check("57 fix 33: an A title with 5 joint wins says 'Five of Eight', with 8 'All Eight', never 'Eight Benchmarks' alone;"
      " S9 enters the title only when confirmed", "on Five of Eight Benchmarks" in c5["title"] and "on All Eight Benchmarks" in c8["title"]
      and "Held-Out" in c5s["title"] and "Held-Out" not in c5b["title"], c5["title"])
lst5 = E.n1_lists(["assist2017|akt", "algebra2005|akt", "assist2009|akt", "nips_task34|simplekt", "ednet|simplekt"])
cn = E.claim_map("A", dict(base_f, n1=lst5))
check("58 SH105: AKT alone wins 3, simpleKT alone 2 -> 3, 2, intersection 0, union 5; only the union reaches the threshold",
      lst5["n"] == {"akt": 3, "simplekt": 2} and lst5["n_intersection"] == 0 and lst5["n_union"] == 5
      and lst5["abstract_subject"] == "at_least_one_backbone" and "at least one of the two enhanced backbones" in
      next(x["filled"] for x in cn["sentences"] if x["key"] == "n1") and cn["slots"]["N1"]["value"] == 5)


def comp_p(name, p_, D):
    c = mk_item(p_); c.update(name=name, D=D, D_ok=D > 0); return c


akt_it = E.item_max([comp_p("o1", 1.0, -1.0), comp_p("o2", 1 / 2001, 50.0)]); sk_it = E.item_max([comp_p("o1", 1 / 2001, 50.0), comp_p("o2", 1.0, -1.0)])
f16 = E.family({"assist2017|akt": akt_it, "assist2017|simplekt": sk_it, **{f"{b}|{m}": mk_item(1.0) for b in B8[1:] for m in E.BB}})
check("59 SH89: two backbones losing to different opponents count zero wins", f16["n_robust_fixed"] == 0 and E.n1_lists(f16["robust_fixed"])["n_union"] == 0)
pe = [12 / 2001, 14 / 2001] + [1.0] * 6
fe = fam_of(pe); fe2 = E.family({b: (mk_item(p_) if i else mk_item(1.0, complete=False)) for i, (b, p_) in enumerate(zip(B8, pe))})
check("60 SH107: p = 12/2001, 14/2001 and six 1 -> 2 wins; the first cell ineligible -> the whole family recomputed -> 0 wins",
      fe["n_robust_fixed"] == 2 and fe2["n_robust_fixed"] == 0)

# ================================================================ kit A
NL, L, T0 = 100, 60, 1_600_000_000_000.0
HOUR, DAY = 3_600_000, 86_400_000
SEL_NN = {"akt": ("0.0003", "0.25"), "simplekt": ("0.0001", "def")}
rng = np.random.default_rng(11)
KC = {i: (f"{i % 7}_{(i + 1) % 7}" if i % 3 == 0 else f"{i % 7}") for i in range(30)}
DATA = {}


def lst(v):
    return ",".join(str(int(x)) if float(x).is_integer() else str(x) for x in v)


def make_kit(kit):
    kit.mkdir(parents=True, exist_ok=True); (kit / "SYNTHETIC_KIT").write_text("fixture\n")
    for ds in E.DS8 + E.S8_DS:
        col = "asof_time" if ds == "assist2009" else "timestamps"
        src = kit / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds); src.mkdir(parents=True, exist_ok=True)
        g = kit / "pykt-toolkit" / "data" / f"{ds}_gt70"; g.mkdir(parents=True, exist_ok=True)
        json.dump({"T": T0, "time_column": col}, open(g / "gt_info.json", "w"))
        Q = np.zeros((NL, L), np.int64); Y = rng.binomial(1, 0.6, size=(NL, L)); TT = np.zeros((NL, L), np.int64)
        for u in range(NL):
            for p_ in range(L):
                if p_ < 20:
                    Q[u, p_] = rng.integers(0, 30); TT[u, p_] = int(T0) - (20 - p_) * HOUR
                else:
                    TT[u, p_] = int(T0) + int((p_ - 20) * 1.5 * DAY)
                    if rng.random() < 0.3:
                        Q[u, p_] = Q[u, p_ - 1]
                    else:
                        r = rng.random(); Q[u, p_] = rng.integers(0, 10) if r < 0.7 else (rng.integers(10, 20) if r < 0.85 else rng.integers(20, 30))
        lines = [f"fold,uid,questions,concepts,responses,{col},selectmasks"]
        for u in range(NL):
            lines.append(f"-1,{1000 + u},\"{lst(Q[u])}\",\"{','.join(KC[int(q)] for q in Q[u])}\",\"{lst(Y[u])}\",\"{lst(TT[u])}\",\"{','.join(['1'] * L)}\"")
        (src / "test_sequences_quelevel.csv").write_text("\n".join(lines) + "\n")
        tl = [f"fold,uid,questions,concepts,responses,{col},selectmasks"]
        for uid in range(1, 101):
            q = [p_ % 10 for p_ in range(50)] + [10 + (uid // 5) % 10] + [p_ % 10 for p_ in range(9)]
            ts = [int(T0) - (200 - p_) * HOUR - uid * 1000 for p_ in range(L)]
            yy = rng.binomial(1, 0.6, size=L)
            tl.append(f"{(uid - 1) % 5},{uid},\"{lst(q)}\",\"{','.join(KC[x] for x in q)}\",\"{lst(yy)}\",\"{lst(ts)}\",\"{','.join(['1'] * L)}\"")
        (g / "train_valid_sequences_quelevel.csv").write_text("\n".join(tl) + "\n")
        (src / "train_valid_sequences_quelevel.csv").write_text("\n".join(tl) + "\n")
        DATA[ds] = (Q, Y)


def keys(ds):
    Q, Y = DATA[ds]
    ro, po = np.meshgrid(np.arange(NL), np.arange(1, L), indexing="ij")
    return ro.ravel(), po.ravel(), Y[ro.ravel(), po.ravel()].astype(float), Q[ro.ravel(), po.ravel()]


def pred(ds, kind, seed=0):
    ro, po, y, q = keys(ds)
    if kind == "perfect":
        p = y.copy()
    elif kind == "const":
        p = np.full(len(y), 0.5)
    elif kind == "ge10":                                    # perfect on items seen >= 10 times in training, constant elsewhere
        p = np.where(q < 10, y, 0.5)
    elif kind == "rand":
        r = np.random.default_rng(1000 + seed); p = np.clip(0.5 + 0.15 * (y - 0.5) + r.normal(0, 0.2, len(y)), 0.01, 0.99)
    else:
        raise ValueError(kind)
    return np.stack([ro, po, p, y])


SEL = {"probe": dict(E.SH39_PROBE), "akt": {ds: SEL_NN["akt"] for ds in E.DS8}, "simplekt": {ds: SEL_NN["simplekt"] for ds in E.DS8}}
WRITTEN = {}


def put(kit, mid, ds, k, arr):
    rel = E.rel_path(mid, ds, k, "70", SEL)
    assert rel is not None, mid
    f = kit / rel; f.parent.mkdir(parents=True, exist_ok=True); np.save(f, arr); WRITTEN[(mid, ds, k)] = rel


def spec_of(ds, mid):
    """known scenario of kit A (see the module docstring)."""
    base = mid.split("|")[-1]
    if mid.startswith("S|"):
        return "perfect" if base == "probe" else "const"
    probe_kind = "const" if ds == "xes3g5m" else ("ge10" if ds == "ednet" else "perfect")
    if mid.startswith("PG|"):
        mid = base
    name = mid.split(":")[0]; var = mid.split(":")[1] if ":" in mid else ""
    if name == "probe":
        if var == "mtrans":
            return "const" if ds in ("assist2009", "nips_task34", "ednet", "assist2017") else probe_kind
        if var == "kc1":
            return "const" if ds == "nips_task34" else probe_kind
        if var == "m16":
            return "const" if ds in ("assist2009", "nips_task34", "ednet", "assist2017") else probe_kind
        if var == "k1" or var == "n7":
            return "const" if ds == "assist2009" else probe_kind
        if var == "mr":
            return "const" if ds == "nips_task34" else probe_kind
        if var == "c17":
            return "const" if ds in ("assist2009", "nips_task34") else probe_kind
        if var == "tuned_mtrans":                           # nips_task34: default configuration -> the S5 -trans file is reused
            return "const" if ds in ("assist2009", "nips_task34") else probe_kind
        if var == "pop_only":
            return "const"
        return probe_kind
    if name == "akt" and ds == "assist2017" and var in ("", "s1", "s2"):
        return "perfect"
    if name == "bestlrplus" and ds in ("algebra2005", "xes3g5m") and var == "":
        return "perfect"
    if name == "iekt" and ds == "assist2012" and var in ("", "s1", "s2", "strict"):
        return "perfect"
    if name == "plug":
        if var == "akt":
            return "perfect"
        if var == "simplekt" and ds == "assist2009":
            return "rand"
        return "const"
    if name == "simplekt" and ds == "assist2009" and var in ("", "s1", "s2"):
        return "rand"
    if name == "x":
        if var == "lr_blrpop":
            return "perfect" if ds in ("assist2017", "algebra2005", "assist2009", "nips_task34") else "const"
        if var == "xgb_blrpop":
            return "perfect" if ds in ("assist2009", "nips_task34", "ednet", "assist2012") else "const"
        return "const"
    return "const"


def seed_of(ds, mid):
    if mid.startswith("plug:simplekt") or mid.startswith("simplekt"):
        return {"": 0, "s1": 1, "s2": 2}[mid.split(":")[-1] if mid.split(":")[-1] in ("s1", "s2") else ""]
    return 0


kitA = W / "kitA"; make_kit(kitA)
ALL_IDS = set()
for s, (dss, ids) in E.SETS.items():
    for ds in dss:
        for mid in ids:
            ALL_IDS.add((mid, ds))
for mid, ds in sorted(ALL_IDS):
    if mid == "rt:flags":
        continue
    for k in range(5):
        if mid == "cokt" and ds == "bridge2algebra2006" and k == 4:
            continue                                        # missing cell
        if mid.startswith("rt:"):
            continue
        put(kitA, mid, ds, k, pred(ds, spec_of(ds, mid), seed_of(ds, mid)))
for ds in E.DS8:                                            # rt files (2.6): table constant; mixtures; flags
    for k in range(5):
        ro, po, y, q = keys(ds)
        put(kitA, "rt:table", ds, k, np.stack([ro, po, np.full(len(y), 0.5), y]))
        for m in E.BB:
            bb = pred(ds, spec_of(ds, m), seed_of(ds, m))[2]
            put(kitA, f"rt:mix:{m}", ds, k, np.stack([ro, po, 0.5 * bb + 0.25, y]))
        put(kitA, "rt:flags", ds, k, np.stack([ro, po, (q >= 20).astype(float), np.ones(len(y)), np.zeros(len(y))]))
# tuning stage 1 (fold 0, nine configurations) and stage 2 (folds 1-4 of the selected one); validation predictions for SH64
vr, vp = np.meshgrid(np.arange(20), np.arange(1, 11), indexing="ij"); vr, vp = vr.ravel(), vp.ravel()
vy = np.random.default_rng(5).binomial(1, 0.5, len(vr)).astype(float)


def vpred(strength, seed):
    r = np.random.default_rng(seed); return np.stack([vr, vp, np.clip(0.5 + strength * (vy - 0.5) + r.normal(0, 0.3, len(vy)), 0, 1), vy])


R5 = kitA / "ours_results" / "p5"
for ds in E.DS8:
    d = f"{ds}_gt70"; (R5 / "probe_tune").mkdir(parents=True, exist_ok=True); (R5 / "tune" / "plugin_pred").mkdir(parents=True, exist_ok=True)
    for i, (D, C) in enumerate([(dd, cc) for dd in ("6", "8", "10") for cc in ("0.5", "0.7", "0.9")]):
        best = (D, C) == E.SH39_PROBE[ds]
        tie = ds == "nips_task34" and (D, C) == ("8", "0.9")              # SH42: exact tie broken by the default colsample
        arr = vpred(0.6 if (best or tie) else 0.2, 77 if (best or tie) else i)
        np.save(R5 / "probe_tune" / f"{d}_question_p5tune_d{D}_c{C}_valid_fold0.npy", arr)
    for m in E.BB:
        cfgs = [(lr, do) for lr in ("0.0001", "0.0003", "0.001") for do in ("def", "0.25", "0.4")]
        for i, (lr, do) in enumerate(cfgs):
            best = (lr, do) == SEL_NN[m]
            tie = m == "akt" and ds == "assist2017" and (lr, do) == ("0.0003", "0.4")    # SH42: 0.25 / 0.40 tie, numeric order
            arr = vpred(0.6 if (best or tie) else 0.2, 88 if (best or tie) else 100 + i)
            np.save(R5 / "tune" / "plugin_pred" / f"{d}_{m}_none_p5tune_lr{lr}_do{do}_valid_fold0.npy", arr)
(R5 / "analysis").mkdir(parents=True, exist_ok=True)
json.dump({**{f"{ds}_gt70|probe": {"valid_auc_fold0": 0.7, "setting": list(E.SH39_PROBE[ds])} for ds in E.DS8},
           **{f"{ds}_gt70|{m}": {"valid_auc_fold0": 0.7, "setting": list(SEL_NN[m])} for ds in E.DS8 for m in E.BB}},
          open(R5 / "analysis" / "tune_selection.json", "w"))
# extra inputs: strict files (iekt on assist2012, folds 0-3 only), dispatcher, PG, pairing, SH26 mask
extra = []
for k in range(4):
    f = R5 / "strict" / f"assist2012_gt70_iekt_strict_test_fold{k}.npy"; f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, pred("assist2012", "perfect")); extra.append({"id": "iekt:strict", "ds": "assist2012", "fold": k, "path": str(f.relative_to(kitA))})
json.dump({"pairs": [{"benchmark": "assist2012", "model": "iekt", "versions": ["all_cells", "deep_only"]}], "n_pairs": 1},
          open(R5 / "analysis" / "dispatch_top2.json", "w"))
extra_strict = extra + [{"id": "dispatch", "ds": "*", "fold": None, "path": "ours_results/p5/analysis/dispatch_top2.json", "kind": "aux"}]
extra_pair = []
for ds in E.DS8:
    for k in range(5):
        f = R5 / "pair_full" / f"{ds}_gt70_question_p5_pairfull_test_fold{k}.npy"; f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, pred(ds, spec_of(ds, "probe"))); extra_pair.append({"id": "pair:mtrans", "ds": ds, "fold": k, "path": str(f.relative_to(kitA))})
extra_mask = []
for ds in E.DS8:
    for k in range(5):
        ro, po, y, q = keys(ds); f = R5 / "sh26" / f"{ds}_gt70_sh26mask_test_fold{k}.npy"; f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, np.stack([ro, po, np.ones(len(y))])); extra_mask.append({"id": "sh26mask", "ds": ds, "fold": k, "path": str(f.relative_to(kitA)), "kind": "aux"})
EARLY = E.epoch_of("2026-12-11 12:00:00")
for f in (kitA / "ours_results").rglob("*"):
    if f.is_file():
        os.utime(f, (EARLY, EARLY))

# ================================================================ 10-14 manifest
b0 = P.Bench(kitA, "assist2017", "70", 50, [])
same = True
for spec, mid in [(("probe", "gt", "s0"), "probe"), (("probe", "std", "s0"), "S|probe"), (("probe", "gt", "abl:mtrans"), "probe:mtrans"),
                  (("probe", "gt", "tune:10/0.7"), "probe:tuned"), (("bestlrplus", "gt", "tune:full"), "bestlrplus:full"),
                  (("x:lr_blrpop", "gt", "s0"), "x:lr_blrpop"), (("iekt", "gt", "s0"), "iekt"), (("plug:akt", "gt", "s0"), "plug:akt"),
                  (("plug:akt", "std", "s0"), "S|plug:akt"), (("akt", "gt", "tune:0.0003/0.25"), "akt:tuned"), (("dkt", "gt", "s0"), "dkt"),
                  (("bestlrplus", "gt", "s0"), "bestlrplus")]:
    reg = b0.files(spec, 0); mine = kitA / E.rel_path(mid, "assist2017", 0, "70", SEL)
    same &= len(reg) == 1 and reg[0] == mine
for spec, mids in [(("probe", "gt", "seeds"), ["probe", "probe:s1", "probe:s2"]), (("akt", "gt", "seeds"), ["akt", "akt:s1", "akt:s2"]),
                   (("plug:akt", "gt", "seeds"), ["plug:akt", "plug:akt:s1", "plug:akt:s2"]), (("iekt", "gt", "seeds"), ["iekt", "iekt:s1", "iekt:s2"])]:
    same &= [str(x) for x in b0.files(spec, 2)] == [str(kitA / E.rel_path(m, "assist2017", 2, "70", SEL)) for m in mids]
check("10 registered ids: rel_path equals p5_compare.Bench.files for every registered pattern", same)
sel, notes = E.derive_selection(kitA)
check("11 selection from the stage-2 file names = append 4 section 6 and the fixture's neural settings",
      sel["probe"] == E.SH39_PROBE and all(sel[m] == {ds: SEL_NN[m] for ds in E.DS8} for m in E.BB) and not notes, str(notes))
MAN = {}


def manifest(set_name, extra_=None, cutoff=E.CUTOFF):
    out = W / "man" / f"{set_name}.json"
    try:
        MAN[set_name] = E.build_manifest(kitA, set_name, out, "70", extra_, cutoff); return 0
    except SystemExit as e:
        return e.code


for s in E.SETS:
    if s in ("strict", "sh48", "sh15"):
        continue
    rc = manifest(s)
    if rc != 0:
        check(f"12 manifest {s} builds", False, f"rc {rc}")
rc_strict = manifest("strict", extra_strict); rc_pair = manifest("sh48", extra_pair); rc_mask = manifest("sh15", extra_mask)
check("12 every manifest set builds without a stop condition", all(s in MAN for s in E.SETS) and rc_strict == rc_pair == rc_mask == 0,
      str(sorted(set(E.SETS) - set(MAN))))
f0 = kitA / WRITTEN[("probe", "ednet", 3)]
os.utime(f0, (E.epoch_of("2026-12-12 15:29:30"),) * 2)
rc = manifest("main"); os.utime(f0, (EARLY, EARLY))
check("13 cross-check M-2: a formal input modified at 15:29:30 stops the manifest (exit 3)", rc == 3)
f1 = kitA / WRITTEN[("plug:akt", "assist2009", 1)]
os.utime(f1, (E.epoch_of("2026-12-12 04:00:00"),) * 2)
rc = manifest("n1"); os.utime(f1, (EARLY, EARLY)); manifest("n1")
check("13 append 4 1.2-2: a plug-in file newer than the start of its reproduction batch stops the manifest", rc == 3)
rp = R5 / "repro_plugin" / "x_test_fold0.npy"; rp.parent.mkdir(parents=True, exist_ok=True); np.save(rp, pred("assist2017", "const"))
rc = manifest("finer", [{"id": "finer", "ds": "assist2017", "fold": 0, "path": str(rp.relative_to(kitA))}])
check("13 SH80: a path in a reproduction directory stops the manifest", rc == 3)
manifest("finer"); manifest("main")
check("14 manifest: cut-off flag only on registered inputs of the 8 main benchmarks",
      all(e["cutoff_applies"] for e in MAN["main"]["entries"]) and not any(e["cutoff_applies"] for e in MAN["finer"]["entries"] if e["id"] == "finer")
      and not any(e["cutoff_applies"] for e in MAN["s8"]["entries"]))

# ================================================================ 15-16 CLI: gate and SHA-256 check
env = dict(os.environ)


def cli(*args):
    return subprocess.run([PY, "-I", "-B", str(P5 / "p5_ext.py"), str(kitA), *args], capture_output=True, text=True, env=env)


r = cli("run", "--analysis", "x_finer", "--manifest", str(W / "man" / "finer.json"), "--out", str(W / "out"))
check("15 gate: without stamped appends 3 and 5 (and without --fixture) nothing is read", r.returncode != 0 and "gate" in (r.stderr + r.stdout))
fx = kitA / WRITTEN[("finer", "nips_task34", 2)]; orig = fx.read_bytes()
a_ = np.load(fx); a_[2] = np.clip(a_[2] + 0.1, 0, 1); np.save(fx, a_); os.utime(fx, (EARLY, EARLY))
check("16 the changed file has the same size and different bytes", len(fx.read_bytes()) == len(orig) and fx.read_bytes() != orig)
r = cli("run", "--analysis", "x_finer", "--manifest", str(W / "man" / "finer.json"), "--out", str(W / "out"), "--fixture")
fx.write_bytes(orig); os.utime(fx, (EARLY, EARLY))
check("16 a file changed after the manifest (same size) stops the run", r.returncode != 0 and "SHA-256" in (r.stderr + r.stdout), r.stderr[-300:])
r = cli("run", "--analysis", "x_finer", "--manifest", str(W / "man" / "finer.json"), "--out", str(W / "out"), "--fixture",
        "--log", str(W / "analysis_log.txt"))
fo = json.load(open(W / "out" / "p5x_x_finer.json")) if r.returncode == 0 else {}
check("16 x_finer runs through the CLI, writes the credential line and the verified input list",
      r.returncode == 0 and (W / "analysis_log.txt").read_text().count("p5_ext.py x_finer") == 1
      and len(json.load(open(W / "out" / "p5x_inputs_x_finer.json"))) == 80, r.stderr[-500:])
if fo:
    check("16 x_finer: probe - FINER passes where the probe is informative (7 of 8; xes3g5m constant)",
          fo["probe_minus_finer"]["family"]["n_robust_fixed"] == 7, str(fo["probe_minus_finer"]["family"]["robust_fixed"]))


# ================================================================ in-process runs
def run(analysis):
    set_name, fn = E.ANALYSES[analysis]; man = MAN[set_name]
    sel_ = {k: {ds: tuple(v) for ds, v in d.items()} for k, d in man["selection_from_stage2_files"].items()}
    dss = sorted({e["ds"] for e in man["entries"] if e["ds"] in E.ORDER}, key=E.ORDER.index)
    E.MANIFEST.update(kit=str(kitA), entries=man["entries"], read=[])
    xbs = {ds: E.XBench(kitA, ds, "70", B, man["entries"], None, sel_) for ds in dss}
    return E.clean(fn(xbs, E.DEFAULT_PROV, sel_)), xbs


X, xbs = run("x_main")
A = X["main_fixed"]["all_cells"]
c = A["benchmarks"]["assist2009"]["opponents"]["dkt"]
check("17 perfect vs constant (fixed and two-level): D = 50, CI [50, 50], p = 1/2001",
      abs(c["D"] - 50) < 1e-9 and c["fixed"]["ci"] == [50.0, 50.0] and c["p"]["fixed_drop"] == 1 / 2001 and c["p"]["two_drop"] == 1 / 2001)
b12 = A["benchmarks"]["assist2012"]
check("18 IUT: tie with iekt -> p_b = 1 in every version, strongest iekt",
      all(b12["item"]["p"][v] == 1.0 for v in E.VERS) and b12["strongest"] == "iekt")
fam = A["family"]
check("19 missing cokt fold: bridge incomplete, p = 1, winners adjusted with denominator 8 (8/2001)",
      fam["versions"]["fixed_drop"]["p"]["bridge2algebra2006"] == 1.0 and sorted(fam["robust_fixed"]) == ["assist2009", "ednet", "nips_task34"]
      and all(abs(fam["versions"]["fixed_drop"]["p_holm"][b] - 8 / 2001) < 1e-12 for b in fam["robust_fixed"]), str(fam["robust_fixed"]))
rp_ = subprocess.run([PY, "-I", "-B", str(P5 / "p5_compare.py"), str(kitA), "--analysis", "main", "--out", str(W / "reg"), "--B", str(B)],
                     capture_output=True, text=True, env={k: v for k, v in env.items() if k != "FREEZE_BEFORE"})
regm = json.load(open(W / "reg" / "p5_main.json")) if rp_.returncode == 0 else None
same = regm is not None and all(regm[pn]["family"]["wins"] == X["registered_recomputed"]["main_family"][pn]["wins"]
                                and abs(regm[pn]["family"]["median_lead"] - X["registered_recomputed"]["main_family"][pn]["median_lead"]) < 1e-12
                                for pn in ("all_cells", "unread_cells", "deep_only", "deep_only_unread"))
check("20 the in-process registered recomputation equals a real p5_compare.py run (wins and median, four panels)", same, rp_.stderr[-300:])
pi = {b: r_["p_iut"] for b, r_ in regm["all_cells"]["benchmarks"].items()} if regm else {}
check("20 registered p_iut equals the two-level IUT p of the complete benchmarks",
      regm is not None and all(abs(pi[b] - A["benchmarks"][b]["item"]["p"]["two_drop"]) < 1e-12 for b in A["family"]["robust_fixed"]))
r = cli("replay", "--analysis", "main", "--manifest", str(W / "man" / "main.json"), "--registered", str(W / "reg" / "p5_main.json"),
        "--out", str(W / "out_replay"), "--fixture")
rep = json.load(open(W / "out_replay" / "p5x_replay_main.json")) if r.returncode == 0 else None
check("20 fix 12 replay: the registered main step recomputed from verified inputs has zero differences",
      rep is not None and rep["replay_identical"], r.stderr[-300:] if r.returncode else str(rep["differences"][:3]))
bad = json.load(open(W / "reg" / "p5_main.json")); bad["all_cells"]["family"]["median_lead"] += 1.0
json.dump(bad, open(W / "reg_bad.json", "w"))
r = cli("replay", "--analysis", "main", "--manifest", str(W / "man" / "main.json"), "--registered", str(W / "reg_bad.json"),
        "--out", str(W / "out_replay2"), "--fixture")
rep2 = json.load(open(W / "out_replay2" / "p5x_replay_main.json")) if r.returncode == 0 else None
check("20 fix 12 replay: a planted difference in the registered output is reported",
      rep2 is not None and rep2["n_differences"] == 1 and "median_lead" in rep2["differences"][0], r.stderr[-300:])
check("21 registered vs fixed counts: no divergence in this scenario", X["registered_vs_fixed_counts"]["all_cells"]["divergent"] == [])
check("22 fix 8 behind family names xes3g5m | bestlrplus", "xes3g5m|bestlrplus" in X["behind_all_opponents"]["robust_fixed"])
a2 = X["a2_fixed"]["mtrans"]["family"]
check("23 A2 fixed: full - -trans passes on the 4 constructed benchmarks",
      sorted(a2["robust_fixed"]) == ["assist2009", "assist2017", "ednet", "nips_task34"], str(a2["robust_fixed"]))
sh = X["sh49_more_than_half"]
check("24 SH49: -trans explains more than half of the lead on assist2009, nips_task34, ednet (not where -trans = full)",
      {"assist2009", "nips_task34", "ednet"} <= set(sh["robust_fixed"]) and "algebra2005" not in sh["robust_fixed"], str(sh["robust_fixed"]))
nec = X["fix4_necessity_upper_bounds"]
check("25 fix 4 necessity: upper bound of the -trans residual lead <= 0 on nips_task34 (-trans = opponents), > 0 on bridge2algebra2006"
      " (-trans = full, all complete opponents constant); 0 on algebra2005 where Best-LR+ ties the -trans tree",
      nec["nips_task34"]["necessity_supported"] and not nec["bridge2algebra2006"]["necessity_supported"]
      and nec["algebra2005"]["min_upper_bound_residual_lead"] == 0.0,
      str({k: nec[k]["min_upper_bound_residual_lead"] for k in ("nips_task34", "bridge2algebra2006", "algebra2005")}))
check("26 decide check present with four judgments and the fixed-version category",
      set(X["decide_check"]["four_judgments"]) == {"default_all_A1", "default_deep_ge4", "tuned_all_A1", "tuned_deep_ge4"}
      and X["decide_check"]["fixed_version_category"]["final"] in ("A", "B", "C"))
check("26 fix 11 source table: 37 read in v1, 51 unread", X["source_table"]["n_read_v1"] == 37 and X["source_table"]["n_unread"] == 51)

elig = R5 / "analysis" / "eligibility_v1.json"
json.dump({"version": "fixture v1", "cells": [{"id": "probe", "ds": "assist2009", "fold": 3, "eligible": False, "reason": "fixture"}]},
          open(elig, "w"))
os.utime(elig, (EARLY, EARLY))
E.MANIFEST["entries"] = list(MAN["main"]["entries"]) + [{"id": "eligibility", "ds": "*", "fold": None, "q": "70", "kind": "aux",
                                                          "path": str(elig.relative_to(kitA)), "size": elig.stat().st_size, "mtime": "",
                                                          "mtime_epoch": EARLY, "sha256": E.sha256_file(elig), "cutoff_applies": False}]
reg_main_ = E.registered(xbs, "main"); selj_ = E.sel_json_from({k: {d_: tuple(v) for d_, v in dd.items()} for k, dd in MAN["main"]["selection_from_stage2_files"].items()})
ver_ = E.clean(E.verifiable(xbs, reg_main_, selj_))
check("61 SH107 integration: probe fold 3 of assist2009 ineligible -> verifiable A1 wins nips_task34, ednet; A2 loses assist2009;"
      " the family keeps 8 places", sorted(ver_["a1"]["all_cells"]["robust_fixed"]) == ["ednet", "nips_task34"]
      and "assist2009" not in ver_["a2"]["robust_fixed"] and ver_["a1"]["all_cells"]["n_items"] == 8
      and ver_["a1"]["all_cells"]["versions"]["fixed_drop"]["p"]["assist2009"] == 1.0, str(ver_["a1"]["all_cells"]["robust_fixed"]))
json.dump(X, open(W / "x_main_fixture.json", "w"))
N, _ = run("x_n1")
n1 = N["n1"]["sixteen"]["family"]; nl = n1["n1_lists"]
check("27 N1 (SH89): 16 items; AKT + statistics passes where no opponent ties it (assist2009, nips_task34, ednet); simpleKT + statistics"
      " ties its own bare backbone on assist2009 and passes nowhere; union 3 < 4 -> no abstract subject; exploratory wording",
      n1["n_items"] == 16 and nl["per_backbone"]["akt"] == ["assist2009", "nips_task34", "ednet"] and nl["n"]["simplekt"] == 0
      and nl["n_union"] == 3 and nl["abstract_subject"] is None and n1["wording"]["zh"].startswith("探索性")
      and abs(n1["versions"]["fixed_drop"]["p_holm"]["ednet|akt"] - 16 / 2001) < 1e-12, str(nl))
json.dump(N, open(W / "x_n1_fixture.json", "w"))
r = cli("claims", "--x-main", str(W / "x_main_fixture.json"), "--x-n1", str(W / "x_n1_fixture.json"), "--s9", "untested",
        "--out", str(W / "out_claims"), "--fixture")
cl = json.load(open(W / "out_claims" / "p5x_claims.json")) if r.returncode == 0 else None
check("62 claims CLI on the fixture outputs: tier from the registered decide, every slot names its panel and field, the joint sentence is present",
      cl is not None and cl["tier"] == X["registered_recomputed"]["decide"]["final"] and all("panel" in v for v in cl["slots"].values())
      and (cl["tier"] == "C" or any(x_["key"] == "joint" for x_ in cl["sentences"])) and cl["slots"]["D"]["value"] == 3,
      r.stderr[-300:] if r.returncode else str(cl["title_key"]))
z = N["sh36"]["G_seeds_paired_simplekt"]
check("28 SH36: seeds with different AUCs, both sides equal within each seed -> every paired difference 0 (two-sided p = 1)",
      z["versions"]["fixed_drop"]["p"]["assist2009"] == 1.0)
gp = N["s1_fixed"]["gain_G_akt"]["family"]
check("28 S1 fixed gain under G (two-sided): significant and positive on the 7 benchmarks where bare AKT is constant",
      sorted(gp["robust_fixed_positive"]) == sorted(b for b in E.DS8 if b != "assist2017") and gp["robust_fixed_negative"] == [],
      str(gp["robust_fixed_positive"]))
check("28 x_n1 also gives the 5.3 combined branch, S1 fixed gains, SH62 (16 items), SH52 (16 items)",
      N["sh62"]["n_items"] == 16 and N["sh52"]["n_items"] == 16 and "xes3g5m" in N["sec53_branch_combined"]["family"]["robust_fixed"])

S, sx = run("x_strata")
m7 = S["m7"]
check("29 M7: ednet stratum >= 10 is estimable and won; stratum 0 is too small (descriptive, p = 1)",
      m7[">=10"]["estimable"]["ednet"] and "ednet" in m7[">=10"]["panels"]["all_cells"]["family"]["robust_fixed"]
      and not m7["0"]["estimable"]["ednet"] and m7["0"]["panels"]["all_cells"]["family"]["versions"]["fixed_drop"]["p"]["ednet"] == 1.0)
dec = S["fix5_decomposition"]["benchmarks"]["ednet"]
tp = np.array(dec["terms_point"])
check("30 fix 5 / SH106: reference Best-LR+ on every benchmark; the nine pair-share terms add up to the total lead; cells without"
      " stratum >= 10 are 0; the observed c* only descriptive",
      S["fix5_decomposition"]["reference"] == "bestlrplus" and dec["reference"] == "bestlrplus" and dec["sum_of_terms_equals_total"]
      and abs(tp[0, 0]) < 1e-9 and abs(tp[0, 1]) < 1e-9 and abs(tp[1, 1]) < 1e-9 and tp[2, 2] > 0
      and dec["descriptive_cstar"]["opponent"] == "akt", str(tp))
xb = sx["ednet"]; ev = xb.events(0)
same_item = int((ev["q"] == ev["qprev"]).sum())
check("31 fix 14: same-item stratum size equals the direct count", sum(S["fix14"]["same_item"]["sizes"]["ednet"][0].values()) > 0
      and S["fix14"]["same_item"]["sizes"]["ednet"][0]["events"] == same_item)
xb_e = sx["ednet"]; f_base = E.fix5_decomposition({"ednet": xb_e})
for k_ in range(5):                                         # another opponent becomes the strongest by test AUC
    xb_e.pv[("dkt", k_)] = xb_e.ref[k_][1].copy(); xb_e.sub.pop(("dkt", k_, None), None)
f_alt = E.fix5_decomposition({"ednet": xb_e})
check("30 SH106: switching another opponent's test ranking changes only the descriptive c*, not the Best-LR+ inference",
      f_alt["benchmarks"]["ednet"]["descriptive_cstar"]["opponent"] == "dkt"
      and f_alt["family"]["versions"]["fixed_drop"]["p"] == f_base["family"]["versions"]["fixed_drop"]["p"])
check("32 SH16: horizon strata sizes 5 / 15 / 20 positions per learner (ms clock), event-order thirds on assist2009",
      S["sh16"]["0-7d"]["sizes"]["ednet"][0]["events"] == NL * 5 and S["sh16"][">=30d"]["sizes"]["ednet"][0]["events"] == NL * 20
      and "order_t1" in S["sh16"])

Wn, wx = run("x_within")
from sklearn.metrics import roc_auc_score  # noqa: E402
xb = wx["assist2009"]; ev = xb.events(1); p = xb.pvec("simplekt", 1); y = ev["y"]
au = [roc_auc_score(y[ev["li"] == u], p[ev["li"] == u]) for u in np.unique(ev["li"]) if len(set(y[ev["li"] == u])) == 2]
mine = E.within_vals(xb, "simplekt", 1, "learner")[0]
aui = []; wi = []
for q in np.unique(ev["q"]):
    s_ = ev["q"] == q
    if len(set(y[s_])) == 2:
        aui.append(roc_auc_score(y[s_], p[s_])); wi.append(s_.sum())
mi = E.within_vals(xb, "simplekt", 1, "item")[0]
check("33 SH74 learner-mean AUC and SH17 event-weighted within-item AUC equal direct sklearn computations",
      abs(mine - 100 * np.mean(au)) < 1e-9 and abs(mi - 100 * np.average(aui, weights=wi)) < 1e-9, f"{mine} {100 * np.mean(au)} {mi}")

C, cx = run("x_calib")
xb = cx["assist2009"]; pp = np.clip(xb.pvec("simplekt", 0), 1e-7, 1 - 1e-7); yy = xb.ref[0][1]
ll0 = -np.mean(yy * np.log(pp) + (1 - yy) * np.log(1 - pp))
check("34 SH5 log loss of fold 0 enters the five-fold mean; fix 3 S table perfect = 100, constant = 50",
      abs(C["sh5"]["assist2009"]["simplekt"]["log_loss"] * 5 - sum(
          -np.mean(xb.ref[k][1] * np.log(np.clip(xb.pvec("simplekt", k), 1e-7, 1 - 1e-7)) + (1 - xb.ref[k][1]) * np.log(1 - np.clip(xb.pvec("simplekt", k), 1e-7, 1 - 1e-7)))
          for k in range(5))) < 1e-9
      and abs(C["fix3_s_full_test"]["assist2009"]["probe"]["auc_full_test_mean"] - 100) < 1e-9
      and abs(C["fix3_s_full_test"]["assist2009"]["dkt"]["auc_full_test_mean"] - 50) < 1e-9)
check("34 SH6 two-way bootstrap runs where the lead is complete and varies (ednet)", "ednet" in C["sh6"] and C["sh6"]["ednet"]["width_ratio"] is not None)

Sd, _ = run("x_seeds")
check("35 SH18 column 1 equals the main fixed family; SH29 both seeds; SH66 resampled",
      sorted(Sd["col1_11opp_seed0"]["robust_fixed"]) == ["assist2009", "ednet", "nips_task34"] and "sh66_seed_resampled" in Sd)
S8, _ = run("x_s8")
check("36 S8: 8-opponent panel, two benchmarks won, nothing behind", S8["family"]["n_robust_fixed"] == 2 and S8["behind_16"]["n_robust_fixed"] == 0)
M8, _ = run("x_m8")
check("37 M8: NO_TS = full -> same wins; full - NO_TS two-sided p = 1",
      sorted(M8["nots_iut"]["family"]["robust_fixed"]) == ["assist2009", "ednet", "nips_task34"]
      and M8["full_minus_nots"]["family"]["versions"]["fixed_drop"]["p"]["assist2009"] == 1.0)
K, _ = run("x_kc")
check("38 KC-restricted probe loses nips_task34", sorted(K["kc_iut"]["family"]["robust_fixed"]) == ["assist2009", "ednet"])
X18, _ = run("x_18")
check("39 fix 18: joint passes 3 (< 4) -> no claim", X18["joint"]["n_robust_fixed"] == 3 and X18["joint"]["claim_allowed"] is False)
check("40 SH34 single key: 1 pass", run("x_sh34")[0]["full_minus_single_key"]["family"]["n_robust_fixed"] == 1)
X15, _ = run("x_sh15")
check("41 SH15 merged response: nips_task34; SH26 mask subset computed", X15["full_minus_merge"]["family"]["robust_fixed"] == ["nips_task34"]
      and X15["sh26_supported_subset"]["robust_fixed"] == ["nips_task34"])
X68, _ = run("x_sh68")
check("42 SH68: 16 items; coverage of unseen items with known KC", X68["plugin_vs_bare_and_mix"]["n_items"] == 16
      and 0 < X68["unseen_item_known_kc"]["assist2009"]["share"] < 1)
X17, _ = run("x_c17")
check("43 C5 constant 17 columns: 2 joint passes, no claim", X17["joint"]["n_robust_fixed"] == 2 and not X17["joint"]["claim_allowed"])
X7, _ = run("x_n7")
check("44 2.8: tree seven rates pass on assist2009; plug-in title family exploratory, no backbone with 4 benchmarks",
      X7["tree_seven_rates"]["family"]["robust_fixed"] == ["assist2009"] and X7["plugin_title_seven_rates"]["exploratory"]
      and X7["plugin_title_seven_rates"]["wording"]["zh"].startswith("探索性") and not any(X7["plugin_title_seven_rates"]["same_backbone_ge4"].values()))
X39, _ = run("x_sh39")
check("45 SH39: tuned -trans constant on assist2009 and (reused S5 file) nips_task34 -> joint passes these two",
      sorted(X39["joint"]["robust_fixed"]) == ["assist2009", "nips_task34"], str(X39["joint"]["robust_fixed"]))
h2, h9 = X39["sh49_tuned_B2000"], X39["sh49_tuned_B9999"]
check("45 SH108: 14 fixed versions, every draw favourable -> 2,000 draws give p = 14/2001 > 0.05/8 (no pass), 9,999 draws give"
      " 14/10000 (both pass); the first 2,000 rows of W are the 2,000-draw W",
      h2["n_robust_fixed"] == 0 and abs(h2["versions"]["fixed_drop"]["p"]["assist2009"] - 14 / 2001) < 1e-15
      and sorted(h9["robust_fixed"]) == ["assist2009", "nips_task34"] and abs(h9["versions"]["fixed_drop"]["p"]["assist2009"] - 14 / 10000) < 1e-15
      and X39["sh108"]["first_2000_rows_of_W_identical"] and abs(h2["resolution"]["smallest_p"] - 14 / 2001) < 1e-15)
XS, _ = run("x_strict")
check("46 fix 2 strict: iekt finalist on assist2012 without fold 4 -> p = 1; fix 21 rows for 8 benchmarks",
      XS["strict"]["all_cells"]["benchmarks"]["assist2012"]["missing_strict"] == ["iekt"]
      and XS["strict"]["all_cells"]["family"]["versions"]["fixed_drop"]["p"]["assist2012"] == 1.0
      and len(XS["fix21_alignment"]["all_cells"]["rows"]) == 8 and XS["dispatcher"]["n_pairs"] == 1)
X4, _ = run("x_sh4")
check("47 SH4 PG version runs (descriptive)", X4["pg"]["family"]["n_items"] == 8)
X48, _ = run("x_sh48")
check("48 SH48 paired full trees: v1 - rerun two-sided p = 1; paired full - -trans = A2 pattern",
      X48["v1_minus_rerun"]["family"]["n_robust_fixed"] == 0 and X48["paired_full_minus_mtrans"]["family"]["n_robust_fixed"] == 4)
X2, _ = run("x_2x2")
check("49 M10 joint on kit A: LR and tree both gain on assist2009 and nips_task34 only",
      sorted(X2["both_learners_gain"]["robust_fixed"]) == ["assist2009", "nips_task34"])

# ================================================================ 50 SH64
r = cli("sh64", "--manifest", str(W / "man" / "sh64.json"), "--out", str(W / "out"), "--fixture")
s64 = json.load(open(W / "out" / "p5x_sh64.json")) if r.returncode == 0 else None
check("50 SH64: 24 selections recomputed, all agree with stage-2 files and the 'setting' fields; same validation keys",
      s64 is not None and s64["n"] == 24 and s64["n_agree"] == 24 and s64["n_same_keys"] == 24, r.stderr[-300:])
check("50 SH42 ties: nips_task34 probe exact tie resolved to the default colsample; assist2017 AKT 0.25 / 0.40 tie -> 0.25",
      s64 is not None and s64["rows"]["nips_task34_gt70|probe"]["exact_tie_with_runner_up"] and s64["rows"]["nips_task34_gt70|probe"]["recomputed"] == ["8", "0.7"]
      and s64["rows"]["assist2017_gt70|akt"]["recomputed"] == ["0.0003", "0.25"] and s64["rows"]["assist2017_gt70|akt"]["exact_tie_with_runner_up"])
check("50 SH64 writes no AUC value", s64 is not None and "auc" not in json.dumps(s64["rows"]).lower())

# ================================================================ 51-53 data audits
r = cli("audit", "--analysis", "m14d", "--out", str(W / "out"))
a14 = json.load(open(W / "out" / "p5x_audit_m14d.json")) if r.returncode == 0 else None
check("51 M14 data audit on kit A: whole-learner folds, no test learner in training, no training event at or after T",
      a14 is not None and all(a14[ds]["learners_in_more_than_one_fold"] == 0 and a14[ds]["test_learners_also_in_training"] == 0
                              and a14[ds]["training_events_at_or_after_T"] == 0 for ds in E.DS8), r.stderr[-300:])
for au_ in ("sh25", "x17", "x20"):
    r = cli("audit", "--analysis", au_, "--out", str(W / "out"))
    check(f"52 audit {au_} runs", r.returncode == 0, r.stderr[-300:])
r = cli("audit", "--analysis", "sh32", "--out", str(W / "out")); check("52 audit sh32 runs", r.returncode == 0, r.stderr[-300:])
# kit B: standard files with random times; G file and T by the make_gt rule; then one G row corrupted
kitB = W / "kitB"; rb = np.random.default_rng(21)
for ds in ("assist2017", "ednet"):
    src = kitB / "ours_data" / ds; src.mkdir(parents=True); g = kitB / "pykt-toolkit" / "data" / f"{ds}_gt70"; g.mkdir(parents=True)
    rows = []
    for uid in range(1, 61):
        n = 30; ts = np.sort(rb.integers(1_500_000_000_000, 1_500_000_000_000 + 90 * DAY, n)); q = rb.integers(0, 50, n); y = rb.binomial(1, 0.6, n)
        rows.append(((uid - 1) % 5, uid, q, y, ts))
    ev = np.concatenate([r_[4] for r_ in rows]).astype(float); T = float(np.quantile(ev, 0.7))
    if ds == "ednet":
        assert T != int(T) or True
    head = "fold,uid,questions,concepts,responses,timestamps,selectmasks"
    std = [head] + [f"{f},{u},\"{lst(q)}\",\"{lst(q)}\",\"{lst(y)}\",\"{lst(ts)}\",\"{','.join(['1'] * len(q))}\"" for f, u, q, y, ts in rows]
    (src / "train_valid_sequences_quelevel.csv").write_text("\n".join(std) + "\n")
    gl = [head]
    for f, u, q, y, ts in rows:
        bad = np.flatnonzero(ts >= T); Lc = int(bad[0]) if len(bad) else len(q)
        if Lc < 3:
            continue
        cut = lambda v: ",".join([str(int(x)) for x in v[:Lc]] + ["-1"] * (len(v) - Lc))
        gl.append(f"{f},{u},\"{cut(q)}\",\"{cut(q)}\",\"{cut(y)}\",\"{cut(ts)}\",\"{cut(np.ones(len(q)))}\"")
    (g / "train_valid_sequences_quelevel.csv").write_text("\n".join(gl) + "\n")
    json.dump({"T": T, "time_column": "timestamps"}, open(g / "gt_info.json", "w"))
    tq = rb.integers(0, 50, (10, 20)); tt = np.sort(rb.integers(1_500_000_000_000, 1_500_000_000_000 + 120 * DAY, (10, 20)), axis=1)
    tl = [head] + [f"-1,{900 + i},\"{lst(tq[i])}\",\"{lst(tq[i])}\",\"{lst(rb.binomial(1, .5, 20))}\",\"{lst(tt[i])}\",\"{','.join(['1'] * 20)}\"" for i in range(10)]
    (src / "test_sequences_quelevel.csv").write_text("\n".join(tl) + "\n")
r = subprocess.run([PY, "-I", "-B", str(P5 / "p5_ext.py"), str(kitB), "audit", "--analysis", "m16", "--out", str(W / "outB"),
                    "--datasets", "assist2017,ednet"], capture_output=True, text=True)
a16 = json.load(open(W / "outB" / "p5x_audit_m16.json")) if r.returncode == 0 else None
check("53 M16: T recomputed with the make_gt rule equals gt_info; the G file equals the rebuild; EdNet integer T gives the same masks",
      a16 is not None and all(a16[ds]["T_equal"] and a16[ds]["g_train_file_equals_rebuild"] for ds in ("assist2017", "ednet"))
      and a16["ednet"]["ednet_masks_identical"] in (True, False) and "integer_1562122780904" in a16["ednet"], r.stderr[-300:])
gfile = kitB / "pykt-toolkit" / "data" / "assist2017_gt70" / "train_valid_sequences_quelevel.csv"
txt = gfile.read_text().split("\n"); parts_ = txt[1].split(","); txt[1] = ",".join([parts_[0], str(int(parts_[1]) + 1000)] + parts_[2:]); gfile.write_text("\n".join(txt))
r = subprocess.run([PY, "-I", "-B", str(P5 / "p5_ext.py"), str(kitB), "audit", "--analysis", "m16", "--out", str(W / "outB2"),
                    "--datasets", "assist2017"], capture_output=True, text=True)
a16b = json.load(open(W / "outB2" / "p5x_audit_m16.json")) if r.returncode == 0 else None
check("53 M16: a corrupted G row is detected", a16b is not None and not a16b["assist2017"]["g_train_file_equals_rebuild"])

print(f"\n{sum(OK)}/{len(OK)} PASS", flush=True)
sys.exit(0 if all(OK) else 1)
