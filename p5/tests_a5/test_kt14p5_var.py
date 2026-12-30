"""Offline CPU test. From the source root run python -I -B p5/tests_a5/test_kt14p5_var.py.
No positional arguments. Synthetic inputs and derived files live only in a new temporary directory.

CPU tests of p5/kt14p5_var.py on synthetic data only (append 5).

V1 switch off = kt12b -> kt14 bit for bit (synthetic data, folds 0 and 1, valid and test prediction files).
V2 SH53 numeric fixture (P5_MERGE_R, append 4 section 2.5): two response modes with 10 and 90 attempts, correct 8 / 72 and
   1 / 79, prior 0.6. Pooled rate 0.8 in both cases: case 1 full = merged mode by mode; case 2 merged as in case 1 while
   the full rates fall (0.1) and rise (79/90 = 0.878). Shrunk values within 1e-6 of the hand values; pn unchanged;
   pt1_d = pt1 - prior. Also: a four-tuple key with four modes, a KC key, and a second path that is not pooled.
V3 P5_MERGE_R end to end: every matrix handed to XGBoost (valid, train, test) equals the switch-off run bit for bit
   outside pt1-pt7, pt1_d, pt3_d; pn and the missing pattern unchanged; the test matrix's pt values equal an independent
   dictionary recomputation (pooled per path from the captured training keys and labels) within 1e-6.
V4 P5_CONST=pt*:pn*:trans_te: exactly the 17 registered columns, 0 in every row of every matrix, width unchanged (113),
   all other columns bit for bit as in the switch-off run.
V5 column sampling: XGBoost stumps with eta 0 and the production sampling settings (hist, subsample 0.8,
   colsample_bytree 0.7, seed 1) pick, tree by tree, the strongest sampled column. The pick sequences are identical for
   the full and the same-width constant matrix and for an independent redraw of the data, and differ once the 17 columns
   are dropped (power check): per-tree column sampling depends only on the seed and the number of columns.
V6 P5_NEUTRAL7: pt1-pt7 equal the q_te column (the shrinkage prior) wherever the switch-off run has a value and are
   missing where it is missing; pt1_d, pt3_d are 0 / missing likewise; all other columns (pn1-pn7, trans_te, ...) bit for
   bit unchanged.
V7 guards: two switches at once, or a P5_CONST that matches no column, stop the run.
V8 P5_KC_FIRST (QM_TRAIN_ONLY=0): every matrix equals, bit for bit, the unchanged probe run on a copy of the data whose
   concepts fields were cut to the first listed KC (rewritten here from the CSV text); the KC columns did change.
V9 P5_KC_UNKNOWN with QM_TRAIN_ONLY=1: equals the unchanged probe (QM_TRAIN_ONLY=1) on a copy in which every question
   without a KC in train_valid gets the KC id max + 1; the matrices did change.
V10 registered SH14 run (QM_TRAIN_ONLY=1 P5_KC_FIRST=1 P5_KC_UNKNOWN=1): matrices equal the unchanged probe on a copy with
   both rewrites; through the real entry points, the wrapper's prediction files equal kt12b_generic.py's on the rewritten
   copy byte for byte, and their keys and labels equal those of the switch-off run (scored positions unchanged).
V11 guards: P5_KC_UNKNOWN without QM_TRAIN_ONLY=1, or a KC switch together with P5_MERGE_R, stops the run.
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

import subprocess
from collections import defaultdict

import numpy as np

HERE = Path(__file__).resolve().parent; P5 = HERE.parent; OURS = P5.parent / "ours"
PY = sys.executable; RESULTS = []
sys.path.insert(0, str(P5))
import kt14p5_var as V  # noqa: E402

K14 = V.K14


def ok(name, cond, info=""):
    RESULTS.append((name, bool(cond))); print(f"{'PASS' if cond else 'FAIL'} {name} {info}", flush=True)


def same_bits(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == np.float32:
        return bool((a.view(np.uint32) == b.view(np.uint32)).all())
    return bool(np.array_equal(a, b, equal_nan=True))


D = W / "data"
subprocess.run([PY, "-I", "-B", str(HERE / "make_syn_a5.py"), str(D / "syn_gt70"), "--learners", "300", "--test_learners", "100",
                "--repeat", "0.3", "--seed", "3"], check=True)
BASE = {k: v for k, v in os.environ.items() if k not in V.SWITCHES}
BASE.update(KT_CHECK_ROOT=str(W), TS_SHIFT="3", NO_IDORDER="1", NO_TS="0", KT_KINDS="test", XGB_DEVICE="cpu")


def run(args, env, log):
    r = subprocess.run([PY, "-I", "-B", "-X", "utf8"] + [str(x) for x in args], env=env, capture_output=True, text=True)
    (W / log).write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
    return r


# V1 ------------------------------------------------------------------------------------------------------------------
env = dict(BASE, FOLDS="0:1")
ra = run([OURS / "kt12b_generic.py", D, "syn_gt70", "--out", W / "off_kt12b", "--tag", "s_full"], env, "v1_kt12b.log")
rb = run([P5 / "kt14p5_var.py", D, "syn_gt70", "--out", W / "off_wrap", "--tag", "s_full"], env, "v1_wrapper.log")
names = [f"syn_gt70_question_s_full_{k}_fold{f}.npy" for f in (0, 1) for k in ("valid", "test")]
eq = ra.returncode == 0 and rb.returncode == 0 and all(
    (W / "off_kt12b" / n).exists() and (W / "off_wrap" / n).exists()
    and (W / "off_kt12b" / n).read_bytes() == (W / "off_wrap" / n).read_bytes() for n in names)
ok("V1 switch off: wrapper = kt12b_generic.py byte for byte (folds 0, 1; valid, test)", eq, f"({len(names)} files)")

# V2 ------------------------------------------------------------------------------------------------------------------
NQ = 10


def k1(a, r, qt):
    return (a * 2 + r) * NQ + qt


def k4(q1, r1, q2, r2, qt):
    return (((q1 * 2 + r1) * (2 * NQ)) + (q2 * 2 + r2)) * NQ + qt


def fixture(specs, queries, prior=0.6):
    """specs: (column, key, attempts, correct); queries: (column, key) -> (full F, merged F) of the queries.
    Every key column also gets one attempt on an unrelated path (question 9 -> question 9): the unchanged lookup needs a
    non-empty table per key type, as real data always provide."""
    specs = list(specs) + [(j, k4(9, 0, 9, 0, 9) if j == 3 else k1(9, 0, 9), 1, 0) for j in range(7)]
    n = sum(s[2] for s in specs); Kk = np.full((n, 7), -1, np.int64); y = np.zeros(n, np.float32); i = 0
    for col, key, att, cor in specs:
        Kk[i:i + att, col] = key; y[i:i + cor] = 1; i += att
    Kq = np.full((len(queries), 7), -1, np.int64)
    for r, (col, key) in enumerate(queries):
        Kq[r, col] = key
    pr = np.full(len(queries), prior); V._NQ["nq"] = NQ
    return V._orig_lookup(V._orig_tables(Kk, y), Kq, pr), V._orig_lookup(V.tables_merge(Kk, y), Kq, pr)


hand = lambda att, rate, prior=0.6: (att * rate + 20 * prior) / (att + 20)
Q2 = [(0, k1(3, 0, 7)), (0, k1(3, 1, 7))]
F1, M1 = fixture([(0, k1(3, 0, 7), 10, 8), (0, k1(3, 1, 7), 90, 72)], Q2)
F2, M2 = fixture([(0, k1(3, 0, 7), 10, 1), (0, k1(3, 1, 7), 90, 79)], Q2)
h08 = np.array([hand(10, 0.8), hand(90, 0.8)]); hfull2 = np.array([hand(10, 0.1), hand(90, 79 / 90)])
c1 = np.abs(F1[:, 0] - h08).max() <= 1e-6 and np.abs(M1[:, 0] - h08).max() <= 1e-6 and same_bits(F1, M1)
c2 = (np.abs(F2[:, 0] - hfull2).max() <= 1e-6 and np.abs(M2[:, 0] - h08).max() <= 1e-6 and same_bits(M2, M1)
      and F2[0, 0] < F1[0, 0] and F2[1, 0] > F1[1, 0])
cpn = all(np.array_equal(X[:, 1], np.log1p(np.array([10, 90], np.float32))) for X in (F1, M1, F2, M2))
cd = all(np.abs(X[:, 14] - (X[:, 0] - 0.6)).max() <= 1e-6 for X in (F1, M1, F2, M2))
ok("V2 SH53 case 1 (8/10, 72/90): full = merged mode by mode = hand values", c1, f"full {np.round(F1[:, 0], 6)} merged {np.round(M1[:, 0], 6)} hand {np.round(h08, 6)}")
ok("V2 SH53 case 2 (1/10, 79/90): merged as case 1; full falls (0.1) and rises (0.878)", c2,
   f"full {np.round(F2[:, 0], 6)} hand {np.round(hfull2, 6)}; merged {np.round(M2[:, 0], 6)}")
ok("V2 counts pn = log1p(10, 90) unchanged, pt1_d = pt1 - prior", cpn and cd)
q4 = [(3, k4(2, r1, 5, r2, 7)) for r1 in (0, 1) for r2 in (0, 1)] + [(3, k4(4, 0, 5, 0, 7)), (4, k1(6, 0, 7)), (4, k1(6, 1, 7))]
s4 = [(3, k4(2, r1, 5, r2, 7), att, cor) for (r1, r2), att, cor in zip([(0, 0), (0, 1), (1, 0), (1, 1)], (5, 15, 30, 50), (1, 9, 24, 46))]
s4 += [(3, k4(4, 0, 5, 0, 7), 10, 3), (4, k1(6, 0, 7), 10, 1), (4, k1(6, 1, 7), 90, 79)]
F4, M4 = fixture(s4, q4)
h4 = np.array([hand(a, 0.8) for a in (5, 15, 30, 50)] + [hand(10, 0.3)])
hkc = np.array([hand(10, 0.8), hand(90, 0.8)])
c4 = (np.abs(M4[:5, 6] - h4).max() <= 1e-6 and np.abs(F4[4, 6] - hand(10, 0.3)) <= 1e-6 and np.abs(M4[5:, 8] - hkc).max() <= 1e-6
      and np.abs(F4[5:, 8] - hfull2).max() <= 1e-6)
ok("V2 four-tuple key (4 modes pooled), separate path not pooled, KC key pooled", c4, f"merged 4-tuple {np.round(M4[:5, 6], 6)}")

# V3 - V7 --------------------------------------------------------------------------------------------------------------
ALL = V.BASE_NAMES + K14.PAIRS
NB = len(V.BASE_NAMES); PT = [NB + 2 * j for j in range(7)]; PN = [NB + 2 * j + 1 for j in range(7)]; D1, D3 = NB + 14, NB + 15
QTE = ALL.index("q_te")


def cap(name, extra, data=None):
    r = run([HERE / "run_capture.py", W / f"cap_{name}.npz", data or D, "syn_gt70", "--out", W / f"out_{name}", "--tag", f"t_{name}"],
            dict(BASE, FOLDS="0", **extra), f"cap_{name}.log")
    return dict(np.load(W / f"cap_{name}.npz")) if r.returncode == 0 else None


off, mr = cap("off", {}), cap("mr", {"P5_MERGE_R": "1"})
c17, n7 = cap("c17", {"P5_CONST": "pt*:pn*:trans_te"}), cap("n7", {"P5_NEUTRAL7": "1"})
ndm = len([k for k in off if k.startswith("dm")]) if off else 0
ok("V3-V6 capture runs completed (3 matrices per run: valid, train, test)", all(x is not None for x in (off, mr, c17, n7)) and ndm == 3, f"({ndm})")


def cols_except(X, skip):
    keep = [i for i in range(X.shape[1]) if i not in set(skip)]
    return X[:, keep]


if mr is not None and off is not None:
    PTD = PT + [D1, D3]
    c_other = all(same_bits(cols_except(off[f"dm{i}"], PTD), cols_except(mr[f"dm{i}"], PTD)) for i in range(ndm))
    c_pn = all(same_bits(off[f"dm{i}"][:, PN], mr[f"dm{i}"][:, PN]) for i in range(ndm))
    c_nan = all(np.array_equal(np.isnan(off[f"dm{i}"][:, PTD]), np.isnan(mr[f"dm{i}"][:, PTD])) for i in range(ndm))
    changed = sum(int((np.nan_to_num(off[f"dm{i}"][:, PT], nan=-9) != np.nan_to_num(mr[f"dm{i}"][:, PT], nan=-9)).sum()) for i in range(ndm))
    ok("V3 MERGE_R: other columns bit for bit, pn and missing pattern unchanged, pt values changed", c_other and c_pn and c_nan and changed > 0,
       f"({changed} pt values changed)")
    # independent recomputation for the test matrix: tables of the full training rows (first tables call), last lookup
    tv = (D / "syn_gt70" / "train_valid_sequences_quelevel.csv").read_text().splitlines()[1:]
    te = (D / "syn_gt70" / "test_sequences_quelevel.csv").read_text().splitlines()[1:]
    nq = 1 + max(int(x) for line in tv + te for x in line.split("\"")[1].split(","))

    def path(key, j):
        hi, qt = divmod(int(key), nq)
        if j == 3:
            a, b = divmod(hi, 2 * nq)
            return (a // 2, b // 2, qt)
        return (hi // 2, qt)
    Ktr, ytr = mr["tb0_K"], mr["tb0_y"]
    nlk = len([k for k in mr if k.startswith("lk") and k.endswith("_F")]); last = nlk - 1
    Kq, pq, Fq = mr[f"lk{last}_K"], mr[f"lk{last}_prior"], mr[f"lk{last}_F"]
    exp = np.full((len(Kq), 7), np.nan)
    for j in range(7):
        s, n, S, N = defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(float)
        for key, yy in zip(Ktr[:, j], ytr):
            if key >= 0:
                s[int(key)] += float(yy); n[int(key)] += 1.0
        for key in n:
            S[path(key, j)] += s[key]; N[path(key, j)] += n[key]
        for i, key in enumerate(Kq[:, j]):
            if key >= 0:
                att = n.get(int(key), 0.0); rate = S[path(key, j)] / N[path(key, j)] if att > 0 else 0.0
                exp[i, j] = (att * rate + 20 * pq[i]) / (att + 20)
    got = Fq[:, [2 * j for j in range(7)]].astype(np.float64)
    c_ind = np.array_equal(np.isnan(exp), np.isnan(got)) and np.nanmax(np.abs(exp - got)) <= 1e-6
    c_dm = same_bits(Fq, mr[f"dm{ndm - 1}"][:, NB:])
    ok("V3 MERGE_R: test-matrix pt = independent per-path pooling (<= 1e-6), = lookup output in the matrix", c_ind and c_dm,
       f"(max |diff| {np.nanmax(np.abs(exp - got)):.2e} over {int((~np.isnan(exp)).sum())} values; {nlk} lookups)")

if c17 is not None and off is not None:
    tgt = [i for i, nm in enumerate(ALL) if V.matches(nm, V.patterns("pt*:pn*:trans_te"))]
    want = ["trans_te"] + [f"{a}{j}" for j in range(1, 8) for a in ("pt", "pn")] + ["pt1_d", "pt3_d"]
    c_names = sorted(ALL[i] for i in tgt) == sorted(want) and len(tgt) == 17
    c_zero = all((c17[f"dm{i}"][:, tgt] == 0).all() for i in range(ndm))
    c_rest = all(same_bits(cols_except(off[f"dm{i}"], tgt), cols_except(c17[f"dm{i}"], tgt)) for i in range(ndm))
    c_w = all(c17[f"dm{i}"].shape == off[f"dm{i}"].shape and off[f"dm{i}"].shape[1] == 113 for i in range(ndm))
    ok("V4 CONST: the 17 registered columns are 0 everywhere, width 113, all other columns bit for bit", c_names and c_zero and c_rest and c_w,
       f"({[ALL[i] for i in tgt]})")

    import xgboost as xgb
    rng = np.random.default_rng(5); n, p = 20000, len(ALL); non = [i for i in range(p) if i not in tgt]
    w = np.zeros(p); w[rng.permutation(non)] = 3.0 * 0.7 ** np.arange(len(non)); w[tgt] = 1e-3
    prm = {"objective": "binary:logistic", "tree_method": "hist", "device": "cpu", "max_depth": 1, "eta": 0.0, "subsample": 0.8,
           "colsample_bytree": 0.7, "min_child_weight": 20, "lambda": 2.0, "seed": 1}

    def picks(X, y, cols):
        bst = xgb.train(prm, xgb.DMatrix(X, y), 300)
        df = bst.trees_to_dataframe(); root = df[df["Node"] == 0].sort_values("Tree")
        return [cols[int(f[1:])] if f != "Leaf" else -1 for f in root["Feature"]]

    def draw(seed):
        r = np.random.default_rng(seed); X = r.normal(size=(n, p)).astype(np.float32)
        return X, (r.random(n) < 1 / (1 + np.exp(-(X.astype(np.float64) @ w)))).astype(np.float32)
    X, y = draw(11); Xc = X.copy(); Xc[:, tgt] = 0.0; X2, y2 = draw(12)
    s_full, s_const = picks(X, y, list(range(p))), picks(Xc, y, list(range(p)))
    s_redraw, s_drop = picks(X2, y2, list(range(p))), picks(X[:, non], y, non)
    c_same = s_full == s_const == s_redraw and -1 not in s_full
    ok("V5 per-tree column sampling: full = same-width constant = redrawn data; dropping the 17 columns changes it",
       c_same and s_drop != s_full,
       f"(300 trees; distinct picks {len(set(s_full))}; differing trees after drop {sum(a != b for a, b in zip(s_full, s_drop))})")

if n7 is not None and off is not None:
    good = True
    for i in range(ndm):
        A, B = off[f"dm{i}"], n7[f"dm{i}"]
        for c in PT:
            pres = ~np.isnan(A[:, c])
            good &= bool(np.array_equal(np.isnan(B[:, c]), ~pres) and (B[pres, c] == B[pres, QTE]).all())
        for c in (D1, D3):
            pres = ~np.isnan(A[:, c])
            good &= bool(np.array_equal(np.isnan(B[:, c]), ~pres) and (B[pres, c] == 0).all())
        good &= same_bits(cols_except(A, PT + [D1, D3]), cols_except(B, PT + [D1, D3]))
    ok("V6 NEUTRAL7: pt1-pt7 = prior (q_te) where present, missing where missing; pt1_d = pt3_d = 0; rest bit for bit", good)

g = []
for envx in ({"P5_MERGE_R": "1", "P5_NEUTRAL7": "1"}, {"P5_CONST": "zzz*"}):
    try:
        V.install(envx); g.append(False)
    except SystemExit:
        g.append(True)
ok("V7 guards: two switches / an unmatched P5_CONST stop the run", all(g))


# V8 - V11 (SH14) --------------------------------------------------------------------------------------------------------
def kc_copy(dst, first, unknown):
    """rewrite the concepts fields of the synthetic files as the KC switches should, from the CSV text"""
    files = ["train_valid_sequences_quelevel.csv", "test_sequences_quelevel.csv"]
    txt = {f: (D / "syn_gt70" / f).read_text().splitlines() for f in files}
    known, mx = set(), -1
    for f in files:
        for line in txt[f][1:]:
            p = line.split("\"")
            for q, c in zip(p[1].split(","), p[3].split(",")):
                if c != "-1" and q != "-1":
                    mx = max(mx, max(int(x) for x in c.split("_")))
                    if f.startswith("train_valid"):
                        known.add(int(q))
    U = str(mx + 1); (dst / "syn_gt70").mkdir(parents=True, exist_ok=True); n_unk = 0
    for f in files:
        out = [txt[f][0]]
        for line in txt[f][1:]:
            p = line.split("\""); new = []
            for q, c in zip(p[1].split(","), p[3].split(",")):
                if c != "-1" and unknown and q != "-1" and int(q) not in known:
                    new.append(U); n_unk += 1
                elif c != "-1" and first:
                    new.append(c.split("_")[0])
                else:
                    new.append(c)
            p[3] = ",".join(new); out.append("\"".join(p))
        (dst / "syn_gt70" / f).write_text("\n".join(out) + "\n")
    return U, n_unk


def all_same(A, B):
    return A is not None and B is not None and all(same_bits(A[f"dm{i}"], B[f"dm{i}"]) for i in range(3))


def any_diff(A, B):
    return A is not None and B is not None and any(not same_bits(A[f"dm{i}"], B[f"dm{i}"]) for i in range(3))


U1, _ = kc_copy(W / "data_first", True, False); U2, n2 = kc_copy(W / "data_unk", False, True); U3, n3 = kc_copy(W / "data_both", True, True)
kc_first, oracle_first = cap("kcfirst", {"P5_KC_FIRST": "1"}), cap("oracle_first", {}, W / "data_first")
KCN = ALL.index("kc_n")
multi = off is not None and kc_first is not None and any((off[f"dm{i}"][:, KCN] != kc_first[f"dm{i}"][:, KCN]).any() for i in range(3))
ok("V8 KC_FIRST = unchanged probe on first-KC files (bit for bit); kc_n changed", all_same(kc_first, oracle_first) and multi)
off_qm = cap("off_qm", {"QM_TRAIN_ONLY": "1"})
kc_unk, oracle_unk = cap("kcunk", {"QM_TRAIN_ONLY": "1", "P5_KC_UNKNOWN": "1"}), cap("oracle_unk", {"QM_TRAIN_ONLY": "1"}, W / "data_unk")
ok("V9 KC_UNKNOWN (QM_TRAIN_ONLY=1) = unchanged probe on files with the fixed unknown KC; matrices changed",
   all_same(kc_unk, oracle_unk) and any_diff(kc_unk, off_qm), f"(unknown KC id {U2}, {n2} rewritten positions)")
SW = {"QM_TRAIN_ONLY": "1", "P5_KC_FIRST": "1", "P5_KC_UNKNOWN": "1"}
kc_all, oracle_all = cap("kcall", SW), cap("oracle_all", {"QM_TRAIN_ONLY": "1"}, W / "data_both")
rw = run([P5 / "kt14p5_var.py", D, "syn_gt70", "--out", W / "kc1_wrap", "--tag", "p5_kc1"], dict(BASE, FOLDS="0", **SW), "v10_wrapper.log")
ro = run([OURS / "kt12b_generic.py", W / "data_both", "syn_gt70", "--out", W / "kc1_oracle", "--tag", "p5_kc1"],
         dict(BASE, FOLDS="0", QM_TRAIN_ONLY="1"), "v10_oracle.log")
files_eq, keys_eq = rw.returncode == 0 and ro.returncode == 0, True
for kind in ("valid", "test"):
    a, b = W / "kc1_wrap" / f"syn_gt70_question_p5_kc1_{kind}_fold0.npy", W / "kc1_oracle" / f"syn_gt70_question_p5_kc1_{kind}_fold0.npy"
    files_eq &= a.exists() and b.exists() and a.read_bytes() == b.read_bytes()
    if a.exists():
        A_, O_ = np.load(a), np.load(W / "off_wrap" / f"syn_gt70_question_s_full_{kind}_fold0.npy")
        keys_eq &= A_.shape == O_.shape and bool((A_[[0, 1, 3]] == O_[[0, 1, 3]]).all())
    else:
        keys_eq = False
ok("V10 SH14 run (3 switches): matrices = unchanged probe on rewritten files; prediction files byte for byte; keys/labels = switch off",
   all_same(kc_all, oracle_all) and files_eq and keys_eq, f"(unknown KC id {U3}, {n3} rewritten unknown positions)")
g = []
for envx in ({"P5_KC_UNKNOWN": "1"}, {"P5_KC_FIRST": "1", "P5_MERGE_R": "1"}):
    try:
        V.install(envx, str(D), "syn_gt70"); g.append(False)
    except SystemExit:
        g.append(True)
ok("V11 guards: KC_UNKNOWN without QM_TRAIN_ONLY=1, or a KC switch with MERGE_R, stops the run", all(g))
print(f"{sum(c for _, c in RESULTS)}/{len(RESULTS)} PASS")
sys.exit(0 if all(c for _, c in RESULTS) else 1)
