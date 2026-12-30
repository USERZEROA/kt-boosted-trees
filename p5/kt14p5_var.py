"""Paper 5 append 4, sections 2.5, 2.7, 2.8 and 2.12e: variants of the probe ours/kt12b_generic.py -> ours/kt14_pairs2.py.

The probe files are imported unchanged. With no switch set nothing is replaced and the run is kt12b_generic.py itself
(executed through runpy exactly as its own __main__ block runs it). P5_MERGE_R, P5_CONST and P5_NEUTRAL7 each replace one
function of kt14_pairs2 (P5_CONST also wraps the output of kt9_rich2.build4, the base block that holds trans_te); at most
one of them. The KC switches P5_KC_FIRST and P5_KC_UNKNOWN (SH14) act on the KC field where the pyKT files are read; they
may be combined with each other and with the existing QM_TRAIN_ONLY, not with the other three.

P5_MERGE_R=1 (2.5; SH15, SH26, SH53): kt14_pairs2.tables is replaced. For each of the seven key types the path is the
  key without its response bit (the four-tuple key without both response bits): (q_{t-1}) -> q_t, (q_{t-2}) -> q_t,
  (q*) -> q_t, (q_{t-1}, q_{t-2}) -> q_t, (c_{t-1}) -> q_t, (q**) -> q_t, (q_{t-3}) -> q_t. Within a path the correct
  counts and the attempt counts of all response modes are summed first; the pooled rate replaces each mode's own rate in
  the unchanged shrinkage of lookup: the table carries s' = n_mode * pooled, so pt = (n_mode * pooled + 20 * prior) /
  (n_mode + 20). Counts (pn = log1p(n_mode)), missing values, priors and the back-off of unseen keys are unchanged;
  pt1_d and pt3_d are recomputed by lookup from the new pt1 and pt3. Out-of-fold construction is unchanged (tables is
  called for the training rows of every inner fold as before). kt14_pairs2.keys is wrapped only to read n_question
  (needed to decode the keys); it returns the same arrays.
P5_CONST=<names> (2.7; registered value pt*:pn*:trans_te): the named columns (DROP syntax: exact names or prefix*,
  separated by : , or ;) are set to the constant 0 in every row, missing values included. Position, number and dtype of
  all columns stay unchanged, and so do the keep mask, the booster settings, the round limit, early stopping and the seed.
  Columns of PAIRS are set in lookup's output, columns of the base block (K.FEATS + K7.SEM + K8.EXTRA + K9.EXTRA2, e.g.
  trans_te) in build4's output.
P5_NEUTRAL7=1 (2.8): kt14_pairs2.lookup is replaced: pt1-pt7 are set to their shrinkage prior (the training difficulty of
  the current question, the value the unchanged lookup gives a key never seen in the tables) wherever the key exists and
  stay missing where it does not; pt1_d and pt3_d are therefore 0 (missing where pt1 / pt3 are missing). pn1-pn7, missing
  values and trans_te are unchanged.
P5_KC_FIRST=1 (2.12e, SH14; after the 12-12 cross-check, M-4): every question keeps only its first KC as listed in the
  pyKT files, the rule of the deep opponents (they read the first concept of each question). Applied to the concepts
  column of every *_sequences_quelevel.csv the run reads (pandas.read_csv is wrapped), so kt12b's KC-set similarity and
  concept co-occurrence and the KC features of kt1 / kt14 all see one KC per question.
P5_KC_UNKNOWN=1 (SH14; needs QM_TRAIN_ONLY=1, the existing switch with which kt12b reads the question -> KC table from the
  training-period file train_valid_sequences_quelevel.csv only): a question without a KC in that file gets one fixed
  unknown KC (id = largest KC id in the files read + 1) wherever it occurs. That KC has no training statistics, and kt12b
  gives such questions the empty KC set (no similarity to anything). Positions without any KC stay without one, so the
  scored positions (keys) never change.
  Registered SH14 run: QM_TRAIN_ONLY=1 P5_KC_FIRST=1 P5_KC_UNKNOWN=1 -> ours_results/p5/kc_restricted, tag p5_kc1.

Run from ours/ like the probe (ours_cpu.sbatch), e.g.
  env TS_SHIFT=3 NO_IDORDER=1 NO_TS=0 KT_KINDS=test FOLDS=k P5_MERGE_R=1 ../env/bin/python -I -X utf8 \
      ../p5/kt14p5_var.py ../ours_data <ds>_gt70 --out ../ours_results/p5/merge_r --tag p5_mr
The log names the switch and the columns it touches (no result).
"""
import hashlib
import os
import re
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OURS = Path(__file__).resolve().parent.parent / "ours"
sys.path.insert(0, str(OURS))
import kt1_gbdt as K  # noqa: E402
import kt7_semantic as K7  # noqa: E402
import kt8_rich as K8  # noqa: E402
import kt9_rich2 as K9  # noqa: E402
import kt14_pairs2 as K14  # noqa: E402

SWITCHES = ("P5_MERGE_R", "P5_CONST", "P5_NEUTRAL7")
KC_SWITCHES = ("P5_KC_FIRST", "P5_KC_UNKNOWN")
_orig_read_csv = pd.read_csv
KC = {"first": False, "unknown": False, "known": set(), "U": ""}
BASE_NAMES = K.FEATS + K7.SEM + K8.EXTRA + K9.EXTRA2
_orig_tables, _orig_lookup, _orig_keys, _orig_build4 = K14.tables, K14.lookup, K14.keys, K9.build4
_NQ = {}


def patterns(spec):
    return [x for x in re.split(r"[,:;]", spec) if x]


def matches(name, pats):                         # the DROP rule of kt14_pairs2
    return any((name.startswith(p[:-1]) if p.endswith("*") else name == p) for p in pats)


# ---------------------------------------------------------------- P5_MERGE_R
def keys_nq(rows, S, nq):
    _NQ["nq"] = int(nq)
    return _orig_keys(rows, S, nq)


def path_of(u, j, nq):
    """path id of keys u of key type j (0-based column of kt14_pairs2.keys): the key with its response bit(s) cleared"""
    hi, qt = u // nq, u % nq
    if j == 3:                                    # (((q1 * 2 + r1) * 2nq) + (q2 * 2 + r2)) * nq + qt
        a, b = hi // (2 * nq), hi % (2 * nq)
        return ((a - a % 2) * (2 * nq) + (b - b % 2)) * nq + qt
    return (hi - hi % 2) * nq + qt               # (x * 2 + r) * nq + qt


def pool(u, s, n, j, nq):
    """s' = n_mode * (sum of correct / sum of attempts over the modes of the same path)"""
    if len(u) == 0:
        return s
    _, inv = np.unique(path_of(u, j, nq), return_inverse=True)
    S = np.bincount(inv, weights=s); N = np.bincount(inv, weights=n)
    return n * (S / N)[inv]


def tables_merge(Kk, y):
    nq = _NQ["nq"]
    return [(u, pool(u, s, n, j, nq), n) for j, (u, s, n) in enumerate(_orig_tables(Kk, y))]


# ---------------------------------------------------------------- P5_NEUTRAL7
def lookup_neutral(tabs, Kk, prior):
    F = _orig_lookup(tabs, Kk, prior)
    have = Kk >= 0; pr = np.asarray(prior, np.float64)
    for j in range(K14.NK):
        F[:, 2 * j] = np.where(have[:, j], pr, np.nan)
    F[:, 2 * K14.NK] = np.where(have[:, 0], 0.0, np.nan)           # pt1_d = pt1 - prior
    F[:, 2 * K14.NK + 1] = np.where(have[:, 2], 0.0, np.nan)       # pt3_d = pt3 - prior
    return F


# ---------------------------------------------------------------- P5_CONST
CONST = {"base": [], "pairs": []}


def build4_const(*args, **kw):
    X, y, ro, po = _orig_build4(*args, **kw)
    assert X.shape[1] == len(BASE_NAMES), (X.shape, len(BASE_NAMES))
    if CONST["base"]:
        X[:, CONST["base"]] = 0.0
    return X, y, ro, po


def lookup_const(tabs, Kk, prior):
    F = _orig_lookup(tabs, Kk, prior)
    if CONST["pairs"]:
        F[:, CONST["pairs"]] = 0.0
    return F


# ---------------------------------------------------------------- P5_KC_FIRST / P5_KC_UNKNOWN (SH14)
def kc_field(qs, cs):
    """concepts field of one row after the KC switches; positions without a KC stay '-1' (scored positions unchanged)"""
    out = []
    for q, c in zip(qs.split(","), cs.split(",")):
        if c != "-1":
            if KC["unknown"] and q != "-1" and int(q) not in KC["known"]:
                c = KC["U"]
            elif KC["first"]:
                c = c.split("_")[0]
        out.append(c)
    return ",".join(out)


def read_csv_kc(path, *args, **kw):
    df = _orig_read_csv(path, *args, **kw)
    if str(path).endswith("_sequences_quelevel.csv") and {"questions", "concepts"} <= set(df.columns):
        df["concepts"] = [kc_field(str(q), str(c)) for q, c in zip(df["questions"], df["concepts"])]
    return df


def install_kc(env, data_dir, ds):
    KC["first"] = env.get("P5_KC_FIRST", "") not in ("", "0"); KC["unknown"] = env.get("P5_KC_UNKNOWN", "") not in ("", "0")
    note = ""
    if KC["unknown"]:
        if env.get("QM_TRAIN_ONLY", "0") != "1":
            raise SystemExit("kt14p5_var: P5_KC_UNKNOWN needs QM_TRAIN_ONLY=1 (question -> KC table from the training period only)")
        kinds = env.get("KT_KINDS", "test,test_window").split(",")
        known, seen, mx = set(), set(), -1
        for f in ["train_valid"] + kinds:
            fr = _orig_read_csv(Path(data_dir) / ds / f"{f}_sequences_quelevel.csv", usecols=["questions", "concepts"])
            for qs, cs in zip(fr["questions"].astype(str), fr["concepts"].astype(str)):
                for q, c in zip(qs.split(","), cs.split(",")):
                    if c != "-1" and q != "-1":
                        mx = max(mx, max(int(x) for x in c.split("_")))
                        (known if f == "train_valid" else seen).add(int(q))
        KC["known"] = known; KC["U"] = str(mx + 1)
        note = f"; unknown fallback KC {KC['U']} for {len(seen - known)} question ids of {','.join(kinds)} without a KC in train_valid ({len(known)} known)"
    pd.read_csv = read_csv_kc
    return (f"p5 variant KC (SH14): first KC only {KC['first']}, fixed unknown fallback {KC['unknown']}, "
            f"QM_TRAIN_ONLY={env.get('QM_TRAIN_ONLY', '0')}" + note)


def install(env=None, data_dir=None, ds=None):
    """Install the patch(es) of the switch(es) set in env (default os.environ); returns a description line.
    data_dir, ds (default: sys.argv[1], sys.argv[2], as kt12b reads them) are needed by P5_KC_UNKNOWN only."""
    env = os.environ if env is None else env
    on = [s for s in SWITCHES if env.get(s, "") not in ("", "0")]
    kc = [s for s in KC_SWITCHES if env.get(s, "") not in ("", "0")]
    if len(on) > 1 or (on and kc):
        raise SystemExit(f"kt14p5_var: at most one of {SWITCHES}, and none of them with {KC_SWITCHES}; got {on + kc}")
    if kc:
        return install_kc(env, data_dir or sys.argv[1], ds or sys.argv[2])
    if not on:
        return "p5 variant: none (kt12b -> kt14 unchanged)"
    sw = on[0]
    if sw == "P5_MERGE_R":
        K14.keys, K14.tables = keys_nq, tables_merge
        return "p5 variant P5_MERGE_R: tables pooled over the response modes of each path (pt1-pt7 and pt1_d, pt3_d change; pn and missing unchanged)"
    if sw == "P5_NEUTRAL7":
        K14.lookup = lookup_neutral
        return "p5 variant P5_NEUTRAL7: pt1-pt7 set to the shrinkage prior where the key exists, pt1_d = pt3_d = 0 (pn, missing, trans_te unchanged)"
    pats = patterns(env["P5_CONST"])
    CONST["base"] = [i for i, n in enumerate(BASE_NAMES) if matches(n, pats)]
    CONST["pairs"] = [i for i, n in enumerate(K14.PAIRS) if matches(n, pats)]
    if not (CONST["base"] or CONST["pairs"]):
        raise SystemExit(f"kt14p5_var: P5_CONST={env['P5_CONST']} matches no column")
    K9.build4, K14.lookup = build4_const, lookup_const
    names = [BASE_NAMES[i] for i in CONST["base"]] + [K14.PAIRS[i] for i in CONST["pairs"]]
    return f"p5 variant P5_CONST: {len(names)} columns set to 0: {names}"


def run_kt12b():
    runpy.run_path(str(OURS / "kt12b_generic.py"), run_name="__main__")


def main():
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in
           [Path(__file__).resolve()] + [OURS / f for f in ("kt12b_generic.py", "kt14_pairs2.py", "kt9_rich2.py", "kt8_rich.py", "kt7_semantic.py", "kt1_gbdt.py")]}
    print("kt14p5_var.py code sha256[:16]:", sha, flush=True)
    print(install(), flush=True)
    run_kt12b()


if __name__ == "__main__":
    main()
