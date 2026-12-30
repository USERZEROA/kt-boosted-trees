"""Offline mathematical subset of test_s9_extra. Run python -I -B p5/s9/test_s9_extra.py.
Checks 3 to 6 exercise IUT, reverse Holm, undefined draws and simultaneous bands.
No rows, identifiers, private inputs, scores or eligibility files are read or constructed.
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

import importlib.util
import numpy as np
HERE = Path(__file__).resolve().parent
KIT = HERE.parent.parent
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


X = load("s9_extra", HERE / "s9_extra.py")
OPP = ["akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt", "dtransformer", "qdktb", "cokt", "bestlrplus", "iekt"]
# 3 0.04 / 0.06
class Stub:
    def __init__(self, preg, pfix):
        self.preg, self.pfix = preg, pfix

    def has(self, m):
        return True

    def contrast(self, a, b, B):
        mk = lambda p: {"p_drop": p, "p_unfavourable": p, "estimable": True}   # noqa: E731
        return {"D": 1.0, "fixed": mk(self.pfix), "registered": mk(self.preg)}


r3 = X.iut_items(Stub(0.04, 0.06), "probe", OPP, 2000)
r3b = X.iut_items(Stub(0.04, 0.04), "probe", OPP, 2000)
check("3 registered p 0.04 and fixed p 0.06 -> not confirmed; both 0.04 -> holds", not r3["holds"] and r3b["holds"])

# 4 reverse Holm by hand; SH81
PC = load("p5_compare", KIT / "p5" / "p5_compare.py")
h = X.holm({"a": 0.01, "b": 0.02, "c": 0.04, "d": None}, PC)
ok4a = abs(h["a"] - 0.04) < 1e-12 and abs(h["b"] - 0.06) < 1e-12 and abs(h["c"] - 0.08) < 1e-12 and h["d"] == 1.0
d = np.concatenate([np.full(1280, -1.0), np.full(720, np.nan)])
x = X.pv(d, 2000, -1)
pdrop = {c: (x["p_drop"] if c == "akt" else 1.0) for c in OPP}
punf = {c: (x["p_unfavourable"] if c == "akt" else 1.0) for c in OPP}
hd, hu = X.holm(pdrop, PC), X.holm(punf, PC)
check("4 reverse Holm by hand (m = 4, one not estimable at p = 1); SH81: p 1/1281 and 721/2001, only the drop version "
      "passes Holm over 11", ok4a and abs(x["p_drop"] - 1 / 1281) < 1e-15 and abs(x["p_unfavourable"] - 721 / 2001) < 1e-15
      and hd["akt"] <= 0.05 and hu["akt"] > 0.05, f"holm {h}; drop {hd['akt']:.4f}, unfavourable {hu['akt']:.4f}")

# 5 V = 0
x5 = X.pv(np.full(2000, np.nan), 2000)
check("5 all draws undefined: not estimable, p_drop None, counted p = 1, unfavourable p = 1",
      not x5["estimable"] and x5["p_drop"] is None and X.p_of(x5, "drop") == 1.0 and x5["p_unfavourable"] == 1.0)

# 6 band
rng = np.random.default_rng(3)
dr = {c: rng.normal(1 + i * 0.1, 1, 2000) for i, c in enumerate(OPP)}
dr["akt"] = rng.normal(-0.5, 0.2, 2000)              # smallest lower end
dr["sakt"] = rng.normal(5, 0.01, 2000) - 4.5         # smallest upper end comes from a different opponent? (tight, low)
b1 = X.band(dr, 2000)
perm = dict(reversed(list(dr.items())))
b2 = X.band(perm, 2000)
s = np.sort(dr["dkt"])
lo_from = min(b1["per_opponent"], key=lambda c: b1["per_opponent"][c][0])
hi_from = min(b1["per_opponent"], key=lambda c: b1["per_opponent"][c][1])
dn = dict(dr); dn["qdkt"] = dr["qdkt"].copy(); dn["qdkt"][:5] = np.nan
b3 = X.band(dn, 2000)
sq = np.sort(np.where(np.isnan(dn["qdkt"]), -100, dn["qdkt"]))
check("6 band: 4th and 1,997th order statistics; ends from different opponents; order of opponents irrelevant; "
      "undefined draws at -100 / +100", b1["order_statistics"] == [4, 1997] and b1["per_opponent"]["dkt"] == [s[3], s[1996]]
      and lo_from != hi_from and b1["lead_over_strongest"] == b2["lead_over_strongest"]
      and b3["per_opponent"]["qdkt"][0] == sq[3] == -100.0,
      f"lower from {lo_from}, upper from {hi_from}; lead {b1['lead_over_strongest']}")

sys.exit(0 if len(RESULTS) == 4 and all(ok for _, ok in RESULTS) else 1)
