"""Capture harness for test_kt14p5_var.py (synthetic data only). Installs the wrapper's switch from the environment
exactly as p5/kt14p5_var.py main() does, records every matrix handed to xgboost.DMatrix (per fold: valid, train, test)
and every call of kt14_pairs2.tables (inputs, outputs) and lookup (inputs, outputs), runs kt12b as the wrapper does, and
saves everything to an .npz file. Called only by test_kt14p5_var.py in its temporary directory."""
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; P5 = HERE.parent
sys.path.insert(0, str(P5))
if len(sys.argv) != 8 or not os.environ.get("KT_CHECK_ROOT") or os.environ.get("XGB_DEVICE") != "cpu":
    raise SystemExit("Use test_kt14p5_var.py without arguments")
root = Path(os.environ["KT_CHECK_ROOT"]).resolve()
cap_path, data, out = (Path(sys.argv[i]).resolve() for i in (1, 2, 5))
if not (root.name.startswith("kt-check-") and cap_path.parent == data.parent == out.parent == root
        and cap_path.suffix == ".npz" and not cap_path.exists() and sys.argv[3:5] == ["syn_gt70", "--out"]
        and sys.argv[6] == "--tag" and Path(sys.argv[7]).name == sys.argv[7]
        and data.name in ("data", "data_first", "data_unk", "data_both")):
    raise SystemExit("Expected temporary synthetic inputs from the parent test")
sys.argv = [str(P5 / "kt14p5_var.py")] + sys.argv[2:]
import kt14p5_var as V  # noqa: E402
import xgboost as xgb  # noqa: E402

K14 = V.K14
print(V.install(), flush=True)
CAP = {"dm": [], "lookup": [], "tables": []}
_DM = xgb.DMatrix


class RecDM(_DM):
    def __init__(self, data, label=None, **kw):
        CAP["dm"].append(np.array(data, copy=True))
        super().__init__(data, label=label, **kw)


xgb.DMatrix = RecDM
_lk, _tb = K14.lookup, K14.tables


def lookup_rec(tabs, Kk, prior):
    F = _lk(tabs, Kk, prior)
    CAP["lookup"].append((np.array(Kk), np.asarray(prior, np.float64).copy(), F.copy()))
    return F


def tables_rec(Kk, y):
    T = _tb(Kk, y)
    CAP["tables"].append((np.array(Kk), np.array(y), [(u.copy(), np.asarray(s).copy(), np.asarray(n).copy()) for u, s, n in T]))
    return T


K14.lookup, K14.tables = lookup_rec, tables_rec
V.run_kt12b()
out = {f"dm{i}": X for i, X in enumerate(CAP["dm"])}
for i, (Kk, pr, F) in enumerate(CAP["lookup"]):
    out.update({f"lk{i}_K": Kk, f"lk{i}_prior": pr, f"lk{i}_F": F})
for i, (Kk, y, T) in enumerate(CAP["tables"]):
    out.update({f"tb{i}_K": Kk, f"tb{i}_y": y})
    for j, (u, s, n) in enumerate(T):
        out.update({f"tb{i}_{j}_u": u, f"tb{i}_{j}_s": s, f"tb{i}_{j}_n": n})
np.savez(cap_path, **out)
print(f"captured {len(CAP['dm'])} matrices, {len(CAP['lookup'])} lookups, {len(CAP['tables'])} tables -> {cap_path}", flush=True)
