"""KC similarity for the feature audit only. Import through kt13b_leak_check_kt14.py with kc_q kc_q kc_c."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kt8_rich as K8  # noqa: E402
data_dir, ds = sys.argv[1], sys.argv[2]
rest = sys.argv[3:]
d = Path(data_dir) / ds
frames = [pd.read_csv(d / f) for f in ("train_valid_sequences_quelevel.csv", "test_sequences_quelevel.csv")]
qk = {}
for f in frames:
    for qs, cs in zip(f["questions"].astype(str), f["concepts"].astype(str)):
        for q, c in zip(qs.split(","), cs.split(",")):
            if q != "-1" and c != "-1":
                qk.setdefault(int(q), set(int(x) for x in c.split("_")))
nq = max(qk) + 1
ncon = max(max(v) for v in qk.values()) + 1
Q = np.zeros((nq, ncon), np.float32)
for q, ks in qk.items():
    Q[q, list(ks)] = 1.0
Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
Cn = Q.T / (np.linalg.norm(Q.T, axis=1, keepdims=True) + 1e-9)
print(f"{ds}: {len(qk)} questions with KCs, {ncon} concepts; similarity from shared KCs", flush=True)


def sim_from(path, n):
    if path == "kc_q":
        E = np.zeros((n, ncon), np.float32); E[: min(n, nq)] = Qn[: min(n, nq)]
        return E, (E @ E.T).astype(np.float32)
    if path == "kc_c":
        E = np.zeros((n, nq), np.float32); E[: min(n, ncon)] = Cn[: min(n, ncon)]
        return E, (E @ E.T).astype(np.float32)
    raise ValueError(path)


K8.sim_from = sim_from
_orig_parse_ts = K8.parse_ts


def parse_ts(df):
    if "timestamps" not in df.columns:
        return [np.full(len(str(s).split(",")), -1.0) for s in df["responses"]]
    return _orig_parse_ts(df)


K8.parse_ts = parse_ts
