"""Post hoc synthetic gate. Run check_v2.py once before fitting and scoring.

The feature check constructs toy arrays in private scratch space and replaces
the training function with an inspection hook. The later provenance step hashes
six distributed opponent adapters, three scoring sources, three external pyKT
modules and four historical documents. The latter seven must be available
under K with authorization. This is a research prerequisite, outside the
data-free command list. The synthetic inputs are unrelated to any benchmark.
See scope.py for the private directory layout and execution order.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scope import HERE, KIT, CODE, TV, TE, sha, info, write, check_code, json
from row_source import derive
import numpy as np
import pandas as pd

cfg = info()
work = HERE / "check" / cfg["job"]
check_code()
derive(work, "synthetic")
sys.path.insert(0, str(work / "p5"))
import kt14p5_var as V
assert Path(V.K14.__file__).resolve().parent == work / "ours"
root = work / "input"
data = root / "toy"
data.mkdir(parents=True)
sys.argv = ["kt14p5_var.py", str(root), "toy"]
V.install({"P5_KC_FIRST": "1", "QM_TRAIN_ONLY": "0", "P5_KC_UNKNOWN": "0"})
assert V.kc_field("7,999,-1", "4_2,35_6,-1") == "4,35,-1"
assert len(V.BASE_NAMES + V.K14.PAIRS) == 113
assert not V.KC["unknown"]
import os
os.environ.update(KT_KINDS="test", QM_TRAIN_ONLY="0", NO_IDORDER="1", TS_SHIFT="3")
raw = []
old_main = V.K14.main


def inspect():
    sm = V.K8.sim_from("kc_q", 15)
    raw.append((sm[0].copy(), sm[1].copy(), V.K7.GQ.copy(), V.K8.sim_from("kc_c", 10)[1].copy()))


def fixture(extra):
    q0, nc = 2, 9
    train_q = list(range(q0, q0 + nc))
    repeated = [q0] * 4
    repeated[1] = q0 + nc + 2
    concepts = list(range(2)) + [nc, 1]
    for fn, q, c in [(TV, train_q, list(range(nc))),
                     (TE, repeated + [-1], concepts + [-1])]:
        row = dict(fold=0, questions=",".join(map(str, q)),
                   concepts=",".join(f"{z}_{extra}" if z >= 0 else "-1" for z in c),
                   selectmasks=",".join("1" if z >= 0 else "-1" for z in q),
                   responses=",".join(str(i % 2) if z >= 0 else "-1" for i,z in enumerate(q)))
        pd.DataFrame([row]).to_csv(data / fn, index=False)
    V.K14.main = inspect
    sys.argv = ["kt14p5_var.py", str(root), "toy"]
    V.run_kt12b()
    return V.K.parse(pd.read_csv(data / TE), "question")[0]


a, b = fixture(234), fixture(987)
V.K14.main = old_main
assert all(np.array_equal(x,y) for x,y in zip(a,b))
assert all(np.array_equal(x,y) for x,y in zip(raw[0],raw[1]))
E, S, g, CS = raw[0]
c, q, kc, n, r, mask, fold = a
assert c.tolist() == [0,1,9,1,-1] and q.tolist() == [2,13,2,2,-1]
assert n.tolist() == [1,1,1,1,0] and (kc[:, 1:] == -1).all()
assert np.array_equal(E[g], np.eye(10, dtype=np.float32))
# 同一首 KC 回连两题时，单位向量的两个分量均为 float32(1/sqrt(2))。
# 显式重建该对角值，同时要求所有非对角值严格为零。
ref = np.eye(10, dtype=np.float32)
ref[1,1] = np.float32(2) * np.square(np.float32(1) / np.sqrt(np.float32(2)))
print("CS diagonal", CS.diagonal().tolist(), "reference", ref.diagonal().tolist(), flush=True)
assert np.array_equal(CS, ref)
assert S[g[c[0]],g[c[2]]] == 0 and S[g[c[1]],g[c[3]]] == 1
P = np.repeat(np.arange(len(E))[:, None], 8, axis=1).astype(np.float32)
z = V.K7.sem_build([a], S, np.full(15, 0.5), P)
assert z[:, 0].tolist() == [0.,0.,1.]
assert np.array_equal(z[:, 12], g[c[1:4]]) and z[-1, 1] == r[1]
out = np.full((3,16), np.nan, np.float32)
ts = np.arange(len(c),dtype=float)
assert V.K8._extra_row(c,q,r,mask,ts,S,S,out,0,g) == 3
assert out[:,13].tolist() == [0.,0.,1.]
zz = np.full((3,10), np.nan, np.float32)
assert V.K9._extra2_row(c,q,r,mask,ts,S,CS,np.full(15,0.5),np.full(10,0.5),zz,0,g) == 3
assert zz[2,2] > zz[1,2]
keys, y, target = V.K14.keys([a], S, 15)
assert target.tolist() == [13,2,2] and y.tolist() == [1,0,1]
assert keys[2,2] == (13 * 2 + 1) * 15 + 2
assert keys[2,0] == (2 * 2 + 0) * 15 + 2
assert keys[2,4] == (9 * 2 + 0) * 15 + 2
# 对手代码仅静态溯源，未加载任何对手模型。
sources = ["ours/kt17_plugin.py","ours/kt17_more.py","ours/kt17_cokt.py","ours/kt17_backoff.py",
           "ours/kt25_bestlrplus.py","p5/kt17_iekt.py","pykt-toolkit/pykt/models/que_base_model.py",
           "pykt-toolkit/pykt/models/qdkt.py","pykt-toolkit/pykt/models/iekt.py",
           "p5/p5_compare.py","ours/kt26_significance.py","p5/p5_ext.py",
           "p5/prereg/prereg_paper5_features_20261211.md","p5/prereg/prereg_paper5_append4_20261212.md",
           "p5/prereg/prereg_paper5_append5_20261212.md","p5/prereg/prereg_paper5_append5c_20261213.md"]
external = [s for s in sources if s.startswith(("pykt-toolkit/", "p5/prereg/"))]
out = dict(**cfg, sha256={s:sha((KIT if s in external else CODE) / s) for s in sources},
           external=external, patch_sha256=sha(work/"changes.diff"),
           diagonal=CS.diagonal().tolist(), reference=ref.diagonal().tolist(),
           fixture_sha256=sha(__file__), code=check_code(), status="PASS", checks=[
           "屏蔽非首知识点", "未见题保留行首知识点", "同题异知识点", "静态表未覆盖的单元素集合",
           "占位位置保持不变", "余弦与主成分按位置索引", "两组历史相似度", "转移键与题号", "目标和标签"])
write(work / "verified.json", out)
