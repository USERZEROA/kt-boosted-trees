"""Independent checks for the post hoc first-component table.

Run validate.py A T with aggregate and table job IDs after compile.sh.
Reconstruct exposure and post-cutoff events from authorized CSVs. Compare the
new fold AUCs to scikit-learn, independently adjust the recorded bootstrap
tails with Holm, verify table macros and the four linked TSVs, then check both
TeX modes. This stage requires private inputs and the full CPU workflow.
See scope.py for the private directory layout and execution order.
"""
import csv
import hashlib
import os
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scope import KIT, HERE, SRC, DS, SHORT, TV, TE, preflight, info, sha, write, json
import numpy as np
from sklearn.metrics import roc_auc_score


def load(path):
    return json.loads(path.read_text())


def events(ds, cutoff):
    test = KIT / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds) / TE
    train = KIT / "ours_data" / (ds + "_gt70") / TV
    # 从原评分文件的选择掩码与时钟独立重建，不使用评分逻辑的事件缓存。
    keys, labels, items = [], [], []
    with test.open(newline="") as f:
        for i,row in enumerate(csv.DictReader(f)):
            clock = "asof_time" if "asof_time" in row else "timestamps"
            cols = [row[name].split(",") for name in ("questions","concepts","responses","selectmasks",clock)]
            for j,(q,c,y,m,t) in enumerate(zip(*cols,strict=True)):
                if j>0 and m=="1" and q!="-1" and c!="-1" and y in ("0","1") and float(t)>=cutoff:
                    keys.append(i*1000+j)
                    labels.append(int(y))
                    items.append(int(q))
    key, y, q = [np.asarray(x,dtype=np.int64) for x in (keys,labels,items)]
    groups = [set() for _ in range(5)]
    with train.open(newline="") as f:
        for row in csv.DictReader(f):
            groups[int(row["fold"])].update(int(z) for z in row["questions"].split(",") if z != "-1")
    return key,y,q,groups


def numeric(j, bound):
    n = 0
    err = 0.0
    for ds in DS:
        meta = preflight(ds)
        r = j["datasets"][ds]
        x = bound["data"][ds]
        assert x["data"] == meta and r["ds"] == ds and len(x["entries"]) == 70
        key,y,q,groups = events(ds,float(meta["T"]))
        assert len(key) == r["facts"]["n"]
        assert hashlib.sha256(key.astype("<i8").tobytes()).hexdigest() == r["facts"]["keys_sha256"]
        assert hashlib.sha256(y.astype("<i8").tobytes()).hexdigest() == r["facts"]["labels_sha256"]
        for k in range(5):
            e, = [a for a in x["entries"] if a["id"]=="posthoc_firstkc" and a["fold"]==k]
            p = KIT / e["path"]
            assert HERE / "fits" / ds / f"fold{k}" in p.resolve().parents
            assert sha(p)==e["sha256"]
            a = np.load(p,allow_pickle=False)
            assert a.shape[0]==4 and np.array_equal(a[:2],a[:2].astype(np.int64))
            ix = (a[0]*1000+a[1]).astype(np.int64)
            order = np.argsort(ix)
            assert np.all(np.diff(ix[order])>0)
            at = order[np.searchsorted(ix[order],key)]
            assert np.array_equal(ix[at],key) and np.array_equal(a[3,at],y)
            seen = np.isin(q,np.asarray(list(set.union(*(g for i,g in enumerate(groups) if i!=k)))))
            assert int((~seen).sum()) == r["facts"]["n_unseen"][k]
            for name,mask in (("overall",np.ones(len(q), bool)),("seen",seen),("unseen",~seen)):
                ref = r["results"][name]["folds"]["posthoc_firstkc"][k]
                if len(np.unique(y[mask])) != 2:
                    assert ref is None
                    continue
                alt = 100 * roc_auc_score(y[mask],a[2,at][mask])
                delta = abs(alt-ref)
                assert delta < 1e-9,(ds,k,name)
                err = max(err, float(delta))
                n += 1
    return n,err


def holm(j):
    n = 0
    for s,section in j["families"].items():
        for name,fam in section.items():
            kind = "panels" if name in j["panels"] else "contrasts"
            for v,stored in fam["versions"].items():
                vals = {}
                for ds in DS:
                    target = j["datasets"][ds]["results"][s]
                    c = target[kind][name]
                    if not target["estimable"]:
                        vals[ds] = 1.
                        continue
                    comps = list(c["opponents"].values()) if kind=="panels" else [c["pair"]]
                    typ,rule = v.split("_")
                    values = []
                    for component in comps:
                        r = component[typ]
                        tails = []
                        for direction in ("pos","neg"):
                            q = r[direction]
                            assert q["V"] + q["undefined"] == j["B"]
                            extra = q["undefined"] if rule=="unfav" else 0
                            tails.append((1+q["tail"]+extra)/(1+q["V"]+extra))
                        raw = tails[0] if kind=="panels" else min(1.,2*min(tails))
                        assert raw == component["p"][v]
                        values.append(raw)
                    vals[ds] = max(values)
                order = sorted(DS,key=vals.get)
                p = np.maximum.accumulate([vals[d]*(len(DS)-i) for i,d in enumerate(order)]).clip(max=1.)
                for d,adj in zip(order,p):
                    assert abs(adj-stored["p_holm"][d]) < 1e-13
                    assert (d in stored["pass"]) == (adj<=j["alpha"] and
                          (kind=="contrasts" or j["datasets"][d]["results"][s][kind][name]["lead"]>0))
                    n += 1
    return n


def main(a,b):
    assert a.isdigit() and b.isdigit()
    root, tab = HERE / "reports" / a, HERE / "tables" / b
    p = root/"firstkc_results.json"
    j, bound = load(p), load(root/"firstkc_inputs.json")
    assert j["inputs_sha256"] == sha(root/"firstkc_inputs.json")
    assert len({e["path"] for ds in DS for e in bound["data"][ds]["entries"]}) == 560
    n,err = numeric(j,bound)
    nh = holm(j)
    src = load(tab/"table_sources.json")
    assert src["results"] == sha(p) and src["tex"] == sha(tab/"firstkc_table.tex")
    tex = (tab/"firstkc_table.tex").read_text()
    assert sha(p) in tex and "post hoc" in tex and "??" not in tex
    macros = dict(re.findall(r"\\newcommand\{\\FirstKC([A-Za-z]+)\}\{(.*)\}\n",tex))
    for label,code in (("all","All"),("lr","LR"),("deep","Deep"),("direct","Direct")):
        for typ,suf in (("fixed","Fixed"),("two","Two")):
            f = j["families"]["overall"][label]
            both = set(f["versions"][typ+"_drop"]["pass"]) & set(f["versions"][typ+"_unfav"]["pass"])
            assert len(both)==int(macros[code+suf]) and both==set(f[typ+"_both"])
    for i,ds in enumerate(DS):
        prefix = "Row"+chr(65+i)
        assert macros[prefix+"Name"] == SHORT[i]
        a1 = np.mean(j["datasets"][ds]["results"]["overall"]["folds"]["posthoc_firstkc"])
        assert macros[prefix+"Auc"] == "\\ensuremath{"+f"{a1:.2f}"+"}"
    assert (tab/"build.ok").is_file()
    assert (tab/"firstkc_table.txt").read_bytes()==(tab/"embedded.txt").read_bytes()
    lines = {}
    for name,expected in [("alignment",8),("absolute",336),("paired",312),("tests",576)]:
        with (root/(name+".tsv")).open(newline="") as f:
            reader = csv.reader(f,delimiter="\t")
            head = next(reader)
            values = list(reader)
            assert all(len(z)==len(head) and z[-1]==src["results"] for z in values)
            assert len(values)==expected
            lines[name] = len(values)
    # 不执行重放，只对运行入口做语法核对。
    import subprocess
    for script in [SRC / "compile.sh"]:
        subprocess.run(["bash","-n",str(script)],check=True)
    for f in SRC.glob("*.py"):
        compile(f.read_bytes(),str(f),"exec")
    write(HERE/"validation"/os.environ["SLURM_JOB_ID"]/"validation.json",
          dict(**info(),status="PASS",method="sklearn.metrics.roc_auc_score 与独立 Holm 核对",
               n_fold_values=n,max_abs_error=err,holm_values=nh,tsv_rows=lines,
               report=sha(p),table=sha(tab/"firstkc_table.tex"),pdf=sha(tab/"firstkc_table.pdf"),
               checker=sha(__file__),table_macro_count=len(macros)))


if __name__ == "__main__":
    main(*sys.argv[1:])
