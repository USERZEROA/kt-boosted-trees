"""Post hoc aggregation. Run aggregate.py once after all eight scores.

Require one score.json per dataset and recheck its bound.json and source
digests. Keep separate Holm families for each panel, contrast and stratum.
Use reports/<job>/firstkc_results.json and firstkc_inputs.json together.
absolute.tsv, paired.tsv, tests.tsv and alignment.tsv index this private
report. The two tree contrasts have opposite reference roles as defined in
protocol.PAIRS. No result here changes a historical decision.
See scope.py for the private directory layout and execution order.
"""
import csv
import os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scope import HERE, SRC, DS, SHORT, json, write, info, sha
from protocol import X, P, B, FIRST, PANELS, PAIRS, ALL, STUDY, VERS, np

STRATA = ("overall", "seen", "unseen")


def read(p):
    return json.loads(p.read_text())


def one(folder, name):
    files = list(folder.glob(f"*/{name}"))
    if len(files) != 1:
        raise RuntimeError(f"{folder.name}: {len(files)} 份 {name}，不挑选完成记录")
    return files[0]


def decisions(scores, s):
    ans = {}
    for label in [*PANELS, *PAIRS]:
        kind = "panels" if label in PANELS else "contrasts"
        row = {ds:scores[ds]["results"][s][kind][label] for ds in DS}
        items = {ds:r["item"] for ds,r in row.items()}
        fam = X.family(items, exploratory=True, label=f"post hoc {s} {label}")
        # 新分析没有预先登记，去掉原函数中对登记面板的固定句式。
        fam.pop("wording")
        if s != "overall":
            fam["interpretation"] = "分层探索性报告。估计条件未满足时仅列点值，不作推断。"
        for typ in ("fixed","two"):
            paths = [fam["versions"][typ + "_" + tr] for tr in ("drop","unfav")]
            fam[typ + "_both"] = [ds for ds in DS if all(ds in p["pass"] for p in paths)]
            fam[typ + "_max_adjusted"] = {ds:max(p["p_holm"][ds] for p in paths) for ds in DS}
            assert all((ds in fam[typ + "_both"]) == (items[ds]["D_ok"] and items[ds]["complete"]
                       and fam[typ + "_max_adjusted"][ds] <= P.ALPHA) for ds in DS)
        assert fam["fixed_both"] == fam["robust_fixed"]
        if kind == "panels":
            fam["median_lead"] = float(np.median([r["lead"] if r["item"]["complete"] else 0 for r in row.values()]))
        ans[label] = fam
    return ans


def export_table(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as out:
        w = csv.writer(out, delimiter="\t", lineterminator="\n")
        w.writerow(columns)
        w.writerows(rows)


def tables(out, res, source):
    rows, comps, tests, checks = [], [], [], []
    for ds in DS:
        score = res["datasets"][ds]
        f = score["facts"]
        checks.append([ds, f["n"], f["learners"], f["n_multi"], f["n_static_disagreement"],
                       f["n_outside_train_valid"], *f["n_unseen"], score["n_verified"], source])
        for stratum in STRATA:
            v = score["results"][stratum]
            ok = v["estimable"]
            for model, values in v["folds"].items():
                rows.append([ds,stratum,int(ok),model,*values,
                             None if any(x is None for x in values) else float(np.mean(values)),source])
            cc = {**v["panels"]["all"]["opponents"],
                  **{n:c["pair"] for n,c in v["contrasts"].items()}}
            for model,x in cc.items():
                row = [ds,stratum,int(ok),model,x["D"]]
                for typ in ("fixed","two"):
                    if ok:
                        row += [*x[typ]["ci"],x[typ]["pos"]["undefined"],
                                x["p"][typ+"_drop"],x["p"][typ+"_unfav"]]
                    else:
                        row += [None]*5
                comps.append(row + [source])
            for panel,fam in res["families"][stratum].items():
                for ver in VERS:
                    z = fam["versions"][ver]
                    tests.append([ds,stratum,int(ok),panel,ver,z["p"][ds],z["p_holm"][ds],
                                  int(ds in z["pass"]),int(ds in z["mc_flip_possible"]),source])
    export_table(out/"absolute.tsv", ["基准","分层","满足估计条件","模型","折0","折1","折2","折3","折4","等权均值","来源SHA256"],rows)
    export_table(out/"paired.tsv", ["基准","分层","满足估计条件","对手或配对差名称","差值"] +
                 [v+x for v in ["固定","两层"] for x in ["下界","上界","未定义数","丢弃p","不利p"]]+["来源SHA256"],comps)
    export_table(out/"tests.tsv",["基准","分层","满足估计条件","家族","版本","原始p","Holm后p","过线","尾部精度可翻转","来源SHA256"],tests)
    export_table(out/"alignment.tsv",["基准","计分事件","计分学习者","多知识点事件","首项与静态查表不符","训练期全表未见"]+
                 [f"折{k}训练未见" for k in range(5)]+["核对文件数","来源SHA256"],checks)


def main():
    out = HERE / "reports" / os.environ["SLURM_JOB_ID"]
    scores, bound, index = {}, {}, {}
    for ds in DS:
        fp = one(HERE/"scores"/ds, "score.json")
        bp = fp.parent / "bound.json"
        r, m = read(fp), read(bp)
        assert r["bound_sha256"] == sha(bp) and r["ds"] == ds == m["ds"]
        assert set(m["src"]) == {"score.py","inputs.py","scope.py","protocol.py","audit.json","inputs.json","fit.py","row_source.py"}
        assert m["src"] == {f:sha((SRC if f.endswith(".py") else HERE)/f) for f in m["src"]}
        assert r["B"] == B and r["n_verified"] == len(m["entries"]) == 70
        assert len(m["fits"]) == 5 and m["tests"] == sha(one(HERE/"check", "verified.json"))
        assert r["facts"]["n"] > 0 and set(r["results"]) == set(STRATA)
        for s,v in r["results"].items():
            assert set(v["folds"]) == set(ALL) and all(len(x)==5 for x in v["folds"].values())
            if v["estimable"]:
                assert all(np.isfinite(x).all() for x in v["folds"].values())
                for name,panel in PANELS.items():
                    panel_res = v["panels"][name]
                    assert panel_res["item"]["complete"]
                    leads = [float(np.mean(v["folds"][FIRST])-np.mean(v["folds"][m])) for m in panel]
                    assert abs(min(leads)-panel_res["lead"]) < 1e-9
                for name,(lft,rgt) in PAIRS.items():
                    a = float(np.mean(v["folds"][lft])-np.mean(v["folds"][rgt]))
                    assert abs(a-v["contrasts"][name]["pair"]["D"]) < 1e-9
        scores[ds], bound[ds] = r, m
        index[ds] = {"score":fp.relative_to(HERE).as_posix(),"sha256":sha(fp),"bound_sha256":sha(bp)}
    write(out/"firstkc_inputs.json",dict(label=STUDY, data=bound, scores=index))
    res = dict(**info(), label=STUDY, B=B, alpha=P.ALPHA, confidence=95, panels=PANELS,
               contrasts=PAIRS, names=dict(zip(DS,SHORT)), inputs_sha256=sha(out/"firstkc_inputs.json"),
               score_sources=index, aggregate_sha256=sha(__file__), datasets=scores,
               families={s:decisions(scores,s) for s in STRATA})
    write(out/"firstkc_results.json", X.clean(res))
    tables(out,res,sha(out/"firstkc_results.json"))


if __name__ == "__main__":
    main()
