"""Post hoc paired scoring, one array task per development benchmark.

Start only after check_v2.py, inputs.py and all five new fits per benchmark.
Use DS order, zero-based. Recheck a unique completion per fold, event keys,
labels, unseen-item masks and input hashes. Require the same post-cutoff events
for every model. Preserve both undefined-draw rules for fixed fits and
two-level resampling. Small strata retain their family slot as descriptive.
Private outputs are scores/<ds>/<job>/{bound,score}.json.
See scope.py for the private directory layout and execution order.
"""
import csv
import hashlib
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scope import DS, KIT, HERE, SRC, TV, TE, write, json, sha, preflight, info
from protocol import X, P, ALL, OLD, FIRST, B, PANELS, PAIRS, STUDY, FROZEN, PUBLIC_FROZEN, np
from inputs import expected


def read(p):
    return json.loads(p.read_text())


def bind(ds, meta):
    manifest = read(HERE / "inputs.json")
    assert manifest["audit"] == sha(HERE / "audit.json")
    assert manifest["code"] == FROZEN and manifest["protocol"] == sha(SRC / "protocol.py")
    assert manifest["public_code"] == PUBLIC_FROZEN
    assert manifest["original_sha256"] == sha(KIT / "p5/manifests/p5x_manifest_kc.json")
    entries = [e for e in manifest["entries"] if e["ds"] == ds]
    assert len(entries) == len(OLD) * 5 and not manifest["missing"]
    for e in entries:
        assert e["id"] in OLD and e["path"] == expected(e["id"], ds, e["fold"])
    fits = []
    for k in range(5):
        candidates = list((HERE / "fits" / ds / f"fold{k}").glob("*/done.json"))
        if len(candidates) != 1:
            raise RuntimeError(f"{ds} fold {k}: 完成凭证数量 {len(candidates)}，禁止选择性取用")
        d = candidates[0].parent
        done = read(d / "done.json")
        launch = read(d / "launch.json")
        for v in (done, launch):
            assert (v["ds"],v["fold"],v["job"]) == (ds,k,d.name)
        assert launch["audit_sha256"] == manifest["audit"]
        assert launch["env"] == dict(TS_SHIFT="3", NO_IDORDER="1", NO_TS="0", KT_KINDS="test",
                                     FOLDS=str(k), XGB_DEVICE="cpu", P5_KC_FIRST="1",
                                     P5_KC_UNKNOWN="0", QM_TRAIN_ONLY="0")
        assert len(done["columns"]) == 113
        for name, digest in done["sha256"].items():
            assert Path(name).name == name and sha(d / name) == digest
        proof = None
        if meta["first_conflicts"]:
            derived = HERE / "derived" / d.name
            proof = read(derived / "derived.json")
            assert proof["source"] == sha(SRC / "row_source.py")
            assert proof["template"] == sha(SRC / "fit.py")
            assert launch["fit_sha256"] == proof["output"]["run.py"]
            for name, digest in proof["output"].items():
                assert derived in (derived / name).resolve().parents and sha(derived / name) == digest
        else:
            assert launch["fit_sha256"] == sha(SRC / "fit.py")
        test = d / f"{ds}_gt70_question_{FIRST}_test_fold{k}.npy"
        entries.append(dict(id=FIRST, ds=ds, fold=k, q="70", kind="pred", size=test.stat().st_size,
                            path=test.relative_to(KIT).as_posix(), sha256=done["sha256"][test.name],
                            mtime=done["batch_date"]))
        fits.append(dict(launch=launch, done=done, derived=proof, receipt_sha256=sha(d / "done.json")))
    assert {(e["id"],e["fold"]) for e in entries} == {(m,k) for m in ALL for k in range(5)}
    return entries, fits


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def strata(xb, ds):
    # 按折外训练样本（含位置零）定义见过题。另标记整份 train_valid 未出现的题。
    src = KIT / "ours_data" / (ds + "_gt70")
    train = [set() for _ in range(5)]
    static = {}
    with (src / TV).open(newline="") as fp:
        for row in csv.DictReader(fp):
            k = int(row["fold"])
            for q,c in zip(row["questions"].split(","), row["concepts"].split(","), strict=True):
                if q != "-1":
                    train[k].add(int(q))
                    static.setdefault(q, c.partition("_")[0])
    tv = set.union(*train)
    keys, y, qids, conflicts, multi, missing = [], [], [], 0, 0, 0
    original = KIT / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds) / TE
    with (src / TE).open(newline="") as fg, original.open(newline="") as fo:
        for i,(g,o) in enumerate(zip(csv.DictReader(fg),csv.DictReader(fo),strict=True)):
            for name in ("uid", "questions", "concepts", "responses", "selectmasks"):
                assert g[name] == o[name], (ds,i,name)
            fields = [g[n].split(",") for n in ("questions","concepts","responses","selectmasks")]
            for j,(q,c,r,m,t) in enumerate(zip(*fields,xb.Tt[i],strict=True)):
                if q == "-1" or c == "-1":
                    continue
                first = c.partition("_")[0]
                old = static.setdefault(q, first)
                if j >= 1 and m == "1" and int(r) >= 0 and t >= xb.T:
                    keys.append(i * 1000 + j)
                    y.append(int(r))
                    qids.append(int(q))
                    conflicts += first != old
                    multi += "_" in c
                    missing += int(q) not in tv
    keys, y, qids = (np.asarray(v, dtype="<i8") for v in (keys,y,qids))
    assert len(keys) > 0 and np.all(np.diff(keys) > 0)
    unseen = {}
    for k in range(5):
        assert np.array_equal(keys,xb.ref[k][0]) and np.array_equal(y,xb.ref[k][1])
        known = set.union(*(train[j] for j in range(5) if j != k))
        unseen[k] = np.fromiter((int(q) not in known for q in qids), bool, len(qids))
    seen = {k:~m for k,m in unseen.items()}
    masks = {"overall":None, "seen":X.Subset("seen",seen), "unseen":X.Subset("unseen",unseen)}
    facts = dict(n=len(keys), learners=len(np.unique(xb.lif[0])), n_static_disagreement=conflicts,
                 n_multi=multi, n_outside_train_valid=missing, n_unseen=[int(v.sum()) for v in unseen.values()],
                 keys_sha256=digest(keys), labels_sha256=digest(y), learner_weights_sha256=digest(xb.W),
                 fold_draws_sha256=digest(xb.F), unseen_mask_sha256=[digest(v) for v in unseen.values()])
    return masks, facts


def evaluate(xb, name, sub):
    ok, support = (True, None) if sub is None else X.estimable(xb, sub)
    rec = dict(estimable=ok, support=support, panels={}, contrasts={}, folds={})
    for m in ALL:
        a = xb.model(m, sub)
        assert a["complete"]
        rec["folds"][m] = [a["folds"][k][0]["pt"] for k in range(5)]
        if ok:
            assert np.isfinite(rec["folds"][m]).all()
    for label, panel in PANELS.items():
        res = X.iut_x(xb, FIRST, {m:m for m in panel}, label=label, subset=sub)
        assert res["a_complete"]
        if not ok:
            # 小分层只描述。删除区间及检验统计量，家族保留原位置。
            res = dict(a_auc=res["a_auc"], strongest=res["strongest"], lead=res["lead"],
                       opponents={m:dict(D=x["D"],auc=x["auc"]) for m,x in res["opponents"].items()},
                       item=X.item_max([],label))
        rec["panels"][label] = res
    for label, (left,right) in PAIRS.items():
        c = X.compare(xb, left, right, "two", name=label, subset=sub)
        rec["contrasts"][label] = dict(pair=c if ok else {"D":c["D"]},
                                         item=X.item_max([c] if ok else [],label))
    return rec


def main():
    i = int(os.environ["SLURM_ARRAY_TASK_ID"])
    assert 0 <= i < len(DS)
    ds = DS[i]
    meta = preflight(ds)
    checks = list((HERE / "check").glob("*/verified.json"))
    assert len(checks) == 1 and read(checks[0])["status"] == "PASS"
    entries, fits = bind(ds, meta)
    out = HERE / "scores" / ds / os.environ["SLURM_JOB_ID"]
    files = ["score.py","inputs.py","scope.py","protocol.py","audit.json","inputs.json","fit.py","row_source.py"]
    manifest = dict(**info(), label=STUDY, src={n:sha((SRC if n.endswith(".py") else HERE) / n) for n in files},
                    tests=sha(checks[0]), ds=ds, data=meta, entries=entries, fits=fits)
    write(out / "bound.json", manifest)
    xb = X.XBench(KIT, ds, "70", B, entries)
    assert xb.T == float(meta["T"])
    for k in range(5):
        for m in ALL:
            p = xb.pvec(m,k)
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    assert len(xb.verified) == len(entries)
    masks, facts = strata(xb, ds)
    results = {n:evaluate(xb,n,s) for n,s in masks.items()}
    result = dict(**info(), label=STUDY, B=B, ds=ds, facts=facts, results=results,
                  bound_sha256=sha(out/"bound.json"), n_verified=len(xb.verified))
    write(out / "score.json", X.clean(result))


if __name__ == "__main__":
    main()
