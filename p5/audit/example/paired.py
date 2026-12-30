"""Replay the default single-benchmark panel on verified private exports.

Run from p5/audit/example with rebuild.py and the matching script tree.
There is no network step. Isolated Python and the rebuild.py dependencies
are required. The in-memory self-test uses NumPy and the sibling module.

    python -I -B paired.py --self-test
    python -I -B paired.py --score INPUT --pin PANEL_SHA --work NEW
    python -I -B paired.py --score INPUT --pin PANEL_SHA --work NEW \
        --fit-dir NEW_FIT --fit-sha FIT_JSON_SHA

INPUT has the three question-level G files specified in rebuild.py plus
the lawfully held, already scored, default test predictions for the same
benchmark. Use ordinary test exports, never validation or window exports.
Rename private copies to MODEL.FOLD.npy for folds 0 through 4. MODEL is
probe for the historical full tree, then akt, simplekt, sparsekt, qdkt, dkt,
sakt, dtransformer, qdktb, cokt, bestlrplus and iekt in panel order.
Each numeric NumPy matrix has four rows in order: zero-based test CSV row,
zero-based position, probability and binary response. The original scoring
filter uses the source time at that position. panel.sha256 lists exactly
the three CSV/JSON inputs and all sixty NPY files in the same sorted format
as training.sha256. PANEL_SHA is its trusted file digest. Use independent
receipts to establish provenance before mapping the files. Neither the
exports nor historical receipts come with the scripts.

With no fit directory, this checks only the archived panel. To add the
rebuilt tree, supply the private directory and receipt SHA from rebuild.py.
Only this tree is new. Each opponent stays fixed in both panels. Use a new
directory for every invocation. Retain panel.json, the complete unrounded
aggregate for comparing both methods and both undefined-draw rules, in
private storage. Score differences and intervals are in AUC points. The
maximum one-sided p is unadjusted across benchmarks. This example neither
trains opponents nor computes a cross-benchmark decision.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

DRIVER = "e3b3e0fbf1f7debaf5042cbe6005c3c55b0a36c6f344cc577b41b844996e8736"
sibling = Path(__file__).resolve().with_name("rebuild.py")
if sibling.is_symlink() or hashlib.sha256(sibling.read_bytes()).hexdigest() != DRIVER:
    sys.exit("Wrong rebuild.py version.")
sys.path.insert(0, str(sibling.parent))
import rebuild as R

OPP = "akt simplekt sparsekt qdkt dkt sakt dtransformer qdktb cokt bestlrplus iekt".split()
ARCHIVED = ["probe", *OPP]
DRAWS = 2000
TOL = 1e-10


def same(a, b):
    R.require(np.allclose(a, b, atol=TOL, rtol=0, equal_nan=True), "numeric cross-check")


def source_files():
    return [*R.INPUT, *(f"{m}.{k}.npy" for m in ARCHIVED for k in R.FOLDS)]


def tail(d):
    defined = np.isfinite(d)
    v = int(defined.sum())
    k = int(np.count_nonzero(d[defined] <= 0))
    u = len(d) - v
    return dict(tail=k, V=v, undefined=u, p_drop=(k+1)/(v+1) if v else None,
                p_unfav=(k+1+u)/(len(d)+1))


def differences(a, b, indices):
    # Direct indexing by (drawn fold, draw), independent of Bench.boot.
    cols = np.arange(indices.shape[0])[:, None]
    return dict(fixed=(a-b).mean(axis=0),
                two=a[indices, cols].mean(axis=1)-b[indices, cols].mean(axis=1))


def maxima(components, version):
    ps = [c["p"][version] for c in components.values()]
    return 1.0 if None in ps else max(ps)


def fit_files(fitdir, digest, work, pins, note):
    fitdir = fitdir.resolve(strict=True)
    rec = json.loads(R.read(fitdir, "fit.json", digest))
    R.require(rec["driver"] == DRIVER and rec["sources"] == R.SOURCES)
    R.require(rec["inputs"] == {k: pins[k] for k in R.INPUT} and rec["targets"] == note)
    R.require(set(rec["files"]) == {R.filename(k) for k in R.FOLDS})
    for k in R.FOLDS:
        f = R.filename(k)
        h = rec["files"][f]
        name = f"refit.{k}.npy"
        R.write(work / "input" / name, R.read(fitdir, "fits/" + f, h))
        pins[name] = h
    return rec


def reader(work, pins, models, split):
    cut, times, target, people, _, note = split
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, str(work / "code" / "p5"))
    import p5_ext as X
    R.require(X.P.OPP == OPP and X.P.ORDER[0] == R.DS and len(X.P.ORDER) == 11)
    for mod, name in [(X, "p5/p5_ext.py"), (X.P, "p5/p5_compare.py"),
                      (sys.modules["kt26_significance"], "ours/kt26_significance.py")]:
        R.require(Path(mod.__file__).resolve() == work / "code" / name)
    for name, dest in [(R.TEST, "ours_data/" + R.DS), (R.INFO, "pykt-toolkit/data/" + R.G)]:
        R.write(work / dest / name, R.read(work / "input", name, pins[name]))
    entries, direct = [], {}
    # Determine keys and labels from the source before calling either panel.
    for m in models:
        for k in R.FOLDS:
            name = f"{m}.{k}.npy"
            p = work / "input" / name
            a, h = R.panel_file(p, pins[name])
            direct[m, k] = R.project(a, target, times, cut)
            entries.append(dict(id=m, ds=R.DS, q="70", fold=k, kind="pred",
                                path="input/" + name, size=p.stat().st_size,
                                sha256=h, mtime="private copy"))
    bench = X.XBench(work, R.DS, "70", DRAWS, entries)
    uids, idx = np.unique(people, return_inverse=True)
    R.require(len(uids) == note["test_learners"] and np.array_equal(idx, bench.lrow))
    rng = np.random.default_rng(np.random.SeedSequence([2026, 5]).spawn(11)[0])
    weights = rng.multinomial(len(uids), np.ones(len(uids)) / len(uids), size=DRAWS)
    draws = rng.integers(0, 5, size=(DRAWS, 5))
    R.require(np.array_equal(weights, bench.W) and np.array_equal(draws, bench.F))
    y = target[:, 2]
    scores, boot = {}, {}
    error = 0.0
    for m in models:
        model = bench.model(m)
        R.require(model["complete"])
        scores[m], vecs = [], []
        for k in R.FOLDS:
            e = model["folds"][k][0]
            p = direct[m, k]
            R.require(e["n"] == len(y) and np.array_equal(p, bench.pvec(m, k)))
            R.require(np.array_equal(target[:, :2], np.column_stack((bench.rof[k], bench.pof[k]))))
            R.require(np.array_equal(y, bench.ref[k][1]))
            error = max(error, abs(e["pt"] - 100 * roc_auc_score(y, p)))
            w = weights[0, idx[target[:, 0]]]
            if len(np.unique(y[w > 0])) == 2:
                error = max(error, abs(e["bv"][0] - 100 * roc_auc_score(y, p, sample_weight=w)))
            scores[m].append(float(e["pt"]))
            vecs.append(e["bv"])
        boot[m] = np.stack(vecs)
    R.require(error <= TOL and len(bench.verified) == len(entries))
    return X, bench, direct, scores, boot, float(error)


def panel(X, xb, tree, scores, boot):
    x = X.iut_x(xb, tree, {n: n for n in OPP}, label="gt:s0")
    p = X.P.iut(xb, (tree, "gt", "s0"), X.P.opp_specs(R.DS, OPP), "gt:s0")
    star = max(OPP, key=lambda n: np.mean(scores[n]))
    R.require(x["complete"] and p["complete"] and x["strongest"] == p["strongest"] == star)
    same(x["a_auc"], p["probe"]["auc"])
    components = x["opponents"]
    for m, c in components.items():
        old = p["opponents"][m]["contrast"]
        ds = differences(boot[tree], boot[m], xb.F)
        same(c["fixed"]["D"], np.mean(np.subtract(scores[tree], scores[m])))
        same(c["two"]["D"], np.mean(scores[tree])-np.mean(scores[m]))
        for method, d in ds.items():
            s = c[method]
            same(d, s["_d"])
            expected = tail(d)
            R.require(all(s["pos"][k] == v for k, v in expected.items()), "tail mismatch")
            if expected["V"]:
                same(np.nanpercentile(d, [2.5, 97.5]), s["ci"])
        same(old["D"], c["two"]["D"])
        R.require(old["ci"] == c["two"]["ci"] and old["p_pos"] == c["p"]["two_drop"]
                  and old["nan_draws"] == c["two"]["pos"]["undefined"])
    R.require({v: maxima(components, v) for v in X.VERS} == x["item"]["p"])
    R.require(p["p_iut"] == x["item"]["p"]["two_drop"])
    return X.clean(dict(points=x["a_auc"], strongest=star, iut=x["item"]["p"],
                        opponents={m: {v: dict(D=c[v]["D"], ci=c[v]["ci"],
                                                  **{n: c[v]["pos"][n] for n in
                                                     ("V", "tail", "undefined", "p_drop", "p_unfav")})
                                           for v in ("fixed", "two")} for m, c in components.items()}))


def score(opt):
    work, pins = R.prepare(opt.score, opt.pin, opt.work, source_files(), "panel.sha256")
    split = R.load_split(work)
    note = split[-1]
    models = list(ARCHIVED)
    if opt.fit_dir:
        rec = fit_files(opt.fit_dir, opt.fit_sha, work, pins, note)
        models.append("refit")
    X, xb, direct, scores, boot, error = reader(work, pins, models, split)
    report = dict(targets=note, folds=scores, draws=DRAWS, independent_max_error=error,
                  archived=panel(X, xb, "probe", scores, boot))
    if opt.fit_dir:
        R.require(scores["refit"] == rec["fold_points"])
        report["rebuilt"] = panel(X, xb, "refit", scores, boot)
        report["comparison"] = dict(
            file_equal=[pins[f"probe.{k}.npy"] == pins[f"refit.{k}.npy"] for k in R.FOLDS],
            probability_equal=[np.array_equal(direct["probe", k], direct["refit", k]) for k in R.FOLDS],
            max_probability_delta=[float(np.abs(direct["probe", k]-direct["refit", k]).max())
                                   for k in R.FOLDS],
            fold_delta=np.subtract(scores["refit"], scores["probe"]).tolist())
    raw = R.serialize(report)
    R.write(work / "panel.json", raw)
    print("panel.json digest", R.sha(raw))


def self_test():
    R.require(len(source_files()) == len(set(source_files())) == 63)
    for d, expected in [([1, 0, -1, np.nan], (2, 3, 1, .75, .8)),
                        ([np.nan], (0, 0, 1, None, 1.0))]:
        R.require(tuple(tail(np.asarray(d)).values()) == expected)
    a = np.array([[2., 3.], [-1., -4.]])
    b = np.zeros_like(a)
    diff = differences(a, b, np.array([[0, 0], [1, 1]]))
    same(diff["fixed"], [.5, -.5])
    same(diff["two"], [2, -4])
    parts = {"a": {"p": {"trial": .1}}, "b": {"p": {"trial": .4}}}
    scores = {"a": .7, "b": .5}
    R.require(max(scores, key=scores.get) == "a" and maxima(parts, "trial") == .4)
    parts["a"]["p"]["trial"] = None
    R.require(maxima(parts, "trial") == 1)
    R.self_test()
    print(json.dumps({"synthetic": "pass"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--score", type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--fit-dir", type=Path)
    parser.add_argument("--fit-sha")
    opt = parser.parse_args()
    if opt.self_test:
        R.require(not any((opt.pin, opt.work, opt.fit_dir, opt.fit_sha)))
        self_test()
    else:
        R.require(opt.work and opt.pin and bool(opt.fit_dir) == bool(opt.fit_sha))
        score(opt)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, IndexError, KeyError, TypeError) as exc:
        sys.exit("Panel verification failed. Keep diagnostics private. " + type(exc).__name__)
