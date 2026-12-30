"""Post hoc CPU reconstruction, one model at a time. No network or old scores.

Place in p5/audit/route in the matching script distribution. Use the Linux
environment below, four CPU threads, a private allocation and new work paths
outside the distribution. INPUT is the authorised global-time split described
in ../example/rebuild.py. PIN is the independently checked digest of its
training.sha256 (lowercase file SHA-256, two spaces, bare filename, LF in
basename order). Use these commands even without any archived predictions.

  python -I -B train_route.py --self-test
  python -I -B train_route.py --input INPUT --pin PIN --model tree --work TREE
  python -I -B train_route.py --input INPUT --pin PIN --model ablation --work ABL
  python -I -B train_route.py --input INPUT --pin PIN --model logistic --work LR

Keep each new route.json and its printed SHA-256 for score_route.py. Do not
share work directories, manifests, logs, scores by event, or identifiers.
Offline self-test needs only Python. Fit requires the companion sources.
A successful run authenticates consistency, not access rights or chronology.

The two trees use identical CPU histogram settings. The second drops only
pt*, pn* and trans_te. Outer validation holds out one fold. Training row
statistics exclude its own fold too. Both use training and test catalogue
metadata. Validation AUC selects the best prefix of up to 8000 rounds with
patience 150. The study's default tree label denotes actual seed 1.
Best-LR+ uses the original four decay tuples at C=1, then C=0.1 and 10
at the best tuple. Ties retain the first candidate. Selection uses validation
decision scores. LBFGS has no stochastic sampling seed. No neural model runs.
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import math
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import warnings

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3] if len(HERE.parents) > 3 else None
DRIVER = "e3b3e0fbf1f7debaf5042cbe6005c3c55b0a36c6f344cc577b41b844996e8736"
LOGISTIC = "027f079e6afdad954f3105282489c3981a747089c64bf2f16458cdcbba029dc5"
MODELS = ("tree", "ablation", "logistic")
TAGS = dict(tree="s_full", ablation="without_transition", logistic="bestlrplus")
VERSIONS = {"numpy": "2.5.5", "pandas": "2.3.3", "scipy": "1.18.1",
            "numba": "0.68.1", "llvmlite": "0.50.0", "scikit-learn": "1.9.1",
            "xgboost": "3.4.1", "threadpoolctl": "3.8.0"}
SPLIT = {"train_valid_sequences_quelevel.csv": "27854767b3219d8078dd0d5d48b242e2eb5afb8b7c45e829ba7504efd837ff4c",
         "test_sequences_quelevel.csv": "9cc34b24387bff02570065ee9f0bdb2ebb5d1846b8d39fef85efad5920a00b98",
         "gt_info.json": "f7430404798d8bfbd9ceee2988463bc4dde4d6ebfc2ad27edb4cf2f9672b4e93"}
META = dict(T=1137081493000.0, positions_after=534765, positions_before=763968,
            rows_after=3368, rows_before=4487, quantile=0.7, time_column="timestamps")
TARGET = dict(train_learners=1308, test_learners=341, fold_rows=[650, 658, 655, 755, 650],
              targets=51668, keys="7f116ad83e61d852eb6ad28dc7692196985e3c3edc2a23acaa972e3964e7f455",
              labels="a1d3bb4c2f301a72fe92a9171f7326741358f0d8f6b18dcdb2cd34996741d805")
VALID = [101908, 101647, 103026, 122937, 101879]
SETTINGS = {"elemmath": [.8, .8, .01, .028], "ednet": [.9, 1., .01, .02],
            "eedi": [.8, 1., .014, .02], "junyi15": [.9, .7, .026, .02]}
PARAMS = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist",
              device="cpu", max_depth=8, eta=.03, subsample=.8, colsample_bytree=.7,
              min_child_weight=20, seed=1, **{"lambda": 2.})
DROP = "pt*:pn*:trans_te"


def check(ok, why="inconsistent input"):
    if not ok:
        raise ValueError(why)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def companion():
    path = ROOT / "p5/audit/example/rebuild.py"
    check(path.resolve(strict=True) == path and digest(path.read_bytes()) == DRIVER)
    sys.path.insert(0, str(path.parent))
    import rebuild
    check(Path(rebuild.__file__).resolve() == path)
    return rebuild


def version():
    got = {p: md.version(p) for p in VERSIONS}
    check(got == VERSIONS and platform.python_version() == "3.12.16"
          and sys.platform == "linux" and platform.machine() == "x86_64",
          "different environment")
    check(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) == 4, "use four CPU threads")
    return dict(python=platform.python_version(), arch=platform.machine(), libraries=got)


def split_check(pins, meta, note, lengths):
    # make_gt records the user's private source directory. Only that field
    # may vary in derived metadata. Always report raw file equality separately.
    check(set(pins) == set(SPLIT) and all(pins[k] == v for k, v in SPLIT.items()
                                         if k != "gt_info.json"), "different CSV bytes")
    clean = dict(meta)
    clean.pop("source", None)
    check(clean == META and note == TARGET and lengths == VALID, "different split")
    return pins == SPLIT


def choice(values):
    check(len(values) == 6 and all(math.isfinite(v) and 0 <= v <= 1 for v in values))
    idx = max(range(4), key=values.__getitem__)
    winner = max([idx, 4, 5], key=values.__getitem__)
    return list(SETTINGS)[idx], (1., 1., 1., 1., .1, 10.)[winner], winner


def validate_round(record):
    best, total = record["best"], record["built"]
    check(1 <= best <= total <= 8000 and total == min(best + 150, 8000))
    check(record["ranges"] == [[0, best], [0, best]], "unexpected prediction range")


def worker(model):
    # Observe unmodified training calls and returns. Neither fitting,
    # stopping nor the winning model is implemented by the observers.
    check(sys.flags.isolated and sys.flags.dont_write_bytecode and __debug__)
    rb = companion()
    here = Path.cwd()
    for key, h in {**rb.SOURCES, "ours/kt25_bestlrplus.py": LOGISTIC}.items():
        rb.read(here / "code", key, h)
    for name in (rb.TRAIN, rb.TEST):
        rb.read(here / "data" / rb.G, name, SPLIT[name])
    check(not (here / "fits").exists() and not (here / "trace.json").exists())
    import sklearn.metrics as metrics
    import xgboost as xgb
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression as LR
    from threadpoolctl import threadpool_info

    work = Path.cwd()
    data = work / "data"
    dest = work / "fits"
    dest.mkdir()
    ds = "assist2017_gt70"
    check(os.environ.get("DROP", "") == (DROP if model == "ablation" else ""))
    traces = []
    if model == "logistic":
        script = "kt25_bestlrplus.py"
        args = ["--folds", "0", "1", "2", "3", "4", "--kinds", "test"]
        orig_fit, orig_auc = LR.fit, metrics.roc_auc_score

        def observe_fit(obj, x, y, *a, **kw):
            check(obj.solver == "lbfgs" and obj.max_iter == 2000 and obj.tol == 1e-4
                  and obj.random_state is None and obj.fit_intercept and obj.class_weight is None)
            check(obj.C == (1., 1., 1., 1., .1, 10.)[len(traces) % 6])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                ret = orig_fit(obj, x, y, *a, **kw)
            traces.append(dict(C=obj.C, iterations=int(obj.n_iter_[0]), rows=len(y),
                               warnings=sum(issubclass(w.category, ConvergenceWarning) for w in caught),
                               other_warnings=sum(not issubclass(w.category, ConvergenceWarning) for w in caught)))
            return ret

        def observe_auc(y, p, *a, **kw):
            value = orig_auc(y, p, *a, **kw)
            if "value" not in traces[-1]:
                check(len(y) == VALID[(len(traces)-1)//6])
                traces[-1]["value"] = float(value)
            return value

        LR.fit, metrics.roc_auc_score = observe_fit, observe_auc
    else:
        script = "kt12b_generic.py"
        args = ["--tag", TAGS[model], "--seed", "1", "--depth", "8", "--colsample", "0.7"]
        orig_train, orig_predict = xgb.train, xgb.Booster.predict

        def observe_train(params, x, rounds, **kw):
            check(params == PARAMS and rounds == 8000 and kw["early_stopping_rounds"] == 150)
            valid, name = kw["evals"][0]
            check(len(kw["evals"]) == 1 and name == "valid" and valid.num_row() == VALID[len(traces)])
            check(x.num_col() == (113 if model == "tree" else 96))
            check(x.num_row() == sum(VALID) - valid.num_row())
            obj = orig_train(params, x, rounds, **kw)
            traces.append(dict(best=obj.best_iteration+1, built=obj.num_boosted_rounds(),
                               columns=x.num_col(), value=float(obj.best_score), ranges=[]))
            return obj

        def observe_predict(obj, *a, **kw):
            result = orig_predict(obj, *a, **kw)
            if "iteration_range" in kw and traces:
                traces[-1]["ranges"].append(list(kw["iteration_range"]))
            return result

        xgb.train, xgb.Booster.predict = observe_train, observe_predict
    path = work / "code" / "ours" / script
    sys.argv = [str(path), str(data), ds, "--out", str(dest), *args]
    runpy.run_path(str(path), run_name="__main__")
    pools = [{k: t.get(k) for k in ("internal_api", "version", "num_threads", "architecture")}
             for t in threadpool_info()]
    check(all(0 < p["num_threads"] <= 4 for p in pools))
    info = dict(observed=traces, pools=pools, script=script, flags=args)
    with (work / "trace.json").open("x", encoding="utf8") as f:
        json.dump(info, f, allow_nan=False)


def selection(model, work):
    observed = json.loads((work / "trace.json").read_bytes())
    traces = observed["observed"]
    selected = []
    if model == "logistic":
        check(len(traces) == 30)
        result = json.loads((work / "fits/assist2017_gt70_question_bestlrplus_summary.json").read_bytes())
        check(result["folds"] == list(range(5)))
        for k in range(5):
            group = traces[6*k:6*k+6]
            check(all(t["rows"] == sum(VALID)-VALID[k] for t in group))
            name, c, win = choice([t["value"] for t in group])
            chosen = result["chosen"][str(k)]
            check(chosen["setting"] == name and chosen["params"] == SETTINGS[name]
                  and chosen["C"] == c and group[win]["value"] == chosen["valid_auc"])
            selected.append(dict(setting=name, C=c, valid=group[win]["value"],
                                 iterations=group[win]["iterations"], candidate=win))
    else:
        check(len(traces) == 5)
        for t in traces:
            validate_round(t)
            selected.append(dict(rounds=t["best"], valid=t["value"]))
    return observed, selected


def filename(model, k, kind):
    return f"assist2017_gt70_question_{TAGS[model]}_{kind}_fold{k}.npy"


def fit(opt):
    check(sys.flags.isolated and sys.flags.dont_write_bytecode and __debug__)
    env = version()
    rb = companion()
    work, pins = rb.prepare(opt.input, opt.pin, opt.work, rb.INPUT)
    cut, times, target, _, valid, note = rb.load_split(work)
    exact = split_check(pins, json.loads((work / "input" / rb.INFO).read_bytes()), note, list(map(len, valid)))
    sources = dict(rb.SOURCES)
    extra = "ours/kt25_bestlrplus.py"
    rb.write(work / "code" / extra, rb.read(ROOT, extra, LOGISTIC))
    sources[extra] = LOGISTIC
    for name in (rb.TRAIN, rb.TEST):
        rb.write(work / "data" / rb.G / name, rb.read(work / "input", name, pins[name]))
    settings = rb.environment(work)
    if opt.model == "ablation":
        settings["DROP"] = DROP
    cmd = [sys.executable, "-I", "-B", "-X", "utf8", str(HERE), "--worker", opt.model]
    with (work / "private.log").open("xb") as log:
        subprocess.run(cmd, cwd=work, env=settings, stdout=log, stderr=subprocess.STDOUT, check=True)
    trace, selected = selection(opt.model, work)
    from sklearn.metrics import roc_auc_score
    files = {}
    for k in rb.FOLDS:
        for kind in ("valid", "test"):
            name = filename(opt.model, k, kind)
            a, files[name] = rb.panel_file(work / "fits" / name)
            if kind == "valid":
                pv = rb.project(a, valid[k])
                v = float(roc_auc_score(valid[k][:, 2], pv))
                selected[k]["probability_valid"] = v
                if opt.model != "logistic":
                    check(abs(v-selected[k]["valid"]) <= 1e-10, "validation score mismatch")
            else:
                rb.project(a, target, times, cut)
    opts = {k: v for k, v in settings.items() if k in
            ("DROP", "FOLDS", "TS_SHIFT", "NO_IDORDER", "NO_TS", "KT_KINDS", "QM_TRAIN_ONLY",
             "XGB_DEVICE") or k.endswith("_NUM_THREADS")}
    rec = dict(model=opt.model, inputs=pins, pin=opt.pin, sources=sources, targets=note,
               environment=env, options=opts, exact_inputs=exact, metadata=META,
               selected=selected, observation=trace, files=files, driver=DRIVER,
               trainer=digest(HERE.read_bytes()))
    data = rb.serialize(rec)
    rb.write(work / "route.json", data)
    print("route.json SHA-256", digest(data))


def self_test():
    check(choice([.4, .5, .5, .3, .5, .5]) == ("ednet", 1., 1))
    check(choice([.4, .2, .6, .3, .8, .9]) == ("eedi", 10., 5))
    validate_round(dict(best=12, built=162, ranges=[[0, 12]]*2))
    validate_round(dict(best=7999, built=8000, ranges=[[0, 7999]]*2))
    for fn, arg in [(choice, [.5]*5), (choice, [float("nan")]*6),
                    (validate_round, dict(best=12, built=162, ranges=[[0, 11]]*2)),
                    (validate_round, dict(best=15, built=164, ranges=[[0, 15]]*2))]:
        try:
            fn(arg)
        except ValueError:
            continue
        raise ValueError("negative control")
    print("Synthetic selection and stopping checks passed.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--self-test", action="store_true")
    action.add_argument("--input", type=Path)
    action.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    p.add_argument("--pin")
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--work", type=Path)
    opt = p.parse_args()
    if opt.input:
        check(opt.model and opt.pin and opt.work)
        fit(opt)
    else:
        check(not (opt.model or opt.pin or opt.work))
        if opt.self_test:
            self_test()
        else:
            worker(opt.worker)


if __name__ == "__main__":
    main()
