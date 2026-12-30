"""Score three new five-fold fits on the same ASSISTments 2017 positions.

  python -I -B score_route.py --self-test
  python -I -B score_route.py --input INPUT --pin PIN --work SCORE \
      --tree TREE TREE_SHA --ablation ABL ABL_SHA --logistic LR LR_SHA

Use the three directories and route.json digests from train_route.py. With
--example-tree only, TREE is instead a matching fit directory from the
companion rebuild.py --fit command and TREE_SHA is its fit.json digest.
No historical predictions are requested. See train_route.py for the INPUT
manifest and versions. Keep SCORE private. Optionally add --paper MACROS
for an aggregate comparison, or check an existing receipt independently:

  python -I -B score_route.py --check SCORE/paired.json --sha SHA --paper MACROS

MACROS is route_macros.tex. SHA is the printed digest of paired.json.
Compare fold points, means, both differences and interval endpoints with
absolute tolerance 1e-10 AUC points, zero relative tolerance. Valid and
nonpositive counts must agree exactly. Check selected ablation rounds and
logistic decay, C and solver iterations separately. Nonzero exit on discrepancy. These
checks use unrounded values. They cannot certify provenance or file equality.

Private exports are ordinary numeric NPY matrices without pickles. Rows
are zero-based CSV row, zero-based within-row position, probability and
response. Score only masked-in positions at or beyond the cut-off with
a valid predecessor in that row, non-padding item and component, and
binary response. Check coordinates before integer conversion. Pair models
on the entire independently enumerated ordered set. Compare mean fold
AUC times 100, counting tied predictions as half. Use all test learners,
including those without eligible positions. Use the common 2000 draws
from NumPy default_rng(SeedSequence([2026,5]).spawn(11)[0]), multinomial
learner counts first, five fold indices with replacement second. Fixed
fits average paired differences. The sensitivity analysis resamples folds
too. Report the 2.5 and 97.5 percentiles of defined differences and both
undefined-draw conventions. No selection across opponents or datasets.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve()
TRAINER = "c12f1409d75e125c53f1bab929b4865d822f9bb1530392bd836201b33acae7dd"
PAIRED = "34cbcdaa0834008a8ae1590e5fb4884b8ba37c4ce5c7dca9dc7a8cb986ee44f8"
MODELS = ("tree", "ablation", "logistic")
VERSIONS = ("fixed", "two")
TOL = 1e-10
DRAWS = 2000


def check(ok, why="verification failed"):
    if not ok:
        raise ValueError(why)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def pinned(path, h):
    check(path.absolute() == path.resolve(strict=True) and path.is_file())
    b = path.read_bytes()
    check(sha(b) == h, "wrong digest")
    return b


def dependencies():
    trainer = HERE.with_name("train_route.py")
    pinned(trainer, TRAINER)
    sys.path.insert(0, str(trainer.parent))
    import train_route as tr
    check(Path(tr.__file__).resolve() == trainer)
    rb = tr.companion()
    paired = tr.ROOT / "p5/audit/example/paired.py"
    pinned(paired, PAIRED)
    import paired as sp
    check(Path(sp.__file__).resolve() == paired and sp.R is rb and sp.DRAWS == DRAWS)
    return tr, rb, sp


def numeric(a, b):
    return all(type(x) in (int, float) and math.isfinite(x) for x in (a, b)) and abs(a-b) <= TOL


def flatten(rec):
    out = {}
    check(rec["draws"] == DRAWS and set(rec["folds"]) == set(rec["means"]) == set(MODELS))
    check(set(rec["pairs"]) == set(MODELS[1:]))
    for model in MODELS:
        prefix = model.title()
        folds = rec["folds"][model]
        check(len(folds) == 5 and all(0 <= x <= 100 for x in folds))
        check(numeric(rec["means"][model], sum(folds)/5))
        out[prefix+"Mean"] = rec["means"][model]
        for i, value in zip("ABCDE", folds, strict=True):
            out[prefix+"Fold"+i] = value
    for model in MODELS[1:]:
        check(set(rec["pairs"][model]) == set(VERSIONS))
        for method in VERSIONS:
            z = rec["pairs"][model][method]
            prefix = model.title()+method.title()
            v, k = z["V"], z["tail"]
            check(type(v) is int and type(k) is int and 0 <= k <= v <= DRAWS)
            check(z["undefined"] == DRAWS-v)
            check(z["p_drop"] == ((k+1)/(v+1) if v else None))
            check(z["p_unfav"] == (k+1+DRAWS-v)/(DRAWS+1))
            check(numeric(z["D"], rec["means"]["tree"]-rec["means"][model]))
            lo, hi = z["ci"]
            check(v and -100 <= lo <= hi <= 100, "no estimable interval")
            out.update({prefix+"Lead": z["D"], prefix+"Lower": lo,
                        prefix+"Upper": hi, prefix+"Valid": v, prefix+"Tail": k})
    return out


def field(tex, key):
    rows = re.findall(r"^\\newcommand\{\\RouteAudit"+key+r"\}\{([^{}]*)\}", tex, re.M)
    check(len(rows) == 1, "missing or repeated paper field")
    return rows[0]


def verify(rec, tex):
    tr, rb, sp = dependencies()
    check(rec["targets"] == tr.TARGET and rec["metadata"] == tr.META)
    check(rec["scorer"] == sha(HERE.read_bytes()) and rec["trainer"] == TRAINER)
    check(rec["paired"] == PAIRED and rec["driver"] == tr.DRIVER)
    check(rec["sources"] == {**rb.SOURCES, "ours/kt25_bestlrplus.py": tr.LOGISTIC})
    check(rec["environment"] == dict(python="3.12.16", arch="x86_64", libraries=tr.VERSIONS))
    check(set(rec["inputs"]) == set(tr.SPLIT) and rec["input_bytes_exact"] == (rec["inputs"] == tr.SPLIT))
    check(all(rec["inputs"][k] == tr.SPLIT[k] for k in (rb.TRAIN, rb.TEST)))
    for key, val in [("TrainHash", tr.SPLIT[rb.TRAIN]), ("TestHash", tr.SPLIT[rb.TEST]),
                     ("MetaHash", tr.SPLIT[rb.INFO]), ("KeyHash", tr.TARGET["keys"]),
                     ("LabelHash", tr.TARGET["labels"]), ("TrainerHash", TRAINER),
                     ("ScorerHash", rec["scorer"])]:
        check(field(tex, key) == val, "source or split mismatch")
    if rec["input_bytes_exact"]:
        check(rec["training_pin"] == field(tex, "TrainingPin"), "manifest mismatch")
    check(set(rec["selections"]) == set(MODELS))
    if rec["reused_example"]:
        check(rec["selections"]["tree"] is None)
    else:
        check(len(rec["selections"]["tree"]) == 5 and
              all(1 <= t["rounds"] <= 8000 for t in rec["selections"]["tree"]))
    choices = {}
    for arm, key, stem in (("ablation", "rounds", "AblationBest"),
                           ("logistic", "setting", "LogisticDecay"),
                           ("logistic", "C", "LogisticPenalty"),
                           ("logistic", "iterations", "LogisticIterations")):
        for tag, sel in zip("ABCDE", rec["selections"][arm], strict=True):
            expected = field(tex, stem+tag)
            value = sel[key]
            choices[stem+tag] = value == (expected if key == "setting" else float(expected))
    errors, delta = [], {}
    for name, x in flatten(rec).items():
        value = field(tex, "Exact"+name)
        count = name.endswith(("Valid", "Tail"))
        y = int(value) if count else float(value)
        delta[name] = x-y
        if not (x == y if count else numeric(x, y)):
            errors.append(name)
    print(json.dumps(dict(fields=len(delta), differences=errors,
                          max_abs=max(map(abs, delta.values())), selections=len(choices),
                          different_selections=[k for k, ok in choices.items() if not ok],
                          metadata_bytes_equal=rec["input_bytes_exact"]), allow_nan=False))
    check(not errors, "aggregate discrepancy")
    check(all(choices.values()), "selection discrepancy")


def import_model(rb, tr, model, source, work, pins, split, env, example):
    folder, h = Path(source[0]).absolute(), source[1]
    cut, times, target, _, valid, note = split
    name = "fit.json" if example else "route.json"
    rec = json.loads(pinned(folder / name, h))
    check(rec["inputs"] == {k: pins[k] for k in rb.INPUT})
    check(rec["targets"] == note and rec["driver"] == tr.DRIVER)
    if example:
        check(model == "tree" and rec["sources"] == rb.SOURCES and rec["threads"] == 4)
        check(set(rec["files"]) == {rb.filename(k) for k in rb.FOLDS})
    else:
        check(rec["trainer"] == TRAINER and rec["model"] == model and rec["environment"] == env)
        check(rec["sources"] == {**rb.SOURCES, "ours/kt25_bestlrplus.py": tr.LOGISTIC})
        check(set(rec["files"]) == {tr.filename(model, k, kind)
                                    for k in rb.FOLDS for kind in ("test", "valid")})
        check(rec["pin"] == sha((work / "input.pin").read_bytes()))
        check(rec["metadata"] == tr.META and rec["exact_inputs"] == (rec["inputs"] == tr.SPLIT))
        check(rec["options"].get("DROP", "") == (tr.DROP if model == "ablation" else ""))
        for key, val in rb.environment(work).items():
            if key in ("TS_SHIFT", "NO_IDORDER", "NO_TS", "KT_KINDS", "QM_TRAIN_ONLY",
                       "FOLDS", "XGB_DEVICE") or key.endswith("_NUM_THREADS"):
                check(rec["options"][key] == val)
        trace, chosen = tr.selection(model, folder)
        check(trace == rec["observation"])
        from sklearn.metrics import roc_auc_score
        for k in rb.FOLDS:
            n = tr.filename(model, k, "valid")
            path = folder / "fits" / n
            check(path.resolve(strict=True) == path)
            a, _ = rb.panel_file(path, rec["files"][n])
            v = rb.project(a, valid[k])
            chosen[k]["probability_valid"] = float(roc_auc_score(valid[k][:, 2], v))
        check(chosen == rec["selected"])
    for k in rb.FOLDS:
        n = rb.filename(k) if example else tr.filename(model, k, "test")
        dest = f"{model}.{k}.npy"
        pins[dest] = rec["files"][n]
        rb.write(work / "input" / dest, rb.read(folder, "fits/"+n, pins[dest]))
    return rec


def calculate(sp, work, pins, split):
    import numpy as np
    x, bench, direct, folds, boot, error = sp.reader(work, pins, list(MODELS), split)
    means = {m: float(np.mean(folds[m])) for m in MODELS}
    pairs = {}
    for m in MODELS[1:]:
        cmp = x.compare(bench, "tree", m, "pos")
        check(cmp["complete"])
        pairs[m] = {}
        direct_draws = sp.differences(boot["tree"], boot[m], bench.F)
        for method in VERSIONS:
            z, vec = cmp[method], direct_draws[method]
            sp.same(z["_d"], vec)
            check(numeric(z["D"], means["tree"]-means[m]))
            tail = sp.tail(vec)
            check(all(z["pos"][k] == val for k, val in tail.items()))
            if tail["V"]:
                sp.same(z["ci"], np.nanpercentile(vec, [2.5, 97.5]))
            pairs[m][method] = dict(D=z["D"], ci=z["ci"], **tail)
    agg = dict(folds=folds, means=means, pairs=pairs, draws=DRAWS, independent_abs=error)
    flatten(agg)
    return agg, direct


def score(opt):
    tr, rb, sp = dependencies()
    env = tr.version()
    work, pins = rb.prepare(opt.input, opt.pin, opt.work, rb.INPUT)
    rb.write(work / "input.pin", rb.read(opt.input.resolve(), "training.sha256", opt.pin))
    split = rb.load_split(work)
    meta = json.loads((work / "input" / rb.INFO).read_bytes())
    exact = tr.split_check(pins, meta, split[-1], list(map(len, split[-2])))
    base = dict(pins)
    fits = {m: import_model(rb, tr, m, getattr(opt, m), work, pins, split, env,
                            opt.example_tree and m == "tree") for m in MODELS}
    result, _ = calculate(sp, work, pins, split)
    if opt.example_tree:
        check(fits["tree"]["fold_points"] == result["folds"]["tree"])
    result.update(scorer=sha(HERE.read_bytes()), trainer=TRAINER, paired=PAIRED,
                  driver=tr.DRIVER, sources={**rb.SOURCES, "ours/kt25_bestlrplus.py": tr.LOGISTIC},
                  environment=env, targets=split[-1], inputs=base, input_bytes_exact=exact,
                  metadata=tr.META, training_pin=opt.pin, reused_example=opt.example_tree,
                  receipts={m: getattr(opt, m)[1] for m in MODELS},
                  selections={m: fits[m].get("selected") for m in MODELS})
    b = rb.serialize(result)
    rb.write(work / "paired.json", b)
    print("paired.json SHA-256", sha(b))
    return result


def self_test():
    means = dict(tree=53., ablation=55., logistic=52.)
    rec = dict(draws=DRAWS, means=means, folds={k: [v]*5 for k, v in means.items()}, pairs={})
    for m in MODELS[1:]:
        d = means["tree"]-means[m]
        rec["pairs"][m] = {v: dict(D=d, ci=[d-1, d+1], V=1999, tail=2, undefined=1,
                                    p_drop=3/2000, p_unfav=4/2001) for v in VERSIONS}
    check(len(flatten(rec)) == 38 and numeric(0, TOL) and not numeric(0, 2*TOL))
    check(field(r"\newcommand{\RouteAuditKey}{7}", "Key") == "7")
    for key, val in [("D", 0), ("tail", 3), ("ci", [2., 1.]), ("undefined", 0)]:
        row = rec["pairs"]["ablation"]["fixed"]
        keep = row[key]
        row[key] = val
        try:
            flatten(rec)
        except ValueError:
            row[key] = keep
            continue
        raise ValueError("negative control")
    print("Synthetic aggregate checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--input", type=Path)
    mode.add_argument("--check", type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--paper", type=Path)
    parser.add_argument("--sha")
    for m in MODELS:
        parser.add_argument("--"+m, nargs=2, metavar=("DIR", "SHA"))
    parser.add_argument("--example-tree", action="store_true")
    opt = parser.parse_args()
    inputs = [opt.pin, opt.work, opt.tree, opt.ablation, opt.logistic]
    if opt.input:
        check(all(inputs) and not opt.sha)
        result = score(opt)
    else:
        check(not any(inputs) and not opt.example_tree)
        if opt.self_test:
            check(not opt.paper and not opt.sha)
            return self_test()
        check(opt.paper and opt.sha)
        result = json.loads(pinned(opt.check.absolute(), opt.sha))
    if opt.paper:
        verify(result, opt.paper.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
