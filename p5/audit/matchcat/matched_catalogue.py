"""Full-catalogue reference, with an unchanged refit as a numerical control.

For a licensed local analysis call fit_once in two fresh Python workers per
fold. Supply the reviewed catalogue implementation, its original feature
modules and the authorised split separately. Each worker fits exactly one
full model. The callback owns all private outputs. No files are opened by
the synthetic check. Use an isolated interpreter with bytecode disabled.
"""
from hashlib import sha256
from pathlib import Path
import os
import sys

BASE = "5c19da8cb74b2ab627ee90f5724190053088d34b2f3d3d7e65d1680834126b60"
THREADS = ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "BLIS_NUM_THREADS")


def require(ok):
    if not ok:
        raise ValueError("Incompatible catalogue implementation or configuration")


def replace_once(text, old, new):
    require(text.count(old) == 1)
    return text.replace(old, new)


def pool_check(pools):
    require({"blas", "openmp"} <= {p["user_api"] for p in pools})
    require(all(p["num_threads"] == 1 for p in pools))


def verify_config(config):
    generic = config["learner"]["generic_param"]
    require(generic["device"] == "cpu")
    require(int(generic["nthread"]) == 1 and int(generic["seed"]) == 1)


def full_source(raw):
    """Limit the change to catalogue coverage, its check and one fit.

    Use the reviewed script only when its bytes pass the pin.
    The t/v and test metadata are concatenated only for the independent
    mapping assertion. The original feature loader constructs its own map.
    """
    require(sha256(raw).hexdigest() == BASE)
    text = raw.decode("utf8")
    changes = (
        ('QM_TRAIN_ONLY="1"', 'QM_TRAIN_ONLY="0"'),
        ('assert tuple(ct["_qm_files"]) == (tvname,)',
         'assert tuple(ct["_qm_files"]) == (tvname, "test_sequences_quelevel.csv")'),
        ('meta = check_catalogue(np, ct, tv, nq, ncon, proj, S, co)',
         'fields = ["questions", "concepts"]\n'
         '    both = pd.concat([tv[fields], test[fields]], ignore_index=True)\n'
         '    meta = check_catalogue(np, ct, both, nq, ncon, proj, S, co)\n'
         '    del both'),
        ('for arm in ("C", "D"):', 'for arm in ("C",):'),
        ('basis = np.linalg.svd(ec, full_matrices=False)[2][:8].T',
         'observe("projection")\n'
         '    basis = np.linalg.svd(ec, full_matrices=False)[2][:8].T'),
        ('bst = xgb.train(PARAMS, tr, 8000, evals=[(va, "valid")],',
         'observe("training")\n'
         '        bst = xgb.train(PARAMS, tr, 8000, evals=[(va, "valid")],'),
        ('last = bst.best_iteration + 1',
         'observe("prediction", bst)\n        last = bst.best_iteration + 1'),
    )
    for old, new in changes:
        text = replace_once(text, old, new)
    return text


def fit_once(source, modules, split, dataset, fold, destination, save, observe):
    require(__debug__ and sys.flags.isolated and sys.dont_write_bytecode)
    require(all(os.environ.get(k) == "1" for k in THREADS))
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "")
    text = full_source(Path(source).read_bytes())
    ns = {"__name__": "full_reference", "observe": observe}
    exec(compile(text, "<reviewed-catalogue>", "exec"), ns)
    require(ns["SWITCHES"]["QM_TRAIN_ONLY"] == "0")
    require(ns["PARAMS"]["seed"] == ns["PARAMS"]["nthread"] == 1)
    require(ns["PARAMS"]["device"] == "cpu" and ns["PARAMS"]["tree_method"] == "hist")

    def receive(path, arm, values, meta):
        require(arm == "C" and len(meta["retained"]) == 113)
        require(meta["columns"] == meta["retained"])
        save(path, values, meta)

    ns["fit_pair"](modules, split, dataset, fold, destination, receive)


def self_test():
    pools = [{"user_api": t, "num_threads": 1} for t in ("blas", "openmp")]
    pool_check(pools)
    good = dict(device="cpu", nthread="1", seed="1")
    verify_config({"learner": {"generic_param": good}})
    assert replace_once("x+y", "y", "z") == "x+z"
    bad = [
        lambda: full_source(b"unverified"),
        lambda: replace_once("xx", "x", "a"),
        lambda: replace_once("xx", "b", "a"),
        lambda: pool_check(pools[:1]),
        lambda: pool_check(pools + [dict(user_api="blas", num_threads=2)]),
        lambda: verify_config({"learner": {"generic_param": dict(good, seed="2")}}),
        lambda: verify_config({"learner": {"generic_param": dict(good, nthread="4")}}),
    ]
    for case in bad:
        try:
            case()
        except ValueError:
            continue
        raise AssertionError("Expected configuration rejection")
    print("PASS synthetic checks for model configuration, thread limits and source pin")


if __name__ == "__main__":
    if sys.argv[1:] != ["--self-test"]:
        raise SystemExit("Use --self-test or import fit_once with authorised inputs.")
    self_test()
