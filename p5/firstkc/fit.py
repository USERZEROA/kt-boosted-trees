"""Post hoc first-component fit, one CPU fold per array task.

Run fit.py only where each item has one first component across both files.
The three flags retain full catalogue sources and disable unknown fallback.
The historical restricted comparison used a training-period catalogue and an
unknown fallback together. Keep all feature slots, including constant ones.
The check of kc_field below uses invented tokens. Score post-cutoff events
separately in score.py. File-wide training diagnostics do not define the table.
row_source.py uses this file as a checked template for the conflict group.
See scope.py for the private directory layout and execution order.
"""
import os
import sys
import importlib.metadata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scope import DS, KIT, HERE, CODE, info, sha, preflight, write


def main():
    task = int(os.environ["SLURM_ARRAY_TASK_ID"])
    assert 0 <= task < len(DS) * 5
    ds, k = DS[task // 5], task % 5
    a = preflight(ds)
    # kt12b 按题号缓存该题最早出现的 KC 集。先验证这一缓存与每行首 KC 相同。
    assert not a["first_conflicts"] and a["components"] >= 8
    for switch in ("DROP", "KEEP_ONLY", "TCUT", "ASOF_BLOCKS", "ASOF_MODE", "ASOF_SEED",
                   "INSAMPLE", "LEARNER", "P5_MERGE_R", "P5_CONST", "P5_NEUTRAL7",
                   "FREEZE_BEFORE", "QTE_KC_BACKOFF"):
        os.environ.pop(switch, None)
    env = dict(TS_SHIFT="3", NO_IDORDER="1", NO_TS="0", KT_KINDS="test", FOLDS=str(k),
               XGB_DEVICE="cpu", P5_KC_FIRST="1", P5_KC_UNKNOWN="0", QM_TRAIN_ONLY="0")
    os.environ.update(env)
    target = HERE / "fits" / ds / f"fold{k}" / os.environ["SLURM_JOB_ID"]
    target.mkdir(parents=True, exist_ok=False)
    tag = "posthoc_firstkc"
    argv = [str(CODE / "p5/kt14p5_var.py"), str(KIT / "ours_data"), ds + "_gt70",
            "--out", str(target), "--tag", tag, "--seed", "1", "--depth", "8", "--colsample", "0.7"]
    versions = {n: importlib.metadata.version(n) for n in
                ("xgboost", "numba", "numpy", "pandas", "scikit-learn", "scipy")}
    cfg = dict(**info(), ds=ds, fold=k, fit_sha256=sha(__file__), audit_sha256=sha(HERE / "audit.json"),
               versions=versions, python=sys.version, env=env,
               argv=[Path(argv[0]).name, "DATA", argv[2], "--out", "PRIVATE", *argv[5:]])
    write(target / "launch.json", cfg)
    sys.path.insert(0, str(CODE / "p5"))
    import kt14p5_var as variant
    sys.argv = argv
    print(variant.install(), flush=True)
    assert variant.KC["first"] and not variant.KC["unknown"]
    assert variant.kc_field("7,999,-1", "4_2,35_6,-1") == "4,35,-1"
    names = variant.BASE_NAMES + variant.K14.PAIRS
    assert len(names) == 113
    variant.run_kt12b()
    files = {p.name: sha(p) for p in sorted(target.iterdir()) if p.is_file()}
    for kind in ("valid", "test"):
        assert f"{ds}_gt70_question_{tag}_{kind}_fold{k}.npy" in files
    write(target / "done.json", dict(**info(), ds=ds, fold=k, sha256=files, columns=names))


if __name__ == "__main__":
    main()
