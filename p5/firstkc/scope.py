"""First listed knowledge component (M02, post hoc) | reproduction guide.

This reuses the eight development benchmarks and the original test learners.
It does not change any registered decision. Only the six models in DIRECT use
the same first-component convention unconditionally. The tree keeps item,
timing and population features. Its catalogue includes train/validation and
test item metadata, even for unseen items. A difference from the full or
restricted tree cannot isolate a single causal mechanism.

Research workflow for authorized holders only. The sources alone do not
reconstruct the historical inputs. Keep this source root read-only. Set
P5_KIT to an absolute, separate private study root K containing only the
authorized inputs. Use a fresh K/p5/firstkc for all derived files. Keep
predictions, caches, temporary files, console streams and PDFs private.
Never substitute the digest of a public copy for a historical manifest digest.

Required inputs under K
  ours_data/<ds>_gt70/{train_valid,test}_sequences_quelevel.csv
  ours_data/<ds>/test_sequences_quelevel.csv (assist2009 uses assist2009_asof)
  pykt-toolkit/data/<ds>_gt70/gt_info.json (T and time_column)
  p5/manifests/p5x_manifest_kc.json with historical code hashes
  Original default-seed predictions at the exact paths in inputs.expected
  The external pyKT and registration files enumerated in check_v2.sources.
No data, preregistration files, upstream models or original outputs are bundled.

Use Linux, Python 3.10+ with NumPy, pandas, Numba, SciPy, scikit-learn and
XGBoost. Preserve byte endings when transferring the scripts. Use a clean
CPU-only Slurm batch job for each step, no GPU, no hold, wall time at most
one day, umask 077. Set CUDA_VISIBLE_DEVICES empty, OMP_NUM_THREADS to the
allocated CPU count and separate writable TMPDIR and NUMBA_CACHE_DIR per job.
Use python -I -B -X utf8 from this script directory without -O. Slurm supplies
SLURM_JOB_ID, SLURM_CPUS_PER_TASK and the specified array indices. Retain
the job IDs of the aggregate and table stages as A and T.

  1. audit.py (1 CPU) and check_v2.py (2 CPUs), each once. Both must pass.
  2. inputs.py (2 CPUs) binds existing controls. For new CPU fits (8 CPUs),
     array task i = 5 * DS index + fold. Use fit.py on 10-29,35-39 and
     row_source.py on 0-9,30-34. Confirm these groups against audit.json.
  3. score.py (8 CPUs, NUMBA_NUM_THREADS=8), indices 0-7 after all folds
     and controls are available. No selection among duplicate completions.
  4. aggregate.py (2 CPUs), then render.py (1 CPU) with the absolute path
     K/p5/firstkc/reports/A/firstkc_results.json. Follow render.py for TeX.
  5. validate.py A T (2 CPUs) after a successful two-mode table build.

These are research stages. test_release_sources.py at the root of the folder checks
the sources without data. No stage here launches a job.
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

SRC = Path(__file__).resolve().parent
CODE = SRC.parents[1]
if not __debug__:
    raise RuntimeError("Verification requires assertions")
if not os.environ.get("P5_KIT") or not Path(os.environ["P5_KIT"]).is_absolute():
    raise RuntimeError("Set P5_KIT to an absolute private study root")
KIT = Path(os.environ["P5_KIT"]).resolve(strict=True)
if KIT == CODE or CODE in KIT.parents or KIT in CODE.parents:
    raise RuntimeError("Keep the private study root separate from this folder")
HERE = KIT / "p5" / "firstkc"
if HERE.resolve() != HERE or not os.environ.get("SLURM_JOB_ID", "").isdigit():
    raise RuntimeError("Use a private CPU batch directory and a numeric job ID")
os.umask(0o077)
DS = ("assist2017", "algebra2005", "assist2009", "nips_task34", "ednet",
      "assist2012", "bridge2algebra2006", "xes3g5m")
SHORT = ("AS17", "ALG05", "AS09", "NIPS34", "EDNET", "AS12", "BRI06", "XES")
TV = "train_valid_sequences_quelevel.csv"
TE = "test_sequences_quelevel.csv"
SIGNED = {
    "ours/kt12b_generic.py": "a2e79d9d488f95a34aaf8fd390321a98ca362ff2c141e3451430f9f0ef61f30c",
    "ours/kt14_pairs2.py": "1040a743f4ba57a12980b9690cc0c4eed31cc1a1110ad8482040684b40864c02",
    "ours/kt1_gbdt.py": "0f5c69b1909bbb7ad6288923003798a922fe2549664e0af2565aa8724b5bbd7a",
    "ours/kt7_semantic.py": "5f9b195642771e1ba46423e7d57ce694e92d7341f96f487e464359f4720b7039",
    "ours/kt8_rich.py": "9970de9efb74a9d19be1be826e668284ff8e4668ff530e4018e885c8e0a83792",
    "ours/kt9_rich2.py": "f03636e5343205b297457b1d718947d4c9db3ca6d70136769e283f16bf9170b0",
    "p5/kt14p5_var.py": "6943e7ab098fcd93366489ec83a439034fba92e743a70e4799428c8a9facfce7",
}


# Historical values above are kept for source attribution. Check the exact
# distributed bytes at runtime. Only the base module's comments changed.
PUBLIC = {**SIGNED, "ours/kt1_gbdt.py": "f191771f044393d7de465ef0b19ea6ee2518e3acc2ceb5124c9aefbf12bc2cea"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2 ** 21), b""):
            h.update(b)
    return h.hexdigest()


def write(path, obj):
    assert HERE in path.resolve().parents
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def info():
    return {"analysis": "M02 post hoc", "job": os.environ["SLURM_JOB_ID"],
            "batch_date": subprocess.check_output(["date", "+%F %T %Z"], text=True).strip(),
            "threads": os.environ["SLURM_CPUS_PER_TASK"]}


def check_code():
    actual = {f: sha(CODE / f) for f in PUBLIC}
    if actual != PUBLIC:
        raise RuntimeError("公开版源码核验失败 " + str({f: v for f,v in actual.items() if v != PUBLIC[f]}))
    return actual


def data_paths(ds):
    assert ds in DS
    rel = ds + "_gt70"
    src = "assist2009_asof" if ds == "assist2009" else ds
    return [f"ours_data/{rel}/{TV}", f"ours_data/{rel}/{TE}",
            f"pykt-toolkit/data/{rel}/gt_info.json", f"ours_data/{src}/{TE}"]


def hashes(ds):
    return {f: sha(KIT / f) for f in data_paths(ds)}


def preflight(ds):
    pre = json.loads((HERE / "audit.json").read_text())
    x = pre["datasets"][ds]
    if hashes(ds) != x["sha256"]:
        raise ValueError("切分文件变动")
    if check_code() != pre["code"] or sha(SRC / "scope.py") != pre["scope"]:
        raise ValueError("公开版源码与预检不一致")
    return x
