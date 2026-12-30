"""Restricted workflow for authorised researchers only. No data or access rights are provided.
Use an isolated, approved workspace outside the source tree with umask 077. Keep every raw or derived file,
state, trace, console stream and identifier private. Do not include them with these scripts.

Original framework hashes are mandatory. Edited scripts cannot establish an original run. No test bypass.

S9 launcher for every neural model (Paper 5 append 3, sections 1, 7 and 12). It changes nothing in the framework files.
What it does:
  1. umask 077 before anything is written, so predictions, JSON summaries, the state file and the .pkl caches pyKT
     writes next to the private data files are owner-only (files 600, directories 700);
  2. all output of the run (Python and C level, stdout and stderr: losses, AUCs, warnings, tracebacks) goes to a private
     run log <private root>/runs/<name>__<job>__<time>.log; the work-queue log receives only status lines without any
     result number: "started", "finished", or "failed (<exception type>)". An out-of-memory failure is named
     OutOfMemoryError / "CUDA error: out of memory", so the worker's automatic OOM retry still works (append 3, 1; M-6);
  3. after the framework has finished normally, it saves what is needed to replay the scoring step (section 12) to
     <state dir>/<name>.pt: the state_dict of every top-level torch module (backbone `net`, plug-in `head`), every
     top-level tensor (`gamma`, CoKT's peer `states`, ...), the parsed arguments (seed included), the data_config
     entry, the plug-in feature arrays of the validation and test splits (FE / PR, with mu / sd), the torch initial seed
     and thread counts, versions, device and cuDNN flags, the SHA-256 of the framework, the data files and every file of
     this run under --out, and whether the loaded weights equal the framework's best_state;
  4. raw-scoring capture at the original scoring point (plan 修28) through s9_ledger.py: when the framework writes its
     test prediction file, the framework's own evaluate is run again in this process with `forward` wrapped, and a
     ledger records for every scored key the time step, the question and first-KC channel fed for it, the plug-in
     side-vector index, the stored score and the label; the export is compared with it (identity "exact", or
     "order_equivalent" when evaluation proves non-deterministic on this device). The task fails when the capture is
     missing or its identity fails, so the cell is retried rather than scored without evidence;
  5. the strict export (append 3, 6.11; plan round 13, 修31 / 修32): in the same process and with the same weights the
     fit scores test_strict_sequences_quelevel.csv (one pure-prefix row per scored key, one strictly-available row per
     affected key) and writes ..._test_strict_fold<k>.npy next to the test file, with its own ledger. The pyKT
     frameworks read the strict file through the G-arm entry's test_window slot (s9_setup.sh config), IEKT with
     --kinds test,test_window; CoKT gets a temporary test split of the strict rows with the peers it retrieved for the
     same main positions. A missing or failed strict capture fails the task.
The framework runs in this process through runpy.run_path with its own argv, exactly as `python -I -X utf8 <framework>
<args>` would run it (same sys.argv, __main__, seeds set by the framework itself); the launcher draws no random number.
Guards, checked before the framework starts (the task then fails without writing anything):
  * site-specific host exclusion and mandatory private root;
  * the framework is one of the five registered files with its registered SHA-256 (append 3, 17.3);
  * --out, and for CoKT --cache (its default is the shared ours_results/cokt_peers), resolve inside the private root;
  * the dataset's dpath (from <repo>/configs/data_config.json, or --data_config) resolves inside the private root;
  * the entry's test_window slot names the strict file and the file and its key map exist (6.11); IEKT runs with
    --kinds test,test_window;
  * no state file of the same name exists (a second successful run of one task is refused).

usage (from ours/, as the work-queue worker runs CMD):
  python -I -X utf8 ../p5/s9/s9_launch.py --name <task name> --private_root DIR <framework.py> <framework arguments ...>
  Required launcher option before the framework: --private_root DIR. Keep --state_dir inside it.
"""
import os

os.umask(0o077)

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import runpy  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
PRIVATE = None
REGISTERED = {"kt17_plugin.py": "2ace5719dfa2b5025f3ddc918cc2f0d4d45357bfee08a7131322395c17452f2f",
              "kt17_more.py": "663c335378034b8d1993e6c7eaa832aa5dde7e5004c740b5fff569feb2261cd9",
              "kt17_backoff.py": "1e6dc21e961d0a511ecfb57f1cdf77343f9b875dbc934d878a764c234cab4100",
              "kt17_cokt.py": "4c5dbfe7799c968ac8c30966bef0f2b4480aa07aa4bf2f1169bed0c1a73d8428",
              "kt17_iekt.py": "524d9b884405ddce899283878a4ee6a578541bc4de58c6ce25bcfe005c12dc70"}
STATUS = None                                 # the work-queue log (the original stdout), status lines only
STRICT, STRICT_KEYS = "test_strict_sequences_quelevel.csv", "test_strict_keys.csv"


def status(msg):
    out = STATUS or sys.__stdout__
    print(f"s9_launch: {msg}", file=out, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def opt(argv, name):
    for i, x in enumerate(argv):
        if x == name and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith(name + "="):
            return x.split("=", 1)[1]
    return None


def inside(p, root):
    p, root = Path(p).resolve(), Path(root).resolve()
    return p == root or root in p.parents


def refuse(msg):
    status(f"refused: {msg}")
    raise SystemExit(2)


def parse(argv):
    o = {"name": None, "private_root": PRIVATE, "state_dir": None, "allow": False}
    argv = list(argv)
    while argv and argv[0].startswith("--"):
        k = argv.pop(0)
        if k == "--allow_unregistered":
            refuse("unregistered test mode is disabled in the public copy")
        elif k in ("--name", "--private_root", "--state_dir") and argv:
            o[k[2:]] = argv.pop(0)
        else:
            refuse("unknown launcher option")
    if not argv or not o["name"]:
        refuse("usage: s9_launch.py --name N --private_root D [--state_dir D] <framework.py> <args>")
    return o, argv[0], argv[1:]


def guards(o, fw, fargs):
    # S9_EXCLUDED_HOSTS: name prefixes, separated by spaces, of computers on which the restricted data must not be used
    if socket.gethostname().lower().startswith(tuple(os.environ.get("S9_EXCLUDED_HOSTS", "").lower().split())):
        refuse("this host is excluded for the restricted study")
    if not o["private_root"] or not Path(o["private_root"]).is_absolute():
        refuse("supply the absolute --private_root")
    priv = Path(o["private_root"])
    if Path(o["name"]).name != o["name"] or o["name"] in (".", ".."):
        refuse("a plain task name is required")
    if o["state_dir"] and not inside(o["state_dir"], priv):
        refuse("the state directory must lie inside the private root")
    h = sha256(fw)
    if not o["allow"] and REGISTERED.get(Path(fw).name) != h:
        refuse("the framework file is not one of the registered files")
    out = opt(fargs, "--out")
    if out is None or not inside(out, priv):
        refuse("--out must be given and lie inside the private root")
    if Path(fw).name.startswith("kt17_cokt"):
        cache = opt(fargs, "--cache")
        if cache is None or not inside(cache, priv):
            refuse("CoKT needs --cache inside the private root (its default is a shared directory)")
    if len(fargs) < 2:
        refuse("framework arguments: <repo> <dataset> ...")
    repo = Path(fargs[0])
    dcf = Path(opt(fargs, "--data_config") or repo / "configs" / "data_config.json")
    dc = json.loads(dcf.read_text())[fargs[1]]
    dpath = Path(dc["dpath"])
    if not dpath.is_absolute():
        dpath = repo.resolve() / "examples" / dpath
    if not inside(dpath, priv):
        refuse("the dataset lies outside the private root")
    if dc.get("test_window_file_quelevel") != STRICT or not (dpath / STRICT).exists() or not (dpath / STRICT_KEYS).exists():
        refuse("the entry's test_window slot must name the strict file, and the strict file and key map must exist "
               "(append 3, 6.11)")
    if Path(fw).name.startswith("kt17_iekt") and opt(fargs, "--kinds") != "test,test_window":
        refuse("IEKT needs --kinds test,test_window (the strict file is read through the test_window slot)")
    return h, dc, dpath


def redirect(log_path):
    """every later byte written to fd 1 / 2 (Python or C) goes to the private run log; returns the status stream."""
    global STATUS
    sys.stdout.flush(); sys.stderr.flush()
    keep = os.dup(1)
    fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.dup2(fd, 1); os.dup2(fd, 2); os.close(fd)
    STATUS = os.fdopen(keep, "w", buffering=1)


def run(o, fw, fargs, h, dc0, dpath):
    sdir = Path(o["state_dir"] or Path(o["private_root"]) / "results" / "state").resolve()
    spath = sdir / f"{o['name']}.pt"
    if spath.exists() or (sdir / f"{o['name']}.capture.json").exists():
        refuse("a state file or capture record of this task exists already")
    out = Path(opt(fargs, "--out")).resolve()
    cwd0, t0 = os.getcwd(), time.time()
    print(f"s9_launch {o['name']}: {Path(fw).name} sha256 {h}; launcher sha256 {sha256(__file__)}; host "
          f"{socket.gethostname()}; job {os.environ.get('SLURM_JOB_ID')}; argv {list(fargs)}", flush=True)
    import numpy as np
    import torch
    spec = importlib.util.spec_from_file_location("s9_ledger", HERE / "s9_ledger.py")
    LG = importlib.util.module_from_spec(spec); spec.loader.exec_module(LG)
    captured = LG.install("neural", o["name"], sdir, [Path(fw).resolve(), Path(__file__).resolve(), HERE / "s9_ledger.py"])
    sys.argv = [fw] + list(fargs)
    g = runpy.run_path(fw, run_name="__main__")
    os.chdir(cwd0)
    cap_path = sdir / f"{o['name']}.capture.json"
    cap_sha = LG.write_record(captured, cap_path)
    cap_status = [c.get("status") for c in captured]
    print(f"s9_launch: raw capture {cap_status}; record {cap_path.name} sha256 {cap_sha}", flush=True)
    if not cap_status or any(s not in ("exact", "order_equivalent") for s in cap_status):
        raise RuntimeError(f"raw capture missing or failed: {cap_status}")
    mods, tens = {}, {}
    for k, v in g.items():
        if k.startswith("__"):
            continue
        if isinstance(v, torch.nn.Module):
            mods[k] = {kk: vv.detach().cpu().clone() for kk, vv in v.state_dict().items()}
        elif isinstance(v, torch.Tensor):
            tens[k] = v.detach().cpu().clone()
    arrays = {}
    for k in ("FE", "PR"):
        v = g.get(k)
        if isinstance(v, dict) and v:
            arrays[k] = {s: np.asarray(v[s]) for s in ("valid", "test") if s in v}
    for k in ("mu", "sd"):
        if isinstance(g.get(k), np.ndarray):
            arrays[k] = g[k]
    a = g.get("a")
    args = dict(vars(a)) if a is not None else None
    bs = g.get("best_state")
    loaded = None
    if isinstance(bs, tuple) and bs and isinstance(bs[0], dict) and "net" in mods:
        loaded = all(torch.equal(bs[0][k].detach().cpu(), mods["net"][k]) for k in mods["net"])
    files = {k: dc0.get(v) for k, v in (("tv", "train_valid_file_quelevel"), ("test", "test_file_quelevel"),
                                         ("test_window", "test_window_file_quelevel"))}
    files["strict_keys"] = STRICT_KEYS
    data_files = {k: sha256(dpath / f) for k, f in files.items() if f and (dpath / f).exists()}
    ds_, model_, fold_ = (args or {}).get("dataset"), (args or {}).get("model", "cokt"), (args or {}).get("fold")

    def own(p):                       # this run's files only (other tasks may write into the same --out meanwhile)
        n = p.name
        return bool(ds_) and ds_ in n and model_ in n and (f"_fold{fold_}." in n or f"_f{fold_}." in n)
    outputs = {str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob("*"))
               if p.is_file() and p.stat().st_mtime >= t0 - 1 and own(p)}
    cache = g.get("cache")
    extra = {"cokt_cache": {"path": str(cache), "sha256": sha256(cache)}} if isinstance(cache, Path) and cache.exists() else {}
    cuda = torch.cuda.is_available()
    state = {"format": "s9_state_v2", "name": o["name"], "framework": str(Path(fw).resolve()), "framework_sha256": h,
             "launcher_sha256": sha256(__file__), "argv": list(fargs), "cwd": cwd0, "args": args, "dc": g.get("dc", dc0),
             "dpath": str(dpath.resolve()), "modules": mods, "tensors": tens, "arrays": arrays,
             "scalars": {k: g[k] for k in ("best", "ep", "lr", "nq", "ncon", "dev", "N_TR")
                         if k in g and isinstance(g[k], (int, float, str))},
             "best_state_loaded": loaded,
             "seeds": {"framework_seed": args.get("seed") if args else None, "torch_initial_seed": int(torch.initial_seed())},
             "threads": {"torch": torch.get_num_threads(), "interop": torch.get_num_interop_threads()},
             "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__},
             "device": {"cuda": cuda, "name": torch.cuda.get_device_name(0) if cuda else "cpu",
                        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark)},
             "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "EVAL_BS", "OMP_NUM_THREADS", "SLURM_JOB_ID",
                                                    "CUBLAS_WORKSPACE_CONFIG")},
             "host": socket.gethostname(), "data_files": data_files, "outputs": outputs, **extra,
             "raw_capture": {"record": cap_path.name, "sha256": cap_sha, "captures": captured},
             "time": {"start": t0, "end": time.time()}}
    sdir.mkdir(parents=True, exist_ok=True)
    tmp = spath.with_name(spath.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, spath)
    print(f"s9_launch: state {spath.name} sha256 {sha256(spath)}; modules {sorted(mods)}; tensors {sorted(tens)}; "
          f"arrays {sorted(arrays)}; best_state_loaded {loaded}; outputs {sorted(outputs)}", flush=True)


def main():
    o, fw, fargs = parse(sys.argv[1:])
    h, dc0, dpath = guards(o, fw, fargs)
    runs = Path(o["private_root"]).resolve() / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    log = runs / f"{o['name']}__{os.environ.get('SLURM_JOB_ID', 'local')}__{time.strftime('%Y%m%dT%H%M%S')}.log"
    redirect(log)
    status(f"{o['name']}: started; all output in the private run directory")
    try:
        run(o, fw, fargs, h, dc0, dpath)
    except SystemExit:                                          # any exit before the state is saved is a failure
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush()
        status(f"{o['name']}: failed (SystemExit before the state was saved)")
        os._exit(1)
    except BaseException as e:                                  # noqa: BLE001
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush()
        name = type(e).__name__
        if "out of memory" in str(e).lower() and "OutOfMemoryError" not in name:
            name += ", CUDA error: out of memory"
        status(f"{o['name']}: failed ({name})")
        os._exit(1)
    sys.stdout.flush(); sys.stderr.flush()
    status(f"{o['name']}: finished; state saved")


if __name__ == "__main__":
    main()
