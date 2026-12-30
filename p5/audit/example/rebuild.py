"""Post hoc CPU example for the ASSISTments 2017 default tree. Offline only.

Place this script under p5/audit/example in the matching source distribution.
Use isolated Python (-I -B), a private directory outside the source tree and
a clean Linux CPU batch allocation. For example, substitute your own paths:

    python -I -B rebuild.py --self-test
    python -I -B rebuild.py --derive RAW --pin RAW_SHA --work NEW_SPLIT
    python -I -B rebuild.py --inspect INPUT --pin INPUT_SHA --work NEW_CHECK
    python -I -B rebuild.py --fit INPUT --pin INPUT_SHA --work NEW_FIT

Use only lawfully held files with verified provenance. No upstream toolkit,
records, predictions or private registration files are included. Each mode
makes a fresh private work directory. Never publish it or its logs. The
synthetic self-test needs NumPy only. Real execution uses NumPy, pandas,
scikit-learn, SciPy, Numba and XGBoost. Use the versions reported with the
example. Fold order, seed, thread count and numerical libraries matter.

RAW contains train_valid_sequences_quelevel.csv and test_sequences_quelevel.csv
from the upstream question-level learner split, before truncation. Derivation
calls the distributed make_gt.py on just those files at the main quantile.
It checks the derived rows and produces NEW_SPLIT/split/input for the next step.
If the precomputed G split is available, start at --inspect or --fit instead.
INPUT contains the truncated training CSV, unchanged test CSV (same names)
and gt_info.json from make_gt (timestamps, quantile, T, rows_after and
positions_after). Rows have uid, fold, questions, concepts, responses,
timestamps and selectmasks. Sequence fields are comma-delimited within each
CSV field, with -1 padding. Preserve all row orders and original byte endings.
The G split alone cannot verify the original quantile or omitted rows.

In either input directory supply training.sha256 with one line per listed
input, each lowercase file SHA-256, two spaces and basename, sorted by name,
UTF-8 with LF. Use its independently recorded SHA-256 as --pin. For example
run "sha256sum FILES > training.sha256" with explicit basenames in sorted
order, then "sha256sum training.sha256". Do not include the list in itself.
A local checksum checks transport, not historical identity. Check the input
and target fingerprints against the study before interpreting any differences.

The fit runs the unchanged full catalogue entry point once over all folds.
The training column rules are those in the source, including the test item
catalogue. Scoring uses file-order histories, the entire test learner roster
and only eligible events at or after T. All arrays, raw diagnostics and
fit.json remain private. Use the printed fit.json digest with paired.py.
A standalone fit requires no opponent exports. No family decisions are made.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

DS = "assist2017"
G = DS + "_gt70"
TRAIN = "train_valid_sequences_quelevel.csv"
TEST = "test_sequences_quelevel.csv"
INFO = "gt_info.json"
INPUT = (TRAIN, TEST, INFO)
FOLDS = range(5)
ROOT = Path(__file__).resolve().parents[3]
SOURCES = {
    "ours/kt12b_generic.py": "a2e79d9d488f95a34aaf8fd390321a98ca362ff2c141e3451430f9f0ef61f30c",
    "ours/kt14_pairs2.py": "1040a743f4ba57a12980b9690cc0c4eed31cc1a1110ad8482040684b40864c02",
    "ours/kt1_gbdt.py": "f191771f044393d7de465ef0b19ea6ee2518e3acc2ceb5124c9aefbf12bc2cea",
    "ours/kt7_semantic.py": "5f9b195642771e1ba46423e7d57ce694e92d7341f96f487e464359f4720b7039",
    "ours/kt8_rich.py": "9970de9efb74a9d19be1be826e668284ff8e4668ff530e4018e885c8e0a83792",
    "ours/kt9_rich2.py": "f03636e5343205b297457b1d718947d4c9db3ca6d70136769e283f16bf9170b0",
    "ours/kt26_significance.py": "499cc53d93533a43baff8604bd865e09beded8a36486a0f0f18cbab582c3b010",
    "ours/make_gt.py": "e8ddc894e36de24f4d0ba8b91db1a06e9976daf22751052ee49e9ada22947ff3",
    "p5/p5_compare.py": "528ee686b2fae042aece22a200586e559c8372b290e148942ec75c8f748e46a6",
    "p5/p5_ext.py": "09b69b8a57bb29fb63bf52f34d8d567b38db85c60c8c09bbe1654d8a4d5e791b",
}


def require(ok, reason="invalid or inconsistent input"):
    if not ok:
        raise ValueError(reason)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def checked(b, pin):
    require(sha(b) == pin, "SHA-256 mismatch")
    return b


def read(root, name, pin):
    p = root / name
    require(p.is_file() and p.resolve(strict=True) == p and root in p.parents,
            "absent or aliased input")
    return checked(p.read_bytes(), pin)


def write(path, b):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as f:
        f.write(b)


def serialize(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def parse_manifest(b, names):
    lines = b.decode("ascii").splitlines(keepends=True)
    expected = sorted(names)
    require(len(lines) == len(expected) == len(set(expected)))
    rows = {}
    for line, name in zip(lines, expected, strict=True):
        match = re.fullmatch(r"([a-f0-9]{64})  ([A-Za-z0-9_.]+)\n", line)
        require(match and match[2] == name and name not in (".", ".."),
                "manifest missing, duplicated, unsafe or unsorted entry")
        rows[name] = match[1]
    return rows


def prepare(source, pin, work, names, manifest="training.sha256"):
    require(sys.flags.isolated and sys.flags.dont_write_bytecode and __debug__,
            "run with -I -B without optimization")
    os.umask(0o077)
    source = source.resolve(strict=True)
    work = work.absolute()
    require(work == work.resolve() and work != ROOT and ROOT not in work.parents)
    require(source != ROOT and ROOT not in source.parents and source not in work.parents)
    require(1 <= int(os.environ.get("SLURM_CPUS_PER_TASK", "4")) <= 4)
    work.mkdir(mode=0o700)
    for var in ("HOME", "TMPDIR", "XDG_CACHE_HOME", "NUMBA_CACHE_DIR"):
        os.environ[var] = str(work)
    os.environ.pop("FREEZE_BEFORE", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for n, h in SOURCES.items():
        write(work / "code" / n, read(ROOT, n, h))
    pins = parse_manifest(read(source, manifest, pin), names)
    for n, h in pins.items():
        write(work / "input" / n, read(source, n, h))
    return work, pins


def read_rows(b):
    csv_rows = csv.DictReader(io.StringIO(b.decode("utf-8-sig"), newline=""))
    fields = csv_rows.fieldnames or []
    require(len(fields) == len(set(fields)))
    require(set("uid fold questions concepts responses selectmasks timestamps".split()) <= set(fields))
    require("asof_time" not in fields)
    return list(csv_rows)


def events(row):
    data = [row[k].split(",") for k in
            ("questions", "concepts", "responses", "selectmasks", "timestamps")]
    require(0 < len(data[0]) <= 200)
    padded = previous = False
    for i, (q, c, y, sm, t) in enumerate(zip(*data, strict=True)):
        q, y, sm, t = int(q), int(y), int(sm), float(t)
        require(q >= -1 and y in (-1, 0, 1) and sm in (-1, 0, 1) and math.isfinite(t))
        if q == -1:
            padded = True
            require(c == "-1" and y == -1)
            continue
        require(not padded and (c == "-1" or all(int(v) >= 0 for v in c.split("_"))))
        good = c != "-1" and y >= 0
        yield i, t, y, bool(i and previous and good and sm == 1)
        previous = good


def identity(row):
    uid = int(row["uid"])
    require(str(uid) == row["uid"] and 0 <= uid <= 2**63 - 1)
    return uid


def history(rows, cutoff):
    by_id, sizes, eligible = {}, [0] * 5, [[] for _ in FOLDS]
    for row in rows:
        uid, k = identity(row), int(row["fold"])
        require(k in FOLDS and by_id.setdefault(uid, k) == k, "training fold conflict")
        seq = list(events(row))
        require(len(seq) >= 3 and all(0 <= t < cutoff for _, t, _, _ in seq),
                "invalid training prefix")
        eligible[k].extend((sizes[k], i, y) for i, _, y, ok in seq if ok)
        sizes[k] += 1
    require(min(sizes) > 0 and all(eligible), "empty fold")
    groups = [{u for u, f in by_id.items() if f == k} for k in FOLDS]
    for k, held in enumerate(groups):
        outer = set(FOLDS) - {k}
        for i in outer:
            donors = set().union(*(groups[j] for j in outer - {i}))
            require(donors and donors.isdisjoint(held | groups[i])
                    and donors | held | groups[i] == set(by_id), "donor overlap")
    return by_id, sizes, [np.array(a, dtype="<i8") for a in eligible]


def universe(rows, cutoff, train):
    times, triples, people = [], [], []
    for r, row in enumerate(rows):
        uid = identity(row)
        require(uid not in train and int(row["fold"]) == -1, "test identity conflict")
        people.append(uid)
        ts = [float(v) for v in row["timestamps"].split(",")]
        times.append(ts)
        for i, t, y, ok in events(row):
            if ok and t >= cutoff:
                triples.append((r, i, y))
    require(triples and len({x[2] for x in triples}) == 2, "non-estimable target set")
    return times, np.array(triples, dtype="<i8"), np.asarray(people, dtype=np.int64)


def load_split(work):
    root = work / "input"
    meta = json.loads((root / INFO).read_bytes())
    cut = float(meta["T"])
    require(math.isfinite(cut) and cut >= 0 and float(meta["quantile"]) == 0.7)
    require(meta["time_column"] == "timestamps")
    train = read_rows((root / TRAIN).read_bytes())
    test = read_rows((root / TEST).read_bytes())
    ids, sizes, validation = history(train, cut)
    require(len(train) == meta["rows_after"] and
            sum(sum(q != "-1" for q in r["questions"].split(",")) for r in train)
            == meta["positions_after"], "training history totals")
    times, target, people = universe(test, cut, ids)
    note = dict(fold_rows=sizes, train_learners=len(ids), test_learners=len(set(people)),
                targets=len(target), keys=sha(target[:, :2].tobytes()), labels=sha(target.tobytes()))
    return cut, times, target, people, validation, note


def project(a, target, times=None, cutoff=None):
    require(a.ndim == 2 and a.shape[0] == 4 and a.dtype.kind in "fiu")
    xy = a[:2]
    require(np.isfinite(xy).all() and (xy >= 0).all() and (xy < 2**53).all()
            and (xy == np.floor(xy)).all(), "unsafe coordinates")
    r, p = xy.astype(np.int64)
    if times is not None:
        require((r < len(times)).all() and (p < np.array([len(t) for t in times])[r]).all(),
                "coordinate outside source row")
        take = np.fromiter((times[i][j] >= cutoff for i, j in zip(r, p)), dtype=bool)
        a = a[:, take]
        r, p = r[take], p[take]
    order = np.lexsort((p, r))
    require(len(order) == len(target) and np.array_equal(a[[0, 1, 3]][:, order].T, target),
            "missing, repeated or mislabeled event")
    prob = np.asarray(a[2, order], dtype=np.float64)
    require(np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all(),
            "invalid probability")
    return prob


def panel_file(path, expected=None):
    b = path.read_bytes()
    if expected is not None:
        checked(b, expected)
    a = np.load(io.BytesIO(b), allow_pickle=False)
    require(isinstance(a, np.ndarray))
    return a, sha(b)


def environment(work):
    n = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    env = {k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR", "XDG_CACHE_HOME",
                                     "NUMBA_CACHE_DIR", "LD_LIBRARY_PATH") if k in os.environ}
    for lib in ("OPENBLAS", "MKL", "OMP", "NUMBA", "NUMEXPR", "BLIS"):
        env[lib + "_NUM_THREADS"] = str(n)
    env.update(TS_SHIFT="3", NO_IDORDER="1", NO_TS="0", KT_KINDS="test",
               QM_TRAIN_ONLY="0", FOLDS=":".join(map(str, FOLDS)),
               XGB_DEVICE="cpu", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    return env


def run(work, script, args):
    command = [sys.executable, "-I", "-B", "-X", "utf8", str(work / "code" / "ours" / script)]
    with (work / "private.log").open("xb") as log:
        subprocess.run([*command, *map(str, args)], cwd=work, env=environment(work),
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def derive(work):
    initial = work / "input"
    built = work / "derived"
    run(work, "make_gt.py", [initial, built, "0.7"])
    original = read_rows((initial / TRAIN).read_bytes())
    arrays = [list(events(row)) for row in original]
    cut = float(np.quantile([t for seq in arrays for _, t, y, _ in seq if t >= 0 and y >= 0], 0.7))
    meta = json.loads((built / INFO).read_bytes())
    require(cut == meta["T"])
    expected = []
    for row, seq in zip(original, arrays, strict=True):
        length = next((i for i, t, _, _ in seq if t < 0 or t >= cut), len(seq))
        if length >= 3:
            out = {}
            for k, v in row.items():
                vals = v.split(",")
                out[k] = v if k in ("uid", "fold") else ",".join(vals[:length] + ["-1"] * (len(vals) - length))
            expected.append(out)
    require(expected == read_rows((built / TRAIN).read_bytes()), "derived prefix mismatch")
    dest = work / "split" / "input"
    lines = []
    for name in sorted(INPUT):
        b = (built / name).read_bytes()
        if name == TEST:
            require(b == (initial / name).read_bytes())
        write(dest / name, b)
        lines.append(f"{sha(b)}  {name}\n")
    load_split(work / "split")
    manifest = "".join(lines).encode()
    write(dest / "training.sha256", manifest)
    return sha(manifest)


def filename(k, kind="test"):
    return f"{G}_question_s_full_{kind}_fold{k}.npy"


def fit(work, pins):
    cut, times, target, _, valid, note = load_split(work)
    root = work / "data" / G
    for name in (TRAIN, TEST):
        write(root / name, read(work / "input", name, pins[name]))
    run(work, "kt12b_generic.py", [root.parent, G, "--tag", "s_full", "--out", work / "fits",
                                 "--seed", "1", "--depth", "8", "--colsample", "0.7"])
    sys.path.insert(0, str(work / "code" / "ours"))
    from kt26_significance import wauc
    from sklearn.metrics import roc_auc_score
    scores, digests = [], {}
    for k in FOLDS:
        a, _ = panel_file(work / "fits" / filename(k, "valid"))
        project(a, valid[k])
        a, digests[filename(k)] = panel_file(work / "fits" / filename(k))
        p = project(a, target, times, cut)
        y = target[:, 2].astype(float)
        point = 100 * wauc(np.argsort(p, kind="mergesort"), p, y, np.ones(len(y)))
        require(abs(point - 100 * roc_auc_score(y, p)) <= 1e-10)
        scores.append(float(point))
    record = dict(inputs=pins, sources=SOURCES, targets=note, files=digests,
                  driver=sha(Path(__file__).read_bytes()), fold_points=scores,
                  threads=int(environment(work)["OMP_NUM_THREADS"]))
    write(work / "fit.json", serialize(record))
    return sha(serialize(record))


def self_test():
    def reject(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return
        raise ValueError("counterexample accepted")

    row = dict(uid="7", fold="-1", questions="2,1,2,3,-1", concepts="6,7,8,9,-1",
               responses="1,1,0,1,-1", selectmasks="1,0,1,1,-1", timestamps="1,2,3,4,-1")
    train = [dict(row, uid=str(k), fold=str(k)) for k in FOLDS]
    ids, counts, valid = history(train, 5)
    require(counts == [1] * 5 and all(len(v) == 2 for v in valid))
    reject(history, train + [dict(train[0], fold="1")], 5)
    reject(history, train[:-1], 5)
    reject(history, train, 4)
    reject(universe, [dict(row, uid="2")], 3, ids)
    reject(universe, [dict(row, fold="0")], 3, ids)
    ts, target, _ = universe([row], 3, ids)
    require(target.tolist() == [[0, 2, 0], [0, 3, 1]])
    a = np.array([[0, 0, 0], [3, 2, 1], [.7, .1, .3], [1, 0, 1]], dtype=float)
    require(project(a, target, ts, 3).tolist() == [.1, .7])
    reject(project, a[:, 1:], target, ts, 3)
    reject(project, np.column_stack((a, a[:, 0])), target, ts, 3)
    for idx, val in [(0, -1), (1, 2.5), (1, 2), (1, 5), (2, 2), (2, np.nan), (3, 0)]:
        bad = a.copy()
        bad[idx, 0] = val
        reject(project, bad, target, ts, 3)
    digest = sha(b"input")
    reject(checked, b"changed", digest)
    line = f"{digest}  test\n".encode()
    require(parse_manifest(line, ["test"])["test"] == digest)
    reject(parse_manifest, line * 2, ["test"])
    reject(parse_manifest, line.replace(b"test", b"../test"), ["test"])
    reject(parse_manifest, b"", ["test"])
    return {"synthetic": "pass"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--self-test", action="store_true")
    for stage in ("derive", "inspect", "fit"):
        action.add_argument("--" + stage, type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--work", type=Path)
    opt = parser.parse_args()
    if opt.self_test:
        require(not opt.work and not opt.pin)
        print(json.dumps(self_test()))
        return
    require(opt.work and opt.pin)
    source = opt.derive or opt.inspect or opt.fit
    work, pins = prepare(source, opt.pin, opt.work, INPUT[:2] if opt.derive else INPUT)
    if opt.derive:
        print("training.sha256 digest", derive(work))
    elif opt.inspect:
        write(work / "check.json", serialize(load_split(work)[-1]))
        print("Input checks passed.")
    else:
        print("fit.json digest", fit(work, pins))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, IndexError, OSError, csv.Error, subprocess.SubprocessError) as exc:
        sys.exit("Input or execution check failed. Keep diagnostics private. " + type(exc).__name__)
