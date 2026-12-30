"""Optional upstream reconstruction for ASSISTments 2017. Offline, CPU only.

Use a private working directory outside the matching scripts. These commands
require the matching environment in train_route.py. Obtain lawful access
independently. No upstream files are included. Do not share intermediate
files. The empirical rerun began at the processed global-time split. This
earlier recipe is a reconstruction. From the raw file with SHA-256
b5b366b11d9250af319f3117c5ccb39544fd72379026bfd33514e4bbd047bf73 it gives
both study CSV files byte for byte. Give all paths without symbolic links.

  python -I -B prepare_route.py --self-test
  python -I -B prepare_route.py --csv CSV --pin SHA --pykt PREPROCESS --work NEW
  python -I -B prepare_route.py --converted TXT --pin SHA --pykt PREPROCESS --work NEW
  python -I -B prepare_route.py --sequences RAW --pin MANIFEST_SHA --work NEW

Use ONE starting point. CSV is the exact authorised competition input
anonymized_full_release_competition_dataset.csv, UTF-8 with studentId,
problemId, skill, correct, startTime, timeTaken. TXT is pyKT data.txt with
six lines per learner (identifier and length, items, skills, responses,
times, durations). SHA is the independently verified SHA-256 of that file.
PREPROCESS points directly to
pykt/preprocess from pyKT 0.0.38, commit shown below. Only four specific
modules are loaded after byte verification, without invoking any package
initializer, general preprocessing launcher or unrelated dataset branch.
RAW is instead the two pre-cut-off question sequence files with their
training.sha256 as described in ../example/rebuild.py. MANIFEST_SHA is its
independently recorded SHA-256. Their times must be whole numbers, see
ours/int_times.py. Never use an unverified local manifest as evidence of
provenance.

The converter drops missing required keys and nonbinary responses. It
preserves first learner appearance, orders by integer start time in ms
then source order, and rounds durations to ms. First-seen question,
component and learner codes precede the two seeded learner shuffles.
The last floor(0.2 n) learners form the test roster. Shuffle the remainder
again, assign contiguous folds (larger folds first), cut rows to length
200, discard tails shorter than three and pad with -1. ours/int_times.py
then writes times such as 778000.0 as 778000. Use ordinary test
rows with all real positions selected. The companion make_gt.py computes
the training/validation 0.7 time quantile, cuts each row before the first
missing or non-earlier time, drops short prefixes and preserves test bytes.
No prior mapping, window export, separate code table or opponent is needed.

Retain NEW/preparation.json privately. Only use NEW/derived/split/input and
the printed training.sha256 digest for training if both study CSV hashes,
cut-off metadata except the source pathname, ordered positions, labels
and split counts agree. A different metadata byte digest is recorded.
A mismatch stops the route. Do not alter the reference hashes to force a
match. The --fixture mode runs a generated CSV through supplied external
modules. It never provides a training authorisation.
"""
import argparse
import contextlib
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve()
TRAINER = "c12f1409d75e125c53f1bab929b4865d822f9bb1530392bd836201b33acae7dd"
COMMIT = "ccbaf37b07e3e7ff7b2415475b2faacb967d54ea"
MODULES = {
    "utils.py": "3899c3f8e1239ce013f06b7a5ef92f6b4c7972d2ae759dd30e15d1678a010299",
    "assist2017_preprocess.py": "f3505a87e88e7702bbf8c114d85374c593bb22234a7fd40e4301e0958635bdda",
    "split_datasets.py": "83d6047474ec01d32750c48c8e506883eb6bf233e81aa9e895807f565e60a2b7",
    "split_datasets_que.py": "1f5e7a4fdd3e0db26aa69bf5dc63296b615fb7174e4435ef046eef63d9941101",
}
NAMES = ("train_valid_sequences_quelevel.csv", "test_sequences_quelevel.csv")
WHOLE = "8f068b93f086fe71506cce5e2e055bc8ac0901341d8eda0d68e657514f34b1a6"


def check(ok, msg="invalid preparation input"):
    if not ok:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def exact(p, pin):
    check(p.absolute() == p.resolve(strict=True) and p.is_file())
    b = p.read_bytes()
    check(sha(b) == pin, "source digest mismatch")
    return b


def manifest(raw):
    check(set(raw) == set(NAMES))
    return "".join(f"{sha(raw[k])}  {k}\n" for k in sorted(raw)).encode("ascii")


def fixture():
    rows = ["studentId,problemId,skill,correct,startTime,timeTaken"]
    for i in range(25):
        for j in reversed(range(12)):
            rows.append(f"{i},{j%5},s{j%3},{j%2},{100+j},0.5")
    return ("\n".join(rows)+"\n").encode()


def modules(src, root, rb):
    # Copy only the pinned external modules into the private application
    # directory. An empty package prevents running arbitrary initializers.
    pkg = "_checked_question_prep"
    check(pkg not in sys.modules)
    for n, h in MODULES.items():
        rb.write(root / pkg / n, exact(src / n, h))
    rb.write(root / pkg / "__init__.py", b"")
    sys.path.insert(0, str(root))
    result = []
    for n in MODULES:
        mod = importlib.import_module(pkg+"."+n[:-3])
        check(Path(mod.__file__).resolve() == root / pkg / n)
        result.append(mod)
    return result


def convert(opt, work, rb):
    _, converter, split, question = modules(opt.pykt.absolute(), work / "external", rb)
    txt = work / "data.txt"
    if opt.converted:
        rb.write(txt, exact(opt.converted, opt.pin))
    else:
        b = fixture() if opt.fixture else exact(opt.csv, opt.pin)
        rb.write(work / "input.csv", b)
        converter.read_data_from_csv(str(work / "input.csv"), str(txt))
    frame, fields = split.read_data(str(txt), min_seq_len=3)
    check(fields == {"questions", "concepts", "uid", "responses", "timestamps", "usetimes"})
    frame, _ = question.id_mapping_que(frame)
    fields.add("fold")
    fit, test = split.train_test_split(frame, test_ratio=.2)
    fit = split.KFold_split(fit, k=5)
    test = test.copy()
    test["fold"] = -1
    exact(rb.ROOT / "ours/int_times.py", WHOLE)
    sys.path.insert(0, str(rb.ROOT / "ours"))
    import int_times
    csv.field_size_limit(2**31 - 1)
    folder = work / "precut"
    folder.mkdir()
    for name, group in zip(NAMES, (fit, test), strict=True):
        rows = question.generate_sequences(group, fields, min_seq_len=3, maxlen=200, pad_val=-1)
        rows.to_csv(folder / name, index=False)
        int_times.rewrite(folder / name)
    b = manifest({name: (folder / name).read_bytes() for name in NAMES})
    rb.write(folder / "training.sha256", b)
    return folder, sha(b), sha(txt.read_bytes())


def prepare(opt):
    os.umask(0o077)
    check(sys.flags.isolated and sys.flags.dont_write_bytecode and __debug__)
    exact(HERE.with_name("train_route.py"), TRAINER)
    sys.path.insert(0, str(HERE.parent))
    import train_route as tr
    env = tr.version()
    rb = tr.companion()
    work = opt.work.absolute()
    check(work.resolve() == work and work != tr.ROOT and tr.ROOT not in work.parents,
          "--work must be outside this package and its path must contain no symbolic link; "
          f"its real path is {work.resolve()}")
    for src in (opt.csv, opt.converted, opt.pykt, opt.sequences):
        if src:
            path = src.resolve(strict=True)
            check(path == src.absolute() and path not in work.parents,
                  f"give {src} by its real path {path}, outside --work")
    work.mkdir(mode=0o700)
    with (work / "private.log").open("x", encoding="utf-8") as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        if opt.sequences:
            folder, pin, txt = opt.sequences, opt.pin, None
        else:
            folder, pin, txt = convert(opt, work, rb)
        root, initial = rb.prepare(folder, pin, work / "derived", NAMES)
        result_pin = rb.derive(root)
        derived = root / "split"
        result = derived / "input"
        pins = rb.parse_manifest(rb.read(result, "training.sha256", result_pin), rb.INPUT)
        for key, h in pins.items():
            rb.read(result, key, h)
        split = rb.load_split(derived)
        note = split[-1]
        meta = json.loads((result / rb.INFO).read_bytes())
        meta.pop("source", None)
        lengths = list(map(len, split[-2]))
        match = {n: pins[n] == tr.SPLIT[n] for n in rb.INPUT}
        rec = dict(source=opt.pin, converted=txt, precut=initial, precut_pin=pin,
                   inputs=pins, input_pin=result_pin, metadata=meta, targets=note,
                   file_match=match, metadata_match=meta == tr.META,
                   target_match=note == tr.TARGET, validation_match=lengths == tr.VALID,
                   external={} if opt.sequences else MODULES,
                   candidate_commit=None if opt.sequences else COMMIT,
                   script=sha(HERE.read_bytes()), trainer=TRAINER, driver=tr.DRIVER,
                   make_gt=rb.SOURCES["ours/make_gt.py"], environment=env,
                   synthetic=opt.fixture)
        b = rb.serialize(rec)
        rb.write(work / "preparation.json", b)
    print("preparation.json SHA-256", sha(b))
    if opt.fixture:
        check(note["train_learners"] == 20 and note["test_learners"] == 5
              and note["fold_rows"] == [4]*5 and note["targets"] == 20
              and lengths == [28]*5 and meta["T"] == 108000)
        print("Synthetic preparation passed.")
    else:
        tr.split_check(pins, meta, note, lengths)
        print("Metadata bytes equal", match[rb.INFO])
        print("training.sha256 digest", result_pin)


def self_test():
    a, b = NAMES
    raw = {a: b"one", b: b"two"}
    check(manifest(raw) == manifest(dict(reversed(list(raw.items())))))
    check(manifest(raw) != manifest({**raw, b: b"two\n"}))
    check(len(fixture().splitlines()) == 301)
    for bad in ({a: b"x"}, {**raw, "../extra": b"x"}):
        try:
            manifest(bad)
        except ValueError:
            continue
        raise ValueError("bad manifest")
    print("Synthetic source and manifest checks passed.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--fixture", action="store_true")
    for k in ("csv", "converted", "sequences"):
        mode.add_argument("--"+k, type=Path)
    p.add_argument("--pykt", type=Path)
    p.add_argument("--pin")
    p.add_argument("--work", type=Path)
    opt = p.parse_args()
    if opt.self_test:
        check(not (opt.pykt or opt.work or opt.pin))
        return self_test()
    check(opt.work and bool(opt.pykt) != bool(opt.sequences) and bool(opt.pin) != opt.fixture)
    prepare(opt)


if __name__ == "__main__":
    main()
